"""Synthetic population benchmark for docs/2026-12-10-spatial-subsequence-v2.md: v1 vs v2 on many generated PBEs with planted trajectories.

Run from the Spike3D folder:
    .venv/Scripts/python.exe docs/figures/2026-12-10_subsequence_v2/make_subsequence_v2_population_benchmark.py [--n-pbe 400] [--seed 2026]

Writes ``fig6_v1_vs_v2_population_benchmark.png`` and ``fig6_v1_vs_v2_population_benchmark_summary.csv`` next to this script.

The generator is ours, so the numbers measure how each algorithm handles these particular artefacts (flickers, PLI holes, dwells, sharp noise,
duplicated LR/RL decodes); they are not estimates of real-data performance. Both algorithms run with their default parameters.

PBE types (probabilities): replay 0.45 (one planted trajectory), replay_dup 0.15 (the same path also on the same-track partner decoder),
two_track 0.10 (two independent paths on different tracks; the second starts at most 2 bins before the first, so they overlap), stationary 0.15 (sharp posterior parked at one place),
noise 0.15 (sharp posterior at a random place every bin). Planted trajectories: 5-14 bins, 8-25 cm per 25 ms bin, 3 cm MAP jitter,
4-10 cm posterior width; each interior bin is a flicker with p=0.08 and a PLI hole (uniform column) with p=0.06. Bins outside planted
paths are diffuse (25-60 cm wide; they fail the PLI gate), with an occasional sharp random bin (p=0.05).
"""
import argparse
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_subsequence_v2_figures import X_EDGES, X_CENTERS, DT, TRACK_LEN, OUT_DIR  # noqa: E402
from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction as S  # noqa: E402

DECODERS = ['long_LR', 'long_RL', 'short_LR', 'short_RL']
PARTNER = {'long_LR': 'long_RL', 'long_RL': 'long_LR', 'short_LR': 'short_RL', 'short_RL': 'short_LR'}
OTHER_TRACK = {'long_LR': ['short_LR', 'short_RL'], 'long_RL': ['short_LR', 'short_RL'], 'short_LR': ['long_LR', 'long_RL'], 'short_RL': ['long_LR', 'long_RL']}
PBE_TYPES = ['replay', 'replay_dup', 'two_track', 'stationary', 'noise']
PBE_TYPE_P = [0.45, 0.15, 0.10, 0.15, 0.15]
X_LO, X_HI = 45.0, 245.0
ALG_COLORS = {'v1': '#9e9e9e', 'v2': '#0077BB', 'v2_dur': '#a6cee3', 'v2_nonred': '#004a75'}
ALG_HATCH = {'v2_dur': '///'}


def _column(rng: np.random.Generator, x: Optional[float], width: Optional[float]) -> np.ndarray:
    if (x is None) or (width is None):
        return np.full((len(X_CENTERS),), 1.0 / len(X_CENTERS))
    col = np.exp(-0.5 * ((X_CENTERS - float(x)) / float(width)) ** 2)
    return col / col.sum()


def _planted_path(rng: np.random.Generator, n_t: int, min_len: int = 5, max_len: int = 14, start_range: Optional[Tuple[int, int]] = None) -> Tuple[int, int, int, np.ndarray]:
    L = int(rng.integers(min_len, min(max_len, n_t) + 1))
    lo, hi = (0, n_t - L) if (start_range is None) else (max(0, start_range[0]), min(n_t - L, start_range[1]))
    s = int(min(int(rng.integers(lo, max(lo, hi) + 1)), n_t - L))
    direction = int(rng.choice([-1, 1]))
    step = float(rng.uniform(8.0, 25.0))
    step = min(step, 0.999 * (X_HI - X_LO) / max(L - 1, 1))
    length = step * (L - 1)
    x0 = float(rng.uniform(X_LO, X_HI - length)) if direction > 0 else float(rng.uniform(X_LO + length, X_HI))
    x = x0 + direction * step * np.arange(L)
    return s, s + L - 1, direction, x


def generate_population(n_pbe: int, seed: int) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Returns (pbes, truth_df). Each pbe: {'post': {decoder: (n_x, n_t)}, 'n_t', 'type'}. truth_df: one row per planted path (role 'primary' / 'duplicate')."""
    rng = np.random.default_rng(seed)
    pbes: List[Dict[str, Any]] = []
    truth: List[Dict[str, Any]] = []
    for ei in range(n_pbe):
        kind = str(rng.choice(PBE_TYPES, p=PBE_TYPE_P))
        n_t = int(rng.integers(10, 25))
        ## diffuse background everywhere, occasional sharp random bin:
        cols: Dict[str, List[np.ndarray]] = {}
        for d in DECODERS:
            cols[d] = []
            for _k in range(n_t):
                if rng.random() < 0.05:
                    cols[d].append(_column(rng, rng.uniform(X_LO, X_HI), rng.uniform(4.0, 10.0)))
                else:
                    cols[d].append(_column(rng, rng.uniform(X_LO, X_HI), rng.uniform(25.0, 60.0)))

        def _paint(decoder: str, s: int, e: int, x: np.ndarray, role: str, direction: int, with_artefacts: bool = True):
            for k, b in enumerate(range(s, e + 1)):
                interior = (0 < k < (e - s))
                if with_artefacts and interior and (rng.random() < 0.06):
                    cols[decoder][b] = _column(rng, None, None)  # PLI hole
                elif with_artefacts and interior and (rng.random() < 0.08):
                    far = float(x[k]) + float(rng.choice([-1, 1])) * float(rng.uniform(40.0, 120.0))
                    cols[decoder][b] = _column(rng, float(np.clip(far, X_LO, X_HI)), rng.uniform(4.0, 10.0))  # flicker
                else:
                    cols[decoder][b] = _column(rng, float(x[k]) + rng.normal(0.0, 3.0), rng.uniform(4.0, 10.0))
            truth.append(dict(epoch_idx=ei, pbe_type=kind, decoder_name=decoder, start_bin=s, end_bin=e, direction=direction, role=role, n_bins=e - s + 1))

        primary = str(rng.choice(DECODERS))
        if kind in ('replay', 'replay_dup', 'two_track'):
            s, e, direction, x = _planted_path(rng, n_t)
            _paint(primary, s, e, x, 'primary', direction)
            if kind == 'replay_dup':
                _paint(PARTNER[primary], s, e, x, 'duplicate', direction)
            if kind == 'two_track':
                other = str(rng.choice(OTHER_TRACK[primary]))
                L1 = e - s + 1
                s2, e2, d2, x2 = _planted_path(rng, n_t, start_range=(s - 2, s + L1 // 2))  # starts <= 2 bins before and >= 5 bins long, so it overlaps the first path
                _paint(other, s2, e2, x2, 'primary', d2)
        elif kind == 'stationary':
            x0 = float(rng.uniform(X_LO, X_HI))
            for b in range(n_t):
                cols[primary][b] = _column(rng, x0 + rng.normal(0.0, 2.5), rng.uniform(4.0, 10.0))
        elif kind == 'noise':
            for b in range(n_t):
                cols[primary][b] = _column(rng, rng.uniform(X_LO, X_HI), rng.uniform(4.0, 10.0))
        pbes.append(dict(epoch_idx=ei, n_t=n_t, type=kind, post={d: np.stack(cols[d], axis=1) for d in DECODERS}))
    return pbes, pd.DataFrame(truth)


## key -> (algorithm, extra kwargs, label). 'v2_dur' turns on one optional v2 gate (OFF by default) to show what it trades.
VARIANTS: Dict[str, Tuple[str, Dict[str, Any], str]] = {
    'v1': ('v1', {}, 'v1'),
    'v2': ('v2', {}, 'v2 (defaults)'),
    'v2_dur': ('v2', {'min_duration_s': 0.1}, 'v2 + optional min_duration_s=0.1'),
}


def run_algorithms(pbes: List[Dict[str, Any]]) -> Dict[str, pd.DataFrame]:
    out: Dict[str, List[pd.DataFrame]] = {k: [] for k in VARIANTS.keys()}
    t0 = 0.0
    for pbe in pbes:
        n_t = int(pbe['n_t'])
        edges = t0 + np.arange(n_t + 1) * DT
        for key, (algorithm, extra_kwargs, _label) in VARIANTS.items():
            df, _ = S.extract_spatial_subsequences(pbe['post'], {d: X_EDGES for d in DECODERS}, edges, t0, t0 + n_t * DT, epoch_idx=int(pbe['epoch_idx']),
                decoder_track_length_by_decoder={d: TRACK_LEN for d in DECODERS}, algorithm=algorithm, **extra_kwargs)
            if len(df) > 0:
                out[key].append(df.assign(pbe_type=pbe['type'], epoch_t0=t0))
        t0 += n_t * DT + 1.0
    return {k: (pd.concat(v, ignore_index=True) if len(v) > 0 else pd.DataFrame()) for k, v in out.items()}


def _overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0) + 1)


def score(truth: pd.DataFrame, runs: pd.DataFrame, pbes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Match runs to planted paths (same epoch, decoder, direction; >= 1 shared bin). A path is recovered when one run covers >= 50% of its bins."""
    primary = truth[truth['role'] == 'primary']
    rec, cover, frags, dur_true, dur_best = [], [], [], [], []
    matched_run_ids = set()
    for _, tr in truth.iterrows():
        cand = runs[(runs['epoch_idx'] == tr['epoch_idx']) & (runs['decoder_name'] == tr['decoder_name']) & (runs['direction'] == tr['direction'])]
        ov = [(_overlap(int(r['start_bin']), int(r['end_bin']), int(tr['start_bin']), int(tr['end_bin'])), idx) for idx, r in cand.iterrows()]
        ov = [(o, idx) for o, idx in ov if o > 0]
        matched_run_ids.update(idx for _o, idx in ov)
        if tr['role'] != 'primary':
            continue
        covered = set()
        for _o, idx in ov:
            r = runs.loc[idx]
            covered.update(range(max(int(r['start_bin']), int(tr['start_bin'])), min(int(r['end_bin']), int(tr['end_bin'])) + 1))
        best = max(ov, default=(0, None))
        rec.append(best[0] >= 0.5 * tr['n_bins'])
        cover.append(len(covered) / float(tr['n_bins']))
        frags.append(len(ov))
        if best[1] is not None:
            r = runs.loc[best[1]]
            dur_true.append(tr['n_bins'] * DT)
            dur_best.append(float(r['end_t']) - float(r['start_t']))
    spurious = runs.loc[[i for i in runs.index if i not in matched_run_ids]]
    n_by_type = pd.Series([p['type'] for p in pbes]).value_counts()
    spurious_per_100 = {k: 100.0 * float((spurious['pbe_type'] == k).sum()) / float(n_by_type.get(k, 0)) if n_by_type.get(k, 0) > 0 else np.nan for k in PBE_TYPES}
    ## concurrency calls on the joint that holds the primary path's best run
    conc: Dict[str, Dict[str, float]] = {}
    has_nonred: bool = ('n_decoders_in_joint_nonredundant' in runs.columns)
    for kind in ('replay_dup', 'two_track'):
        calls_all, calls_nonred = [], []
        for ei in primary[primary['pbe_type'] == kind]['epoch_idx'].unique():
            ep_runs = runs[runs['epoch_idx'] == ei]
            if len(ep_runs) < 1:
                calls_all.append(False); calls_nonred.append(False)
                continue
            calls_all.append(int(ep_runs['n_decoders_in_joint'].max()) >= 2)
            if has_nonred:
                calls_nonred.append(int(ep_runs['n_decoders_in_joint_nonredundant'].max()) >= 2)
        conc[kind] = dict(all=float(np.mean(calls_all)) if calls_all else np.nan, nonred=(float(np.mean(calls_nonred)) if (has_nonred and calls_nonred) else np.nan), n=len(calls_all))
    return dict(recall=float(np.mean(rec)), coverage=float(np.mean(cover)), frags=np.asarray(frags), dur_true=np.asarray(dur_true), dur_best=np.asarray(dur_best),
        spurious_per_100=spurious_per_100, n_spurious=int(len(spurious)), n_runs=int(len(runs)), conc=conc, matched_run_ids=matched_run_ids, n_primary=int(len(primary)))


def _bar_group(ax, keys: List[str], values_by_key: Dict[str, List[float]], n_groups: int, fmt: str = '{:.2f}', dy: float = 0.01, fontsize: float = 7.0) -> None:
    width = 0.8 / float(len(keys))
    for j, key in enumerate(keys):
        offs = (j - 0.5 * (len(keys) - 1)) * width
        bars = ax.bar(np.arange(n_groups) + offs, values_by_key[key], width=width * 0.94, color=ALG_COLORS[key], hatch=ALG_HATCH.get(key, None), edgecolor='white' if key not in ALG_HATCH else ALG_COLORS['v2'], label=VARIANTS[key][2] if key in VARIANTS else key)
        for b, v in zip(bars, values_by_key[key]):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + dy, fmt.format(v), ha='center', va='bottom', fontsize=fontsize)


def benchmark_figure(n_pbe: int, seed: int) -> Tuple[Path, Path]:
    pbes, truth = generate_population(n_pbe, seed)
    runs = run_algorithms(pbes)
    res = {key: score(truth, runs[key], pbes) for key in VARIANTS.keys()}
    keys = list(VARIANTS.keys())

    fig = plt.figure(figsize=(15.5, 9.2))
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.28, top=0.87, bottom=0.07, left=0.05, right=0.99)
    ## a. recall and coverage
    ax = fig.add_subplot(gs[0, 0])
    _bar_group(ax, keys, {k: [res[k]['recall'], res[k]['coverage']] for k in keys}, 2)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(['paths recovered\n(one run covers >= 50%)', 'mean fraction of path bins\ninside matching runs'], fontsize=8)
    ax.set_ylim(0, 1.42)
    ax.legend(fontsize=7, frameon=False, loc='upper left', ncol=1)
    ax.set_title(f'a. Recovery of {res["v1"]["n_primary"]} planted paths', loc='left', fontsize=10)
    ## b. fragments per path
    ax = fig.add_subplot(gs[0, 1])
    _bar_group(ax, keys, {k: [float(np.mean(res[k]['frags'] == 0)), float(np.mean(res[k]['frags'] == 1)), float(np.mean(res[k]['frags'] == 2)), float(np.mean(res[k]['frags'] >= 3))] for k in keys}, 4, fontsize=6.5)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(['0', '1', '2', '3+'])
    ax.set_ylim(0, 1.1)
    ax.set_xlabel('runs overlapping one planted path (same decoder and direction)', fontsize=8)
    ax.set_ylabel('fraction of paths', fontsize=8)
    ax.set_title('b. Fragmentation: 1 = the path came out as one run', loc='left', fontsize=10)
    ## c. runs matching nothing
    ax = fig.add_subplot(gs[0, 2])
    _bar_group(ax, keys, {k: [res[k]['spurious_per_100'][t] for t in PBE_TYPES] for k in keys}, len(PBE_TYPES), fmt='{:.0f}', dy=1.0, fontsize=6.5)
    ax.set_xticks(np.arange(len(PBE_TYPES)))
    ax.set_xticklabels(PBE_TYPES, fontsize=8)
    ax.set_ylabel('runs matching no planted path, per 100 PBEs', fontsize=8)
    ax.set_title('c. Runs that match no planted path, by PBE type', loc='left', fontsize=10)
    ## d. concurrency calls
    ax = fig.add_subplot(gs[1, 0])
    groups = [('replay_dup', 'same path on LR and RL\n(ideal: not concurrent)'), ('two_track', 'two paths on two tracks\n(ideal: concurrent)')]
    conc_vals = {'v1': [res['v1']['conc'][k]['all'] for k, _ in groups], 'v2': [res['v2']['conc'][k]['all'] for k, _ in groups], 'v2_nonred': [res['v2']['conc'][k]['nonred'] for k, _ in groups]}
    width = 0.8 / 3.0
    for j, (key, label) in enumerate((('v1', 'v1: n_decoders_in_joint >= 2'), ('v2', 'v2: n_decoders_in_joint >= 2'), ('v2_nonred', 'v2: n_decoders_in_joint_nonredundant >= 2'))):
        bars = ax.bar(np.arange(2) + (j - 1) * width, conc_vals[key], width=width * 0.94, color=ALG_COLORS[key], label=label)
        for b, v in zip(bars, conc_vals[key]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels([f'{lbl}\n(n={res["v2"]["conc"][k]["n"]})' for k, lbl in groups], fontsize=8)
    ax.set_ylim(0, 1.3)
    ax.set_ylabel('fraction of PBEs called concurrent', fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc='upper left')
    ax.set_title('d. Concurrency calls (v2 defaults)', loc='left', fontsize=10)
    ## e. duration of the best-matching run vs planted duration
    ax = fig.add_subplot(gs[1, 1])
    lim = (0.0, 1e3 * max(float(np.max(res[k]['dur_true'])) for k in ('v1', 'v2')) + 40.0)
    jitter_rng = np.random.default_rng(0)
    for key, mk in (('v1', 'o'), ('v2', 's')):
        jitter = jitter_rng.uniform(-6.0, 6.0, size=len(res[key]['dur_true']))
        ax.scatter(1e3 * res[key]['dur_true'] + jitter, 1e3 * res[key]['dur_best'], s=10, alpha=0.45, color=ALG_COLORS[key], marker=mk, linewidths=0,
            label=f'{key}: median ratio {np.median(res[key]["dur_best"] / res[key]["dur_true"]):.2f}, below 0.75: {np.mean((res[key]["dur_best"] / res[key]["dur_true"]) < 0.75):.2f}')
    ax.plot(lim, lim, 'k--', linewidth=0.8)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel('planted path duration (ms, jittered)', fontsize=8)
    ax.set_ylabel('duration of the best-matching run (ms)', fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc='upper left')
    ax.set_title('e. Run duration vs planted duration', loc='left', fontsize=10)
    ## f. member-bin counts of v2 runs: matched vs matching nothing (why the optional duration gate helps here)
    ax = fig.add_subplot(gs[1, 2])
    v2_runs = runs['v2']
    is_matched = v2_runs.index.isin(list(res['v2']['matched_run_ids']))
    edges_nb = np.arange(2.5, 16.5, 1.0)
    n_m = v2_runs.loc[is_matched, 'n_member_bins'].to_numpy(dtype=float)
    n_s = v2_runs.loc[~is_matched, 'n_member_bins'].to_numpy(dtype=float)
    ax.hist(np.clip(n_m, None, 15), bins=edges_nb, color=ALG_COLORS['v2'], alpha=0.75, label=f'match a planted path (n={len(n_m)})')
    ax.hist(np.clip(n_s, None, 15), bins=edges_nb, histtype='step', color='#d62728', linewidth=1.8, label=f'match nothing (n={len(n_s)}; {np.mean(n_s == 3):.0%} have 3 bins)')
    ax.set_xlabel('n_member_bins of v2 runs (15 = 15+)', fontsize=8)
    ax.set_ylabel('runs', fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc='upper right')
    ax.set_title('f. Unmatched v2 runs are mostly 3 bins (the minimum)', loc='left', fontsize=10)
    for a in fig.axes:
        a.tick_params(labelsize=7)
    fig.suptitle(f'v1 vs v2 on {n_pbe} synthetic PBEs with planted paths (seed {seed}; default parameters unless named)\n'
        'Generator: flickers p=0.08 and PLI holes p=0.06 per interior path bin, dwells, sharp random noise, duplicated LR/RL decodes. Measures handling of these artefacts, not real-data accuracy.', fontsize=10.5)
    out_png = OUT_DIR / 'fig6_v1_vs_v2_population_benchmark.png'
    fig.savefig(out_png, dpi=130, facecolor='white')
    plt.close(fig)

    rows = []
    for key in keys:
        r = res[key]
        rows.append(dict(variant=key, label=VARIANTS[key][2], n_pbe=n_pbe, seed=seed, n_planted_primary=r['n_primary'], recall=r['recall'], mean_bin_coverage=r['coverage'],
            frac_single_run=float(np.mean(r['frags'] == 1)), frac_split_2plus=float(np.mean(r['frags'] >= 2)), n_runs=r['n_runs'], n_runs_matching_nothing=r['n_spurious'],
            **{f'unmatched_runs_per_100_{k}': r['spurious_per_100'][k] for k in PBE_TYPES},
            concurrent_frac_replay_dup=r['conc']['replay_dup']['all'], concurrent_nonred_frac_replay_dup=r['conc']['replay_dup']['nonred'],
            concurrent_frac_two_track=r['conc']['two_track']['all'], concurrent_nonred_frac_two_track=r['conc']['two_track']['nonred'],
            median_duration_ratio=float(np.median(r['dur_best'] / r['dur_true'])), frac_duration_ratio_below_0p75=float(np.mean((r['dur_best'] / r['dur_true']) < 0.75))))
    summary = pd.DataFrame(rows)
    out_csv = OUT_DIR / 'fig6_v1_vs_v2_population_benchmark_summary.csv'
    summary.to_csv(out_csv, index=False)
    return out_png, out_csv


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-pbe', type=int, default=400)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    png, csv = benchmark_figure(int(args.n_pbe), int(args.seed))
    print('wrote', png)
    print('wrote', csv)
    with pd.option_context('display.width', 250, 'display.max_columns', 50):
        print(pd.read_csv(csv).T.to_string())
