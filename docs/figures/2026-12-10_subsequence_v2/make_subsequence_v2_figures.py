"""Figures for docs/2026-12-10-spatial-subsequence-v2.md: v1 vs v2 spatial subsequences on synthetic epochs, and v2's steps on one epoch.

Run from the Spike3D folder:
    .venv/Scripts/python.exe docs/figures/2026-12-10_subsequence_v2/make_subsequence_v2_figures.py

Epochs are synthetic one-hot posteriors (56 position bins over 37-253 cm, 25 ms time bins). A NaN entry is a uniform column, which fails the PLI gate.
Every run uses the default parameters (``SpatialSubsequenceExtraction.DEFAULT_SUBSEQUENCE_PARAMS`` / ``_V2``). The PNGs are written next to this script.
The step-by-step figure re-runs v2's per-decoder steps with the same class methods and checks that its kept runs match ``extract_spatial_subsequences``.
"""
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction as S

OUT_DIR = Path(__file__).resolve().parent
X_EDGES = np.linspace(37.0, 253.0, 57)
X_CENTERS = 0.5 * (X_EDGES[:-1] + X_EDGES[1:])
Y_LIM = (30.0, 262.0)
DT = 0.025
TRACK_LEN = 214.0
nan = np.nan

DECODER_COLORS = dict(S.DECODER_COLOR_DICT)
## Same colors as the epoch browser (`SpatialSubsequencePosthocExplorer.BIN_REASON_COLOR_DICT`), plus 'kept':
REASON_COLORS = {'pli': '#9467bd', 'stat': '#ff7f0e', 'short': '#17becf', 'trv': '#bcbd22', 'intr': '#d62728', 'kept': '#c6dbef',
    'flick': '#e377c2', 'spk': '#8c564b', 'mass': '#7f7f7f', 'dur': '#2ca02c', 'disp': '#1f77b4', 'fit': '#d62728'}
REASON_LETTER = {'pli': '·', 'stat': 'S', 'short': 's', 'trv': 't', 'intr': 'i', 'kept': 'K', 'flick': 'f', 'spk': 'p', 'mass': 'm', 'dur': 'd', 'disp': 'D', 'fit': 'F'}
JOINT_COLORS = ['#fff1b8', '#dff0d8', '#f9dff0', '#e1ecf7']
FLICK_COLOR = '#e377c2'
STAT_COLOR = '0.55'
JUMP_COLOR = '#d4a017'
DIR_COLORS = {1: '#0077BB', -1: '#EE7733', 0: '0.6'}


# ==================================================================================================================== #
# Synthetic epochs                                                                                                     #
# ==================================================================================================================== #
CASES_SINGLE: List[Dict[str, Any]] = [
    dict(title='A. Ramp with two 1-bin flickers', traces={'long_LR': [50, 65, 80, 95, 200, 110, 125, 140, 230, 155, 170, 185]},
         note='v1 cuts the ramp at each flicker and loses 5 of its 12 bins. v2 removes each flicker because it lies off the line through its neighbours, and keeps one run with 2 intrusion bins.'),
    dict(title='B. Slow out-and-back (6-8 cm per bin)', traces={'long_LR': [50, 58, 66, 74, 82, 90, 84, 78, 72, 66, 60, 54]},
         note='v1 finds nothing: its stationary rule counts bins near an anchor and its direction split compares single steps. v2 splits at the turn by hysteresis (accumulated retreat > same_thresh_cm) and keeps both legs.'),
    dict(title='C. 95 cm jump inside a short piece', traces={'long_LR': [230, 215, 120, 105, 120, 135, 150, 165, 180, 195, 210]},
         note='v1 only applies max_jump_distance_cm to its main subsequence, so its first run crosses the 95 cm jump. v2 splits every piece at the jump; the 2 bins before it and the 2-bin dip after it are too short.'),
    dict(title='D. Dwell, then ramp', traces={'long_LR': [60, 62, 59, 61, 60, 63, 75, 90, 105, 120, 135, 150]},
         note='Both drop the 6-bin dwell (range <= same_thresh_cm for more than max_stationary_bins bins). v2 measures that limit as a duration (4 bins x 25 ms), so it means the same at any bin size.'),
    dict(title='E. Clean out-and-back (both agree)', traces={'long_LR': [50, 65, 80, 95, 110, 125, 110, 95, 80, 65]},
         note='Both keep the same two legs. v2 also reports net displacement, span, duration, speed, linear-fit r and evidence per run.'),
]
CASES_JOINT: List[Dict[str, Any]] = [
    dict(title='F. Chained overlaps', traces={'long_LR': [50, 65, 80, 95, 110, 125] + [nan] * 10, 'long_RL': [nan] * 4 + [200, 185, 170, 155, 140, 125, 110] + [nan] * 5, 'short_LR': [nan] * 10 + [60, 75, 90, 105, 120, 135]},
         note='v1 joins runs pairwise (single linkage), so long_LR and short_LR share a joint although 4 bins separate them. v2 groups only runs that are concurrent with every member.'),
    dict(title='G. Same content on long_LR and long_RL', traces={'long_LR': [50, 65, 80, 95, 110, 125, 140], 'long_RL': [52, 67, 82, 97, 112, 127, 142]},
         note='Both report 2 decoders. v2 also counts 1 non-redundant decoder: long_RL stays within same_thresh_cm of long_LR on every shared bin, so it is marked redundant_with = long_LR.'),
    dict(title='H. Four decoders, two events', traces={
            'long_LR': [50, 65, 80, 95, 110, 125, 140, 155, nan, nan, nan, 60, 75, 90, 105, 120, nan, nan],
            'long_RL': [nan, 67, 82, 97, 112, 127, 142, 157] + [nan] * 10,
            'short_LR': [nan, nan, 200, 185, 170, 155, 140, 125, 110] + [nan] * 9,
            'short_RL': [nan] * 12 + [230, 215, 200, 185, 170, 155]},
         note='Both find the same two joints. v2 also marks long_RL as redundant with long_LR (same path), so event 1 counts 3 decoders but 2 non-redundant ones (long_LR forward, short_LR in reverse).'),
]
STEP_TRACE: List[float] = ([60, 62, 59, 61, 60, 63] + [75, 90, 105, 230, 135, 150] + [nan, nan] + [195, 210] + [216, 210, 202, 194, 186, 178, 170]
    + [nan, nan, nan] + [200, 185, 170, 70, 55] + [nan, nan, nan] + [120, 128])


def one_hot_posterior(trace: List[float]) -> np.ndarray:
    P = np.full((len(X_CENTERS), len(trace)), 1.0 / len(X_CENTERS))
    for j, v in enumerate(trace):
        if np.isfinite(v):
            P[:, j] = 0.0
            P[int(np.argmin(np.abs(X_CENTERS - v))), j] = 1.0
    return P


def extract(traces: Dict[str, List[float]], algorithm: str, **v2_kwargs) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    n_t = max(len(v) for v in traces.values())
    post = {k: one_hot_posterior(list(v) + [nan] * (n_t - len(v))) for k, v in traces.items()}
    return S.extract_spatial_subsequences(post, {k: X_EDGES for k in post}, np.arange(n_t + 1) * DT, 0.0, n_t * DT, return_debug=True,
        decoder_track_length_by_decoder={k: TRACK_LEN for k in post}, algorithm=algorithm, **v2_kwargs)


# ==================================================================================================================== #
# Drawing helpers                                                                                                      #
# ==================================================================================================================== #
def draw_reason_strip(ax, dbg: Dict[str, Any], n_t: int):
    names = list(dbg['decoder_names'])
    rgb = np.ones((len(names), n_t, 3))
    for i, name in enumerate(names):
        for k, code in enumerate(dbg['reason_by_decoder'][name]):
            rgb[i, k] = to_rgb(REASON_COLORS.get(str(code), 'white'))
            ax.text(k, i, REASON_LETTER.get(str(code), '?'), ha='center', va='center', fontsize=6, color='black')
    ax.imshow(rgb, aspect='auto', interpolation='nearest', extent=(-0.5, n_t - 0.5, len(names) - 0.5, -0.5))
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xticks(range(0, n_t, 2))
    ax.tick_params(axis='x', labelsize=6)
    ax.set_xlim(-0.5, n_t - 0.5)


def draw_run_markers(ax, dbg: Dict[str, Any], name: str, t: np.ndarray, show_pl_dots: bool = True):
    """Background dots (PLI-passing MAP), stationary, flicker and intrusion markers for one decoder."""
    color = DECODER_COLORS.get(name, 'black')
    raw = np.asarray(dbg['raw_map_by_decoder'][name], dtype=float)
    reason = np.asarray(dbg['reason_by_decoder'][name], dtype=object)
    is_pl = np.asarray(dbg['score_by_decoder'][name], dtype=float) >= float(dbg['position_like_score_cutoff'])
    if show_pl_dots:
        ax.scatter(t[is_pl], raw[is_pl], s=14, color=color, alpha=0.35, linewidths=0, zorder=2)
    m = (reason == 'stat')
    ax.scatter(t[m], raw[m], s=26, facecolors='none', edgecolors=STAT_COLOR, linewidths=1.0, zorder=3)
    m = (reason == 'flick')
    ax.scatter(t[m], raw[m], s=30, color=FLICK_COLOR, marker='D', linewidths=0, zorder=5)
    m = (reason == 'intr') & is_pl
    ax.scatter(t[m], raw[m], s=34, color='#d62728', marker='x', linewidths=1.3, zorder=5)
    m = (reason == 'intr') & (~is_pl)
    ax.scatter(t[m], np.full((int(m.sum()),), Y_LIM[0] + 6.0), s=40, color='#d62728', marker='|', linewidths=1.5, zorder=5)
    for jump_bin, _dx in dbg.get('jump_splits_by_decoder', {}).get(name, []):
        ax.axvline(float(jump_bin) - 0.5, color=JUMP_COLOR, linestyle=':', linewidth=1.8, zorder=1)


def draw_kept_run(ax, raw: np.ndarray, reason: np.ndarray, start_bin: int, end_bin: int, color, lw: float = 2.2):
    mem = np.arange(int(start_bin), int(end_bin) + 1)
    mem = mem[reason[mem] == 'kept']
    if len(mem) < 1:
        return
    ax.plot(mem, raw[mem], '-o', color=color, linewidth=lw, markersize=3.5, zorder=4)
    if len(mem) >= 2:
        ax.annotate('', xy=(mem[-1], raw[mem[-1]]), xytext=(mem[-2], raw[mem[-2]]), arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, mutation_scale=12), zorder=6)


def draw_result(ax, dbg: Dict[str, Any], df: pd.DataFrame, algorithm: str):
    names = list(dbg['decoder_names'])
    n_t = int(len(dbg['time_bin_edges']) - 1)
    t = np.arange(n_t)
    if len(df) > 0:
        for j, (joint_idx, jdf) in enumerate(df.groupby('joint_subsequence_idx', sort=True)):
            lo, hi = float(jdf['start_bin'].min()) - 0.5, float(jdf['end_bin'].max()) + 0.5
            ax.axvspan(lo, hi, color=JOINT_COLORS[j % len(JOINT_COLORS)], linewidth=0, zorder=0)
            label = f'j{int(joint_idx)}: {int(jdf["n_decoders_in_joint"].iloc[0])} dec'
            if algorithm == 'v2':
                label += f', {int(jdf["n_decoders_in_joint_nonredundant"].iloc[0])} non-red.'
            ax.text(0.5 * (lo + hi), Y_LIM[1] - 3.0, label, ha='center', va='top', fontsize=6.5, zorder=7)
    for name in names:
        draw_run_markers(ax, dbg, name, t)
        raw = np.asarray(dbg['raw_map_by_decoder'][name], dtype=float)
        reason = np.asarray(dbg['reason_by_decoder'][name], dtype=object)
        for _, row in df[df['decoder_name'] == name].iterrows():
            draw_kept_run(ax, raw, reason, int(row['start_bin']), int(row['end_bin']), DECODER_COLORS.get(name, 'black'))
    ## per-run summary (the columns each algorithm reports):
    lines = []
    for k, (_, row) in enumerate(df.sort_values(['start_bin', 'decoder_name']).iterrows()):
        head = f'{row["decoder_name"]} {"+" if int(row["direction"]) > 0 else "-"} bins {int(row["start_bin"])}-{int(row["end_bin"])}'
        if algorithm == 'v2':
            red = f', redundant with {row["redundant_with"]}' if str(row['redundant_with']) not in ('', 'nan') else ''
            lines.append(f'{head}: disp {row["displacement_cm"]:.0f} cm, {1e3 * row["duration_s"]:.0f} ms, {row["speed_cm_per_s"] / 100.0:.1f} m/s, r {row["linear_fit_r"]:+.2f}{red}')
        else:
            lines.append(f'{head}: travel {row["total_distance_traveled"]:.0f} cm')
    if len(lines) < 1:
        lines = ['no runs']
    ## room below the track (37 cm) for the summary, so it never covers a trace:
    y_bottom = float(X_EDGES[0]) - (15.0 * len(lines)) - 8.0
    ax.text(-0.3, y_bottom + 2.0, '\n'.join(lines), ha='left', va='bottom', fontsize=6, family='monospace', zorder=8)
    ax.axhline(float(X_EDGES[0]), color='0.6', linewidth=0.6, zorder=1)
    ax.text(0.995, 0.97, algorithm, transform=ax.transAxes, ha='right', va='top', fontsize=11, fontweight='bold', zorder=8)
    ax.set_xlim(-0.5, n_t - 0.5)
    ax.set_ylim(y_bottom, Y_LIM[1])
    ax.set_yticks([50, 100, 150, 200, 250])
    ax.set_ylabel('MAP (cm)', fontsize=7)
    ax.tick_params(labelsize=6, labelbottom=False)


def legend_handles(include_v2_codes: bool = True) -> List[Any]:
    codes = ['kept', 'pli', 'stat', 'short', 'trv', 'intr'] + (['flick'] if include_v2_codes else [])
    handles = [Patch(facecolor=REASON_COLORS[c], edgecolor='none', label=f'{REASON_LETTER[c]} {c}') for c in codes]
    handles += [Line2D([0], [0], color='0.2', marker='o', linewidth=2.2, markersize=3.5, label='kept run (arrow = direction)'),
        Line2D([0], [0], color='none', marker='o', markerfacecolor='none', markeredgecolor=STAT_COLOR, label='stationary bin'),
        Line2D([0], [0], color='none', marker='D', markerfacecolor=FLICK_COLOR, markeredgecolor='none', label='flicker (outside runs)'),
        Line2D([0], [0], color='none', marker='x', markeredgecolor='#d62728', label='intrusion in a run (| = PLI hole)'),
        Line2D([0], [0], color=JUMP_COLOR, linestyle=':', linewidth=1.8, label='jump split'),
        Patch(facecolor=JOINT_COLORS[0], edgecolor='none', label='joint group')]
    return handles


def case_grid(cases: List[Dict[str, Any]], out_name: str, suptitle: str) -> Path:
    height_ratios: List[float] = []
    for case in cases:
        height_ratios += [0.42, 2.6, 0.3 * len(case['traces']) + 0.15]
    fig = plt.figure(figsize=(15.0, 0.95 * sum(height_ratios) + 1.4))
    gs = GridSpec(len(height_ratios), 2, figure=fig, height_ratios=height_ratios, hspace=0.12, wspace=0.06, top=1.0 - (1.1 / fig.get_figheight()), bottom=0.25 / fig.get_figheight(), left=0.06, right=0.99)
    row = 0
    for case in cases:
        note_ax = fig.add_subplot(gs[row, :])
        note_ax.axis('off')
        note_ax.text(0.0, 0.05, case['title'], fontsize=10, fontweight='bold', ha='left', va='bottom', transform=note_ax.transAxes)
        note_ax.text(0.0, -0.05, case['note'], fontsize=7.5, ha='left', va='top', transform=note_ax.transAxes, wrap=True)
        for col, algorithm in enumerate(('v1', 'v2')):
            df, dbg = extract(case['traces'], algorithm)
            ax = fig.add_subplot(gs[row + 1, col])
            strip_ax = fig.add_subplot(gs[row + 2, col], sharex=ax)
            draw_result(ax, dbg, df, algorithm)
            draw_reason_strip(strip_ax, dbg, int(len(dbg['time_bin_edges']) - 1))
            if col == 1:
                ax.set_ylabel('')
                strip_ax.set_yticklabels([])
        row += 3
    fig.suptitle(suptitle, fontsize=12, y=1.0 - (0.08 / fig.get_figheight()), va='top')
    fig.legend(handles=legend_handles(), loc='upper center', ncol=7, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0 - 0.42 / fig.get_figheight()))
    out_path = OUT_DIR / out_name
    fig.savefig(out_path, dpi=130, facecolor='white')
    plt.close(fig)
    return out_path


# ==================================================================================================================== #
# v2 step-by-step                                                                                                      #
# ==================================================================================================================== #
def replicate_v2_steps(trace: List[float]) -> Dict[str, Any]:
    """Re-run `_v2_runs_for_decoder`'s steps for one decoder with the same class methods, keeping each intermediate result."""
    params = dict(S.DEFAULT_SUBSEQUENCE_PARAMS_V2)
    df, dbg = extract({'long_LR': trace}, 'v2')
    n_t = len(trace)
    edges = np.asarray(dbg['time_bin_edges'], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    raw = np.asarray(dbg['raw_map_by_decoder']['long_LR'], dtype=float)
    is_pl = np.asarray(dbg['score_by_decoder']['long_LR'], dtype=float) >= float(dbg['position_like_score_cutoff'])
    gated = np.where(is_pl, raw, np.nan)
    thresh = float(params['same_thresh_cm'])
    max_stat_dur = S._v2_resolve_max_stationary_duration_s(params, edges)
    out = dict(df=df, dbg=dbg, n_t=n_t, raw=raw, is_pl=is_pl, gated=gated, segments=[], flick=[], jumps=[], jump_pieces=[], stat=[], legs=[], max_stat_dur=max_stat_dur)
    for seg_start, seg_end in S._finite_segments(gated, max_bridge_bins=int(params['max_bridge_bins'])):
        seg_idx = int(seg_start) + np.flatnonzero(np.isfinite(gated[seg_start:seg_end]))
        if len(seg_idx) < 1:
            continue
        out['segments'].append((int(seg_idx[0]), int(seg_idx[-1]), seg_idx))
        is_flick = S._v2_find_intrusions(gated[seg_idx], centers[seg_idx], same_thresh_cm=thresh, max_ignore_bins=int(params['max_ignore_bins']))
        out['flick'] += seg_idx[is_flick].tolist()
        clean = seg_idx[~is_flick]
        for piece in S._v2_split_on_jumps(clean, gated[clean], centers[clean], max_jump_distance_cm=float(params['max_jump_distance_cm']), jump_splits_out=out['jumps']):
            out['jump_pieces'].append(piece)
            is_stat = S._v2_stationary_mask(gated[piece], edges[piece], edges[piece + 1], same_thresh_cm=thresh, max_stationary_duration_s=max_stat_dur)
            out['stat'] += piece[is_stat].tolist()
            keep_local = np.flatnonzero(~is_stat)
            if len(keep_local) < 1:
                continue
            for sub_local in np.split(keep_local, np.flatnonzero(np.diff(keep_local) > 1) + 1):
                sub = piece[sub_local]
                for mono_local, direction in S._v2_split_monotone(gated[sub], same_thresh_cm=thresh):
                    leg = sub[mono_local]
                    if len(leg) < 1:
                        continue
                    span = float(np.max(gated[leg]) - np.min(gated[leg]))
                    code = 'short' if (len(leg) < int(params['min_moving_bins'])) else ('trv' if (span <= thresh) else 'kept')
                    out['legs'].append((leg, int(direction), code))
    kept_replicated = sorted((int(leg[0]), int(leg[-1])) for leg, _d, code in out['legs'] if code == 'kept')
    kept_real = sorted((int(r['start_bin']), int(r['end_bin'])) for _, r in df.iterrows())
    assert kept_replicated == kept_real, f'step replication drifted from extract_spatial_subsequences: {kept_replicated} vs {kept_real}'
    return out


def step_figure(out_name: str) -> Path:
    st = replicate_v2_steps(STEP_TRACE)
    n_t, raw, gated, is_pl, dbg, df = st['n_t'], st['raw'], st['gated'], st['is_pl'], st['dbg'], st['df']
    t = np.arange(n_t)
    titles = [
        '1. PLI gate: a bin whose posterior is not position-like (score < 0.55, purple) becomes a hole',
        '2. Bridge holes of <= max_bridge_bins (2) bins (hatched); a longer gap starts a new segment (shaded)',
        '3. Flickers: a run of <= max_ignore_bins bins off the line through its neighbours is set aside (pink)',
        '4. Jumps: split wherever consecutive remaining bins are > max_jump_distance_cm (60 cm) apart (dotted)',
        f'5. Stationary: range <= same_thresh_cm for longer than max_stationary_bins x bin width ({1e3 * st["max_stat_dur"]:.0f} ms) is removed (gray)',
        '6. Direction legs by hysteresis: a leg ends at its extremum once the path retreats > same_thresh_cm (blue up, orange down)',
        '7. Run gates: keep legs with >= min_moving_bins bins whose span > same_thresh_cm; holes and flickers inside become intrusions',
    ]
    height_ratios = [1.0] * len(titles) + [0.32]
    fig = plt.figure(figsize=(14.0, 2.05 * len(titles) + 1.2))
    gs = GridSpec(len(height_ratios), 1, figure=fig, height_ratios=height_ratios, hspace=0.42, top=0.955, bottom=0.03, left=0.06, right=0.99)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(len(titles))]
    strip_ax = fig.add_subplot(gs[len(titles), 0], sharex=axes[0])
    pli_fail = np.flatnonzero(~is_pl)

    def _shade_bins(ax, bins, **kwargs):
        for b in bins:
            ax.axvspan(b - 0.5, b + 0.5, linewidth=0, zorder=0, **kwargs)

    ## 1. posterior + PLI gate
    ax = axes[0]
    ax.imshow(dbg['posterior_by_decoder']['long_LR'], origin='lower', aspect='auto', interpolation='nearest', cmap='gray_r', extent=(-0.5, n_t - 0.5, X_EDGES[0], X_EDGES[-1]), vmin=0.0, vmax=1.0)
    _shade_bins(ax, pli_fail, color=REASON_COLORS['pli'], alpha=0.35)
    ## 2. bridged segments
    ax = axes[1]
    for k, (s, e, seg_idx) in enumerate(st['segments']):
        ax.axvspan(s - 0.5, e + 0.5, color=JOINT_COLORS[k % len(JOINT_COLORS)], linewidth=0, zorder=0)
        holes = [b for b in range(s, e + 1) if b not in set(seg_idx.tolist())]
        _shade_bins(ax, holes, facecolor='none', hatch='///', edgecolor='0.5')
        ax.text(0.5 * (s + e), Y_LIM[1] - 3.0, f'segment {k + 1}', ha='center', va='top', fontsize=7)
    ax.scatter(t[is_pl], raw[is_pl], s=16, color='black', zorder=3)
    ## 3. flickers
    ax = axes[2]
    for s, e, seg_idx in st['segments']:
        ax.plot(seg_idx, gated[seg_idx], '-o', color='0.75', markersize=3, linewidth=1.0, zorder=2)
        clean = np.asarray([b for b in seg_idx if b not in st['flick']], dtype=int)
        ax.plot(clean, gated[clean], '-o', color='black', markersize=3, linewidth=1.2, zorder=3)
    ax.scatter(st['flick'], gated[st['flick']], s=46, color=FLICK_COLOR, marker='D', zorder=5)
    for b in st['flick']:
        ax.annotate('flicker', xy=(b, gated[b]), xytext=(b + 1.2, gated[b] + 4.0), fontsize=7, color=FLICK_COLOR, arrowprops=dict(arrowstyle='-', color=FLICK_COLOR))
    ## 4. jumps
    ax = axes[3]
    for k, piece in enumerate(st['jump_pieces']):
        ax.plot(piece, gated[piece], '-o', color='black', markersize=3, linewidth=1.2, zorder=3)
    for jump_bin, dx in st['jumps']:
        ax.axvline(jump_bin - 0.5, color=JUMP_COLOR, linestyle=':', linewidth=2.0)
        ax.text(jump_bin - 0.4, Y_LIM[1] - 6.0, f'{dx:+.0f} cm', fontsize=7, color=JUMP_COLOR, va='top')
    ## 5. stationary
    ax = axes[4]
    for piece in st['jump_pieces']:
        moving = np.asarray([b for b in piece if b not in st['stat']], dtype=int)
        if len(moving) > 0:
            breaks = [k + 1 for k in range(len(moving) - 1) if any(b in st['stat'] for b in range(moving[k] + 1, moving[k + 1]))]
            for part in np.split(moving, breaks):
                ax.plot(part, gated[part], '-o', color='black', markersize=3, linewidth=1.2, zorder=3)
    ax.scatter(st['stat'], gated[st['stat']], s=40, facecolors='none', edgecolors=STAT_COLOR, linewidths=1.4, zorder=4)
    _shade_bins(ax, st['stat'], color=REASON_COLORS['stat'], alpha=0.18)
    ## 6. hysteresis legs
    ax = axes[5]
    for leg, direction, _code in st['legs']:
        ax.plot(leg, gated[leg], marker='o', color=DIR_COLORS[direction], markersize=3.5, linewidth=2.0 if direction != 0 else 1.0, linestyle='-' if direction != 0 else '--', zorder=3)
    ## 7. gates and kept runs
    ax = axes[6]
    reason = np.asarray(dbg['reason_by_decoder']['long_LR'], dtype=object)
    draw_run_markers(ax, dbg, 'long_LR', t, show_pl_dots=False)
    for leg, _direction, code in st['legs']:
        if code != 'kept':
            ax.plot(leg, gated[leg], 'o', color=REASON_COLORS[code], markersize=5, zorder=3)
            ax.text(float(np.mean(leg)), float(np.max(gated[leg])) + 8.0, code, ha='center', fontsize=7, color='0.2')
    for _, row in df.iterrows():
        draw_kept_run(ax, raw, reason, int(row['start_bin']), int(row['end_bin']), DIR_COLORS[int(row['direction'])], lw=2.6)
        ax.text(0.5 * (row['start_bin'] + row['end_bin']), Y_LIM[0] + 22.0, f'{row["displacement_cm"]:.0f} cm, {1e3 * row["duration_s"]:.0f} ms\nr {row["linear_fit_r"]:+.2f}, {int(row["n_intrusion_bins"])} intr.', ha='center', va='bottom', fontsize=6.5,
            bbox=dict(facecolor='white', alpha=0.85, edgecolor='0.8', pad=1.5))
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc='left', fontsize=9)
        ax.set_xlim(-0.5, n_t - 0.5)
        ax.set_ylim(*Y_LIM)
        ax.set_ylabel('cm', fontsize=7)
        ax.tick_params(labelsize=6, labelbottom=False)
        for edge_x in np.arange(n_t + 1) - 0.5:
            ax.axvline(edge_x, color='0.85', linewidth=0.4, zorder=0.5)
    draw_reason_strip(strip_ax, dbg, n_t)
    strip_ax.set_xlabel('time bin (25 ms)', fontsize=8)
    strip_ax.set_title('Final per-bin reason codes (debug["reason_by_decoder"])', loc='left', fontsize=9)
    fig.suptitle('v2 spatial-subsequence steps on one synthetic decoder trace (default parameters)', fontsize=12)
    out_path = OUT_DIR / out_name
    fig.savefig(out_path, dpi=130, facecolor='white')
    plt.close(fig)
    return out_path


# ==================================================================================================================== #
# Per-run metrics and evidence                                                                                          #
# ==================================================================================================================== #
## Gaussian posteriors (width in cm) so the PLI score varies; NaN = uniform column. Bin 7 is a 1-bin flicker.
METRIC_TRACE: List[float] = [nan, 70, 82, 95, 91, 104, 118, 230, 131, 145, 158, 170, 165, nan]
METRIC_WIDTHS: List[float] = [0, 5, 6, 4, 7, 5, 9, 6, 5, 11, 6, 5, 7, 0]
METRIC_SPIKE_RATES: List[float] = [0.05, 0.3, 0.35, 0.25, 0.3, 0.4, 0.2, 0.3, 0.35, 0.15, 0.3, 0.35, 0.3, 0.05]  # per cell per bin, 40 cells
METRIC_MASS_SHARE: List[float] = [0.3, 0.7, 0.8, 0.75, 0.65, 0.85, 0.6, 0.4, 0.8, 0.7, 0.75, 0.85, 0.8, 0.3]


def gaussian_posterior(trace: List[float], widths: List[float]) -> np.ndarray:
    P = np.full((len(X_CENTERS), len(trace)), 1.0 / len(X_CENTERS))
    for j, (v, w) in enumerate(zip(trace, widths)):
        if np.isfinite(v):
            col = np.exp(-0.5 * ((X_CENTERS - float(v)) / float(w)) ** 2)
            P[:, j] = col / col.sum()
    return P


def metrics_figure(out_name: str) -> Path:
    n_t = len(METRIC_TRACE)
    P = gaussian_posterior(METRIC_TRACE, METRIC_WIDTHS)
    spk = np.random.default_rng(3).poisson(np.tile(np.asarray(METRIC_SPIKE_RATES), (40, 1))).astype(float)
    mass = np.asarray(METRIC_MASS_SHARE, dtype=float)
    common = dict(decoder_track_length_by_decoder={'long_LR': TRACK_LEN}, return_debug=True)
    edges = np.arange(n_t + 1) * DT
    df1, dbg1 = S.extract_spatial_subsequences({'long_LR': P}, {'long_LR': X_EDGES}, edges, 0.0, n_t * DT, algorithm='v1', **common)
    df2, dbg2 = S.extract_spatial_subsequences({'long_LR': P}, {'long_LR': X_EDGES}, edges, 0.0, n_t * DT, algorithm='v2', spike_count_by_decoder={'long_LR': spk}, mass_share_by_decoder={'long_LR': mass}, **common)
    assert len(df2) == 1, df2
    row = df2.iloc[0]
    raw = np.asarray(dbg2['raw_map_by_decoder']['long_LR'], dtype=float)
    reason = np.asarray(dbg2['reason_by_decoder']['long_LR'], dtype=object)
    members = np.arange(int(row['start_bin']), int(row['end_bin']) + 1)
    members = members[reason[members] == 'kept']
    centers = 0.5 * (edges[:-1] + edges[1:])
    x = raw[members]
    t_ms = 1e3 * centers

    fig = plt.figure(figsize=(14.0, 8.6))
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1.7, 1.0], height_ratios=[2.6, 0.9, 0.9], hspace=0.35, wspace=0.14, top=0.92, bottom=0.07, left=0.06, right=0.985)
    ax = fig.add_subplot(gs[0, 0])
    ax_pli = fig.add_subplot(gs[1, 0], sharex=ax)
    ax_ev = fig.add_subplot(gs[2, 0], sharex=ax)
    ax_tab = fig.add_subplot(gs[:, 1])
    t_edges_ms = 1e3 * edges

    ## (a) posterior, members, flicker, fitted line and the geometric metrics
    ax.imshow(P, origin='lower', aspect='auto', interpolation='nearest', cmap='Greys', extent=(t_edges_ms[0], t_edges_ms[-1], X_EDGES[0], X_EDGES[-1]), vmin=0.0, vmax=float(np.nanmax(P)) * 0.9)
    ax.plot(t_ms[members], x, '-o', color=DIR_COLORS[1], linewidth=2.0, markersize=4.5, zorder=4, label='member bins (MAP)')
    flick_bins = np.flatnonzero(reason == 'intr')
    ax.scatter(t_ms[flick_bins], raw[flick_bins], s=60, color=FLICK_COLOR, marker='D', zorder=5, label='flicker inside the run (intrusion, not a member)')
    slope, intercept = np.polyfit(t_ms[members], x, 1)
    tt = np.array([t_ms[members[0]], t_ms[members[-1]]])
    ax.plot(tt, slope * tt + intercept, '--', color='0.15', linewidth=1.2, zorder=3, label=f'least-squares line (linear_fit_r = {row["linear_fit_r"]:+.3f})')
    ## span: min..max of members (right side); displacement: first -> last (left side)
    x_right = t_edges_ms[-1] - 6.0
    ax.annotate('', xy=(x_right, float(np.max(x))), xytext=(x_right, float(np.min(x))), arrowprops=dict(arrowstyle='<->', color='#2ca02c', lw=1.8))
    ax.text(x_right - 6.0, 0.5 * (np.max(x) + np.min(x)), f'span_cm\n{row["span_cm"]:.1f}', color='#2ca02c', ha='right', va='center', fontsize=8, fontweight='bold')
    ax.hlines([float(np.max(x)), float(np.min(x))], t_ms[members].min(), x_right, colors='#2ca02c', linestyles=':', linewidth=0.9)
    x_left = t_edges_ms[0] + 8.0
    ax.annotate('', xy=(x_left, float(x[-1])), xytext=(x_left, float(x[0])), arrowprops=dict(arrowstyle='-|>', color='#9467bd', lw=1.8))
    ax.text(x_left + 3.0, 0.5 * (x[0] + x[-1]) + 30.0, f'displacement_cm\n|last - first| = {row["displacement_cm"]:.1f}', color='#9467bd', ha='left', va='center', fontsize=8, fontweight='bold')
    ax.hlines([float(x[0]), float(x[-1])], x_left, [t_ms[members[0]], t_ms[members[-1]]], colors='#9467bd', linestyles=':', linewidth=0.9)
    ## largest step between consecutive members
    steps = np.abs(np.diff(x))
    k = int(np.argmax(steps))
    ax.plot(t_ms[members[k:k + 2]], x[k:k + 2], color='#d62728', linewidth=3.5, alpha=0.55, zorder=3)
    ax.annotate(f'max_step_cm = {row["max_step_cm"]:.1f}', xy=(np.mean(t_ms[members[k:k + 2]]), np.mean(x[k:k + 2])), xytext=(np.mean(t_ms[members[k:k + 2]]) + 10.0, np.mean(x[k:k + 2]) - 55.0),
        fontsize=8, color='#d62728', arrowprops=dict(arrowstyle='-', color='#d62728'))
    ## the small backtracks the path length includes
    ax.text(t_ms[members[3]], x[3] - 18.0, f'backtrack {x[2] - x[3]:.1f} cm\n(< same_thresh_cm: same leg)', fontsize=7, ha='center', va='top', color='0.25')
    ax.text(t_ms[members[-1]], x[-1] + 14.0, f'retreat {x[-2] - x[-1]:.1f} cm', fontsize=7, ha='center', va='bottom', color='0.25')
    ## duration: start edge of the first member to the stop edge of the last
    y_dur = X_EDGES[0] + 10.0
    ax.annotate('', xy=(1e3 * float(row['end_t']), y_dur), xytext=(1e3 * float(row['start_t']), y_dur), arrowprops=dict(arrowstyle='<->', color='0.2', lw=1.5))
    ax.text(1e3 * 0.5 * (row['start_t'] + row['end_t']), y_dur + 4.0, f'duration_s = end_t - start_t = {1e3 * row["duration_s"]:.0f} ms', ha='center', va='bottom', fontsize=8)
    ax.set_ylabel('position (cm)', fontsize=8)
    ax.set_ylim(X_EDGES[0], X_EDGES[-1])
    ax.legend(loc='upper left', fontsize=7.5, frameon=True, framealpha=0.9)
    ax.set_title('a. One v2 run: geometric metrics are computed on member bins only (the flicker is excluded)', loc='left', fontsize=9.5)
    ax.tick_params(labelsize=7, labelbottom=False)

    ## (b) PLI score
    score = np.asarray(dbg2['score_by_decoder']['long_LR'], dtype=float)
    bar_colors = [REASON_COLORS['pli'] if (r == 'pli') else (FLICK_COLOR if r == 'intr' else '#9ecae1') for r in reason]
    ax_pli.bar(t_ms, score, width=1e3 * DT * 0.85, color=bar_colors, edgecolor='none')
    ax_pli.axhline(float(dbg2['position_like_score_cutoff']), color=REASON_COLORS['pli'], linestyle='--', linewidth=1.0)
    ax_pli.text(t_edges_ms[-1], float(dbg2['position_like_score_cutoff']) + 0.02, 'cutoff 0.55', ha='right', va='bottom', fontsize=7, color=REASON_COLORS['pli'])
    ax_pli.hlines(float(row['mean_pli_score']), t_ms[members[0]], t_ms[members[-1]], colors='k', linewidth=1.6)
    ax_pli.text(t_ms[members[0]], float(row['mean_pli_score']) + 0.04, f'mean_pli_score {row["mean_pli_score"]:.3f} (member bins)', va='bottom', fontsize=7.5)
    ax_pli.set_ylim(0.0, 1.0)
    ax_pli.set_ylabel('PLI score', fontsize=8)
    ax_pli.set_title('b. Position-likeness per bin (purple = gated out; wider posteriors score lower)', loc='left', fontsize=9.5)
    ax_pli.tick_params(labelsize=7, labelbottom=False)

    ## (c) evidence: active cells (bars) and pseudo2D mass share (line)
    ev = dbg2['evidence_by_decoder']['long_LR']
    active = np.asarray(ev['active_cells'], dtype=float)
    ax_ev.bar(t_ms, active, width=1e3 * DT * 0.85, color=['#c7e9c0' if (r == 'kept') else '0.85' for r in reason], edgecolor='none')
    ax_ev.hlines(float(row['mean_active_cells']), t_ms[members[0]], t_ms[members[-1]], colors='#238b45', linewidth=1.6)
    ax_ev.text(t_ms[members[0]], 0.6, f'mean_active_cells {row["mean_active_cells"]:.1f}', ha='left', va='bottom', fontsize=7.5, color='#238b45', fontweight='bold')
    ax_ev.set_ylabel('active cells', fontsize=8, color='#238b45')
    ax_mass = ax_ev.twinx()
    ax_mass.plot(t_ms, np.asarray(ev['mass_share'], dtype=float), '-o', color='#636363', markersize=3, linewidth=1.0)
    ax_mass.hlines(float(row['mean_mass_share']), t_ms[members[0]], t_ms[members[-1]], colors='k', linestyles='--', linewidth=1.3)
    ax_mass.text(t_ms[members[-1]], 0.04, f'mean_mass_share {row["mean_mass_share"]:.2f} (dashed)', ha='right', va='bottom', fontsize=7.5, fontweight='bold')
    ax_mass.set_ylim(0.0, 1.05)
    ax_mass.set_ylabel('pseudo2D mass share', fontsize=8)
    ax_mass.tick_params(labelsize=7)
    ax_ev.set_title('c. Evidence (reported, not gated by default): spikes from decoder_results.spkcount, share of the joint pseudo2D posterior', loc='left', fontsize=9.5)
    ax_ev.set_xlabel('time in PBE (ms)', fontsize=8)
    ax_ev.tick_params(labelsize=7)
    ax_ev.set_xlim(t_edges_ms[0], t_edges_ms[-1])

    ## (d) the v1 vs v2 rows for this trace
    ax_tab.axis('off')
    v1_rows = [f'{int(r["start_bin"])}-{int(r["end_bin"])}' for _, r in df1.iterrows()]
    cell_rows = [
        ('runs found', f'{len(df1)}: bins {", ".join(v1_rows)}', f'1: bins {int(row["start_bin"])}-{int(row["end_bin"])}'),
        ('n_member_bins', ' + '.join(str(int(v)) for v in df1['n_member_bins']), f'{int(row["n_member_bins"])}'),
        ('n_intrusion_bins', ' + '.join(str(int(v)) for v in df1['n_intrusion_bins']), f'{int(row["n_intrusion_bins"])} (the flicker)'),
        ('total_distance_traveled', ' + '.join(f'{v:.1f}' for v in df1['total_distance_traveled']), f'{row["total_distance_traveled"]:.1f} (path length)'),
        ('track_coverage_score', ' + '.join(f'{v:.3f}' for v in df1['track_coverage_score']), f'{row["track_coverage_score"]:.3f} (span / 214 cm)'),
        ('displacement_cm', '-', f'{row["displacement_cm"]:.1f}'),
        ('span_cm', '-', f'{row["span_cm"]:.1f}'),
        ('duration_s', '-', f'{row["duration_s"]:.3f}'),
        ('speed_cm_per_s', '-', f'{row["speed_cm_per_s"]:.0f} (displacement / duration)'),
        ('linear_fit_r', '-', f'{row["linear_fit_r"]:+.3f}'),
        ('max_step_cm', '-', f'{row["max_step_cm"]:.1f}'),
        ('mean_pli_score', '-', f'{row["mean_pli_score"]:.3f}'),
        ('mean_active_cells', '-', f'{row["mean_active_cells"]:.1f}'),
        ('mean_mass_share', '-', f'{row["mean_mass_share"]:.3f}'),
    ]
    tab = ax_tab.table(cellText=[list(r) for r in cell_rows], colLabels=['column', 'v1', 'v2'], loc='upper center', cellLoc='left', colLoc='left', colWidths=[0.31, 0.29, 0.40])
    tab.auto_set_font_size(False)
    tab.set_fontsize(7.5)
    tab.scale(1.0, 1.55)
    for (r_i, c_i), cell in tab.get_celld().items():
        cell.set_edgecolor('0.8')
        if r_i == 0:
            cell.set_facecolor('0.92')
            cell.set_text_props(fontweight='bold')
    ax_tab.set_title('d. The same trace in v1 and v2 (default parameters)', loc='left', fontsize=9.5)
    ax_tab.text(0.0, 0.03, 'v1 cuts the run at the flicker: bins 7-8 are too short,\nso the 230 cm flicker and the 131 cm bin after it are lost,\nand the event is reported as two shorter runs.\n\n'
        'v2 sets the flicker aside, keeps one 11-bin run,\nand reports its displacement, span, duration, speed,\nfit and evidence.', transform=ax_tab.transAxes, fontsize=8, va='bottom', ha='left')
    fig.suptitle('What v2 reports for each run (synthetic Gaussian posteriors; 25 ms bins; 40 cells)', fontsize=12)
    out_path = OUT_DIR / out_name
    fig.savefig(out_path, dpi=130, facecolor='white')
    plt.close(fig)
    return out_path


# ==================================================================================================================== #
# Redundancy flag -> downstream phenotypes / RE classes                                                                 #
# ==================================================================================================================== #
_RAMP = list(np.linspace(60.0, 200.0, 12))
DOWNSTREAM_CASES: List[Dict[str, Any]] = [
    dict(title='1. One decoder', traces={'long_LR': _RAMP}),
    dict(title='2. long_LR and long_RL decode the same path', traces={'long_LR': _RAMP, 'long_RL': [v + 3.0 for v in _RAMP]}),
    dict(title='3. Two tracks, two different paths', traces={'long_LR': _RAMP, 'short_RL': list(np.linspace(220.0, 80.0, 12))}),
]


def downstream_tables() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Dict[int, Tuple[str, str]]]]:
    """v1 / v2 tables for DOWNSTREAM_CASES (one epoch each) and the phenotype / RE class each downstream setting assigns."""
    from pyphoplacecellanalysis.Analysis.Decoder import pbe_traj_phenotypes as PT
    sess = 'kdiba_synthetic_one_2000-1-01_00-00-00'
    pieces = {'v1': [], 'v2': []}
    parents = []
    t0 = 0.0
    for ei, case in enumerate(DOWNSTREAM_CASES):
        n_t = max(len(v) for v in case['traces'].values())
        post = {k: one_hot_posterior(list(v)) for k, v in case['traces'].items()}
        for algorithm in ('v1', 'v2'):
            df, _ = S.extract_spatial_subsequences(post, {k: X_EDGES for k in post}, t0 + np.arange(n_t + 1) * DT, t0, t0 + n_t * DT, epoch_idx=ei, decoder_track_length_by_decoder={k: TRACK_LEN for k in post}, algorithm=algorithm)
            pieces[algorithm].append(df)
        parents.append(dict(session_name=sess, epoch_idx=ei, parent_epoch_start=t0, parent_epoch_stop=t0 + n_t * DT))
        t0 += n_t * DT + 1.0
    v1 = pd.concat(pieces['v1'], ignore_index=True).assign(session_name=sess)
    v2 = pd.concat(pieces['v2'], ignore_index=True).assign(session_name=sess)
    parents_df = pd.DataFrame(parents)
    outcomes: Dict[str, Dict[int, Tuple[str, str]]] = {}
    for label, table, drop in (('v1', v1, False), ('v2', v2, False), ('v2, drop_redundant_spatial_runs=True', v2, True)):
        ph = PT.classify_both_methods(table, None, parent_epochs_df=parents_df, drop_redundant_spatial_runs=drop)[PT.TrajLikeMethod.spatial_pli.value]
        mt = PT.compute_multi_template_replay_both_methods(table, None, parent_epochs_df=parents_df, drop_redundant_spatial_runs=drop, n_shuffles=20, debug_print=False)[PT.TrajLikeMethod.spatial_pli.value]
        ev = mt.events_df
        outcomes[label] = {int(r['epoch_idx']): (str(r['phenotype']), str(ev.loc[pd.to_numeric(ev['epoch_idx']) == int(r['epoch_idx']), 're_class'].iloc[0])) for _, r in ph.iterrows()}
    return v1, v2, parents_df, outcomes


def downstream_figure(out_name: str) -> Path:
    v1, v2, _parents, outcomes = downstream_tables()
    fig = plt.figure(figsize=(15.0, 6.4))
    gs = GridSpec(3, len(DOWNSTREAM_CASES), figure=fig, height_ratios=[2.2, 0.62, 0.8], hspace=0.3, wspace=0.08, top=0.88, bottom=0.02, left=0.05, right=0.99)
    for ei, case in enumerate(DOWNSTREAM_CASES):
        ax = fig.add_subplot(gs[0, ei])
        n_t = max(len(v) for v in case['traces'].values())
        sub = v2[v2['epoch_idx'] == ei]
        for name, trace in case['traces'].items():
            trace = np.asarray(trace, dtype=float)
            rows = sub[sub['decoder_name'] == name]
            is_red = (len(rows) > 0) and (str(rows['redundant_with'].iloc[0]) not in ('', 'nan'))
            ax.plot(np.arange(n_t), trace, marker='o', linestyle='--' if is_red else '-', color=DECODER_COLORS.get(name, 'k'), linewidth=2.0, markersize=4,
                label=f'{name}' + (f' (redundant_with = {rows["redundant_with"].iloc[0]})' if is_red else ''))
        ax.set_ylim(*Y_LIM)
        ax.set_xlim(-0.5, n_t - 0.5)
        ax.set_title(case['title'], loc='left', fontsize=10, fontweight='bold')
        ax.legend(loc='upper left', fontsize=7.5, frameon=False)
        ax.set_xlabel('time bin (25 ms)', fontsize=7)
        ax.tick_params(labelsize=7)
        if ei == 0:
            ax.set_ylabel('MAP (cm)', fontsize=8)
        ## v2 rows
        ax_rows = fig.add_subplot(gs[1, ei])
        ax_rows.axis('off')
        cells = [[str(r['decoder_name']), str(int(r['n_decoders_in_joint'])), str(int(r['n_decoders_in_joint_nonredundant'])), (str(r['redundant_with']) or '-')] for _, r in sub.iterrows()]
        t1 = ax_rows.table(cellText=cells, colLabels=['v2 row: decoder', 'n_decoders_in_joint', '..._nonredundant', 'redundant_with'], loc='upper center', cellLoc='center')
        t1.auto_set_font_size(False)
        t1.set_fontsize(7.5)
        t1.scale(1.0, 1.35)
        ## downstream outcomes
        ax_out = fig.add_subplot(gs[2, ei])
        ax_out.axis('off')
        cells = [[label, outcomes[label][ei][0], outcomes[label][ei][1]] for label in outcomes.keys()]
        t2 = ax_out.table(cellText=cells, colLabels=['spatial table fed downstream', 'phenotype', 'RE class'], loc='upper center', cellLoc='center', colWidths=[0.5, 0.27, 0.2])
        t2.auto_set_font_size(False)
        t2.set_fontsize(7.5)
        t2.scale(1.0, 1.35)
        for tab in (t1, t2):
            for (r_i, _c_i), cell in tab.get_celld().items():
                cell.set_edgecolor('0.8')
                if r_i == 0:
                    cell.set_facecolor('0.92')
        for (r_i, c_i), cell in t2.get_celld().items():
            if (r_i > 0) and (c_i > 0) and (cells[r_i - 1][c_i] != cells[0][c_i]):
                cell.set_facecolor('#fde0dd')
    fig.suptitle('How v2\'s redundancy flag reaches downstream analyses (classify_both_methods phenotype; compute_multi_template_replay RE class)\n'
        'Off by default: pass drop_redundant_spatial_runs=True to count a duplicated path once. Pink = differs from v1.', fontsize=11)
    out_path = OUT_DIR / out_name
    fig.savefig(out_path, dpi=130, facecolor='white')
    plt.close(fig)
    return out_path


if __name__ == '__main__':
    written = [
        case_grid(CASES_SINGLE, 'fig1_v1_vs_v2_single_decoder.png', 'v1 vs v2 on single-decoder synthetic epochs (left v1, right v2; strip = per-bin reason code)'),
        case_grid(CASES_JOINT, 'fig2_v1_vs_v2_joint_grouping.png', 'v1 vs v2 joint grouping on multi-decoder synthetic epochs (shaded = joint group)'),
        step_figure('fig3_v2_step_by_step.png'),
        metrics_figure('fig4_v2_run_metrics.png'),
        downstream_figure('fig5_v2_redundancy_downstream.png'),
    ]
    for p in written:
        print('wrote', p)
    if '--print' in sys.argv:
        for case in CASES_SINGLE + CASES_JOINT + [dict(title='STEP_TRACE', traces={'long_LR': STEP_TRACE})]:
            print('\n###', case['title'])
            for algorithm in ('v1', 'v2'):
                df, dbg = extract(case['traces'], algorithm)
                cols = [c for c in ['joint_subsequence_idx', 'decoder_name', 'direction', 'start_bin', 'end_bin', 'n_intrusion_bins', 'n_decoders_in_joint', 'n_decoders_in_joint_nonredundant', 'redundant_with'] if c in df.columns]
                print(f' [{algorithm}]', df[cols].to_string(index=False) if len(df) else '(no runs)')
                for name in dbg['decoder_names']:
                    print('   ', f'{name:9s}', ''.join(REASON_LETTER.get(str(r), '?') for r in dbg['reason_by_decoder'][name]))
        _v1, _v2, _parents, _outcomes = downstream_tables()
        print('\n### downstream outcomes (phenotype, RE class) per DOWNSTREAM_CASES epoch')
        for label, per_epoch in _outcomes.items():
            print(f'  {label}: {per_epoch}')
