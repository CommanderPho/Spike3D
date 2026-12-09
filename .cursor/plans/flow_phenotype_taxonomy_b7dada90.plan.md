---
name: Flow phenotype taxonomy
overview: Post-hoc four-way PBE phenotype classifier run on both yesterday’s traj-like CSV substrates (spatial PLI+heuristic joints and posterior-flow runs), then merged onto FAT for side-by-side comparison.
todos:
  - id: phenotype-module
    content: "Add pbe_traj_phenotypes.py: shared run schema adapters + classify_parent_epochs for spatial and flow CSVs"
    status: completed
  - id: fat-merge
    content: Add merge_pbe_traj_phenotypes_onto_fat_df with method-prefixed columns (spatial_* and flow_*)
    status: completed
  - id: unit-tests
    content: Synthetic tests for both adapters + shared concurrent/multiplex/solo/non_replay priority
    status: completed
  - id: notebook-section
    content: Classify both CSVs, FAT merge, and agreement/confusion panels in archive notebook
    status: completed
isProject: false
---

# Dual-method traj-like PBE phenotype taxonomy

## Decision (locked)

- **CSV-only / post-hoc:** no pipeline recompute. Use already-exported:
  - `(spatial_subsequences_df)` via `load_spatial_subsequences_csvs` — **method 1: heuristic + pos-like (PLI + MAP partition + joint merge)**
  - `(posterior_flow_trajectories_df)` via `load_posterior_flow_trajectories_csvs` — **method 2: flow**
- **Same phenotype rules** applied independently to each method’s normalized run table so labels are comparable.
- **Do not use** `PBEFlickering` for these labels.
- **Non-replay** = parent PBEs with no qualifying traj-like runs under that method. Requires a parent-PBE universe (`FAT_df` / parent epochs) so empty epochs are labeled instead of omitted.
- Outside-PBE `non_pbe` intervals remain out of scope for v1.

## Shared phenotype definitions (per parent PBE, per method)

Normalize each CSV into a common run schema, then classify:

| column | meaning |
|--------|---------|
| `session_name`, `epoch_idx`, `parent_epoch_start`, `parent_epoch_stop` | parent PBE identity |
| `decoder_name`, `start_t`, `end_t` | traj-like interval |
| `n_bins` | length gate |
| `quality` | method-specific score used for thresholding |
| `track_context` | `Long` / `Short` from `decoder_name` |
| `method` | `spatial_pli` or `flow` |

Qualify a run when `n_bins >= min_bins` and `quality >= quality_thresh` (method-specific defaults; notebook-tunable).

```mermaid
flowchart TD
  runs["score-gated traj-like runs"]
  overlap{"any time-overlap of runs on 2+ decoders?"}
  switch{"2+ track contexts in time order without overlap?"}
  anyRun{"any qualifying run?"}
  concurrent["concurrent"]
  multiplex["time_multiplex"]
  solo["solo_context"]
  nonReplay["non_replay"]
  runs --> overlap
  overlap -->|yes| concurrent
  overlap -->|no| switch
  switch -->|yes| multiplex
  switch -->|no| anyRun
  anyRun -->|yes| solo
  anyRun -->|no| nonReplay
```

| Class | Rule (identical for both methods) |
|-------|------|
| **concurrent** | ∃ overlapping `[start_t, end_t]` from ≥2 distinct `decoder_name`s, each a qualifying run ("traj-like in all"). |
| **time_multiplex** | No concurrent overlap; ≥2 track contexts (Long/Short) as non-overlapping successive qualifying runs. |
| **solo_context** | Qualifying runs exist; all map to one track context. |
| **non_replay** | Zero qualifying runs for that parent epoch under this method. |

Mutually exclusive primary label via that priority. Also emit multi-hot booleans and summary columns (`n_qualifying_runs`, `n_active_decoders`, `n_active_track_contexts`, `max_concurrent_decoders`, `coverage_frac`, `dominant_track_context`, `best_quality`).

### Method adapters (CSV → common runs)

**`spatial_pli`** from `(spatial_subsequences_df)`:

- One run row per decoder member of a joint (`decoder_name`, `start_t`, `end_t`).
- `n_bins` ← `n_member_bins`; `quality` ← `track_coverage_score` (fallback: `total_distance_traveled`).
- Do **not** shortcut concurrent via `n_decoders_in_joint` alone — use the shared interval-overlap classifier so comparison with flow is fair. Keep `n_decoders_in_joint` as an optional diagnostic column on the adapter output.

**`flow`** from `(posterior_flow_trajectories_df)`:

- One run row per flow trajectory.
- `n_bins` ← `n_bins`; `quality` ← `score`.

## Implementation

### 1. New module

[`pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/pbe_traj_phenotypes.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\pbe_traj_phenotypes.py):

- `TrajPhenotype` enum / `TrajLikeMethod` enum (`spatial_pli`, `flow`)
- `runs_from_spatial_subsequences_df(spatial_df, ...) -> runs_df`
- `runs_from_flow_trajectories_df(flow_df, ...) -> runs_df`
- `qualify_traj_runs(runs_df, quality_thresh=..., min_bins=...) -> runs_df`
- `classify_parent_epochs_from_traj_runs(runs_df, parent_epochs_df=None, method=...) -> phenotypes_df`
- `classify_both_methods(spatial_df, flow_df, parent_epochs_df=None, ...) -> Dict[str, pd.DataFrame]` returning `{ 'spatial_pli': ..., 'flow': ... }`
- Shared `_subfn_*` interval helpers for overlap / multiplex

### 2. FAT merge

In [`AcrossSessionResults.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\AcrossSessionResults.py):

- `merge_pbe_traj_phenotypes_onto_fat_df(fat_df, phenotypes_by_method, ...)`
- Prefix transferred columns by method: `spatial_pli_phenotype`, `flow_phenotype`, `spatial_pli_is_concurrent`, `flow_is_concurrent`, …
- Preserve FAT row count; join on session + parent start (same tolerance pattern as flickering merge).
- Derived agreement column: `traj_phenotype_agree` (`spatial_pli_phenotype == flow_phenotype`).

### 3. Tests

[`tests/test_pbe_traj_phenotypes.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\tests\test_pbe_traj_phenotypes.py):

- Shared classifier: concurrent / multiplex / solo / non_replay / priority
- Spatial adapter maps `n_member_bins` → `n_bins` and still detects concurrent via overlap of two decoder rows
- Flow adapter maps `score` → `quality`
- `classify_both_methods` returns both keys; disagreement case covered

### 4. Notebook

In [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb), after spatial + flow CSV loads:

- `classify_both_methods(spatial_df, flow_df, parent_epochs_df=FAT_pbe_rows)`
- Merge onto `FAT_df`
- Panels: class counts by method; confusion / agreement matrix (`spatial_pli` vs `flow`); pre/post-delta rates; table of disagreeing epochs

No batch export changes. No flickering recompute.

## Out of scope

- Replacing/deleting `PBEFlickering` or rewriting detectors
- Classifying true `non_pbe` session intervals
- Joint-merging inside the flow detector
- Forcing spatial `n_decoders_in_joint` to define concurrent (diagnostic only)
