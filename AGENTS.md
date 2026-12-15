# AGENTS.md

<!-- >>> projectmem bridge >>> -->
## projectmem (MANDATORY)

This project uses projectmem for persistent memory + workflow rules.

This project is registered with projectmem as **spike3d**.
Pass `project="spike3d"` on any projectmem tool call.

SESSION START — call `start_session()` once, BEFORE answering ANY
question about this project. It returns the project's mandatory
workflow rules, the memory summary and the current plan in one
response. Do NOT answer from conversation history or by re-reading
package.json / README / source files. Call `get_project_map()` only
when the file layout matters.

BEFORE modifying ANY file:
  - Call `precheck_file(file_path)` — check failure history first.

DURING work — use MCP write tools, NEVER edit `.projectmem/`
files directly via filesystem write:
  - On a bug discovery → `log_issue(summary, location)`.
  - After each fix attempt → `record_attempt(summary, outcome, issue_id)`.
  - After confirmation → `record_fix(summary, issue_id)`.
    Pass the id `log_issue` returned: while several issues are open,
    both calls are refused without it.
  - On a design choice → `add_decision(summary)`.
  - On a gotcha / setup detail → `add_note(summary)`.
  - When a new decision REPLACES an older one → pass
    `supersedes="<old event id>"` to `add_decision`. The log stays
    append-only; the old decision is tagged retired and drops out of
    summary.md, so the summary never shows two answers to the same
    question. add_decision replies with each decision's id;
    search_events(query) finds older ones.

Editing `.projectmem/summary.md` or `.projectmem/PROJECT_MAP.md`
directly bypasses event logging and breaks audit replay. The
summary file regenerates from `events.jsonl` automatically — write
via the MCP tools and the summary will follow.

Do not re-scan source files when MCP tools can give you the same
answer for a fraction of the tokens a re-scan costs. This is not optional.
<!-- <<< projectmem bridge <<< -->

## Learned User Preferences

- Do not pollute the module top-level namespace with new helper functions; keep related functionality localized to the feature that uses it.
- Single-use helpers should be nested inside their caller as `_subfn_*` functions placed at the top of the function body.
- Prefer (private) `@classmethod`s on the owning class over top-level functions, and always use `@classmethod` instead of `@staticmethod`.
- In plots, time axes should be shown in seconds and never use scientific notation.
- For new plots/debug overlays, reuse the user's existing display conventions and previously tuned settings (label formatting, overlay styles, sizes) verbatim instead of inventing new styling.
- New algorithm versions (e.g. v2 heuristics) must be iterative improvements alongside the existing version: don't break the pipeline or change existing outputs/metrics, and keep the user's own thresholds/parameters rather than substituting values from papers.
- Shuffle significance uses the V2 heuristic by default. The primary shuffled metrics are the main-sequence values `ss2_mseq_len`, `ss2_mseq_tcov`, and `ss2_mseq_dtrav`; also store `ss2_sum_seq_len`, `ss2_sum_seq_tcov`, and `ss2_sum_seq_dtrav`, but do not use those sum metrics for significance.
- Publication figures follow the PhoDiba2023 guidelines used by the other publication figures (6.5 in wide, fixed font sizes, and the shared figure constants).
- For Figure 5 Long/Short occupancy, merge across-direction decoders (`long_LR+long_RL`, `short_LR+short_RL`) with `merge_across_direction=True` by default and Long/Short legend colors; locked variants (conf≥0.9 soft, per-decoder MAP soft, subseq-reject) append as extra rows on the same mosaic via `long_short_variants=` rather than separate exports.
- Heuristic-derived products such as spatial subsequences and posterior-flow should be computed in the pipeline/heuristic path and saved in the global pickle; figure/export completion functions should reuse those cached results (optional force-recompute) rather than owning nested compute helpers.
- For publication/explanatory heuristic schematics and position-likeness teaching figures, drive panels from a real exported example bundle / curated real posterior columns when one exists rather than synthetic traces; use one consistent decoder across panels so the same example’s processing is clear end-to-end.
- For PLI/position-likeness and V2 MAP-step explanatory panels, lead with the decoded posterior heatmap behind MAP positions (not standalone curves); keep gated-out bins visually greyed in later stages; mark stage-excluded bins with a subtle red-outline label then omit them from subsequent panels; keep bin-index numbers through the retained/kept stage; style kept-run triangle markers with black edges; omit Jump from the legend; when annotating subsequence keep/drop outcomes beside a timeline, keep the same axis order with outcome notes above the runs rather than separate reordered axes.

## Learned Workspace Facts

- The work environment is multi-repo: `Spike3D` (notebooks, `.ipy` batch scripts, uv `.venv`) alongside sibling repos `pyPhoCoreHelpers`, `pyPhoPlaceCellAnalysis`, and `NeuroPy`.
- `pyphoplacecellanalysis/SpecificResults/PendingNotebookCode.py` is the staging area for in-development analysis/plotting code called from notebooks; `SpatialSubsequencePosthocExplorer` there owns post-hoc epoch browse/export bundles for heuristic V2 schematics.
- Heuristic-v2 publication schematics live in PhoDiba2023Paper (e.g. `plot_heuristic_v2_subsequence_schematic`) with UneditedSources under `Figure - Heuristic V2 Subsequence`; drive them from `SpatialSubsequencePosthocExplorer` export/load_epoch_example_bundle.
- The CustomMplMultiTab / `SubsequencesPartitioningResult` MAP partition diagnostic is not full heuristic v2; Spatial V1 still uses that class with `use_legacy_partition=True`, while full v2 is `SpatialSubsequenceExtraction.extract_spatial_subsequences(..., algorithm='v2')` (PLI gating, evidence/stationary gates, run keep/drop, and across-decoder joint grouping) and does not use `SubsequencesPartitioningResult`. Side-by-side Spatial V1 vs V2 comparisons should dual-extract with `algorithm='v1'` and `'v2'`, not legacy vs non-legacy partition flags.
- Batch pipelines are driven by `Spike3D/ProcessBatchOutputs_*.ipy` scripts, with per-session completion functions in `pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py`.
- Batch runs on the Great Lakes ("GL") cluster with data on `/nfs/turbo/umms-kdiba` and working copies on scratch; results are copied between turbo and scratch.
- Figure 4 / Fig4-like summary bars default to extreme Short-like/Long-like occupancy (`compute_extreme_context_occupancy` → `fig_summary` + usual `*_SummaryStats_*` stems); session-mean `P_Short` is secondary (`fig_summary_mean_P_Short` + `mean_P_Short_*` stems). Escape hatch: `summary_bar_primary='mean_P_Short'`; legacy `enable_extreme_occupancy_summary_bars=False` (when the new key is omitted) also selects mean primacy. When extreme is primary, `fig_summary_extreme` aliases `fig_summary`.
- Figure 5 measured-vs-decoded occupancy mosaics export via `Figure5.export_decoded_occupancy_mosaics` from `(fig5_time_bin_occupancy_contrib)` under `Figure 5 - Measured v Decoded Occupancy`; pass `long_short_variants=_fig5_ls_variants` so conf90 / MAP / subseq-reject append as extra mosaic rows (`Conf90PBEs`, `MAPPBEs`, `SubseqRejectPBEs`, plus matching `*Replays` when heuristic-filtered is present) rather than separate `_LongShort_*` export stems.
- Batch must never read or write the non-suffixed pickles (`loadedSessPickle.pkl`, `output/global_computation_results.pkl`); only custom-suffixed pickles (e.g. `_withNormalComputedReplays-qclu_[...]-frateThresh_2.0`) are used.
- V2 spatial-subsequence / PBE-concat defaults use `context_switch_spatial_algorithm='v2'` (with `drop_redundant_spatial_runs=True`); the core `extract_spatial_subsequences` API still defaults to `algorithm='v1'`. V2 subsequence results are persisted with heuristic pipeline outputs in the global pickle for later CSV/figure export.
- Post-hoc paper analysis loads exported CSVs/H5 from `collected_outputs` (via `known_collected_outputs_paths`), not session pickles; spatial V2 tables use `load_spatial_subsequences_csvs(..., algorithm='v2')`, and V2 shuffle significance needs `ripple_EpochScoreShuffle_df` CSVs with `ss2_*` columns plus transfer-column/`SCORE_EXTREME_MODE` wiring for `sig_ss2_*`.
- When pairing decoded-posteriors H5 ripples with spatial-subsequence CSV rows, resolve epochs by wall-clock start (`parent_epoch_start` / `target_start_t`), not CSV `epoch_idx` alone.
