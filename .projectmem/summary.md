# projectmem - Spike3D

_Last updated: 2026-12-11_

## Project purpose
Primary 3D Analysis Package

## Recent issues
- No issues logged yet.

## Decisions
- Shuffle significance now also scores each shuffle with SpatialSubsequenceExtraction algorithm='v2' (compute_shuffle_v2_score_arrays -> ss2_* metrics, 0 when no runs), on by default via enable_spatial_v2_shuffle_scoring; v1-era heuristic metrics kept alongside. ss2_*_z included in batch heuristic...

## Notes
- post-hoc copy Globus scripts
- export_decoded_posteriors_h5 alongside current
- spatial_subseq_steps_epoch_start_ts
- delta aligned columns
- spatial_subseq_steps_epoch_start_t_dict
- bb
- gg
- got subsequence FigS8 working
- S8
- b

## Key files
- `EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`
- `EXTERNAL/LinkedFiguresPilot/linked_figures.py`
- `EXTERNAL/LinkedFiguresPilot/figure_manifest.toml`
- `EXTERNAL/LinkedFiguresPilot/README.md`
- `EXTERNAL/LinkedFiguresPilot/tests/test_linked_figures.py`
- `EXTERNAL/LinkedFiguresPilot/sync_figures.py`
- `pyproject.toml`
- `uv.lock`
- `2026-09-14_GreatlakesBatchRunInstructions.md`
- `.cursor/plans/post-complete_globus_transfer_58336619.plan.md`
- `.cursor/plans/epoch_browser_find_nearest_time_3b9712f5.plan.md`
- `EXTERNAL/VSCode_Workspaces/.gitignore`
- `EXTERNAL/LinkedFiguresPilot/tests/conftest.py`
- `EXTERNAL/LinkedFiguresPilot/.gitignore`
- `EXTERNAL/VectorCraft_Scripting/README.md`
- `EXTERNAL/VectorCraft_Scripting/src/vectorcraft_scripting/scripts/__init__.py`
- `EXTERNAL/LinkedFiguresPilot/tests/test_sync_figures.py`
- `.claude/settings.local.json`
- `scripts/copy_gen_scripts_logs.py`
- `scripts/copy_collected_outputs.py`

## Open questions
- None logged yet.
