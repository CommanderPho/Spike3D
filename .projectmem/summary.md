# projectmem - Spike3D

_Last updated: 2026-12-11_

## Project purpose
Primary 3D Analysis Package

## Recent issues
- No issues logged yet.

## Decisions
- V2 shuffle significance uses only ss2_mseq_len/tcov/dtrav (longest kept run). ss2_sum_seq_* and the six older ss2_* stay computed and z-scored, including overlays, but are excluded from the significance test. enable_spatial_v2_shuffle_scoring stays default-on; no runs score 0. [pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py]
- Batch shuffle recompute is continued_run only: epoch_score_shuffle_analysis is added there with drop_previous_result_and_compute_fresh=True. final_run and figure_run do not force-recompute it and do not purge, so they use the continued_run global result. Chain with --phases 12. [Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy]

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
