---
name: Post-complete Globus transfer
overview: Track files each session writes during batch completion, then async-submit a headless Scratch→Apogee Globus transfer for that session’s file list via PhoGlobusHelpers. Default is collected_outputs only; optional CLI also includes session-folder pickles/h5.
todos:
  - id: globus-file-list-api
    content: Add lab_transfers.copy_file_list (multi-bookmark grouping) + scripts/copy_file_list.py in PhoGlobusHelpers
    status: completed
  - id: track-exports
    content: Register collected_outputs writes (+ optional session pickle/h5); session_run_output_paths + manifest
    status: completed
  - id: completion-xfer-fn
    content: Add last-run globus transfer completion fn (opt-in, async; optional include_session_files)
    status: completed
  - id: wire-batch-ipy
    content: Wire --globus-transfer / --globus-include-session-files CLI; register fn last on final_run/figure_run
    status: completed
  - id: status-json
    content: Extend python_template.py.j2 status.json with manifest path + globus_task_ids
    status: completed
isProject: false
---

# Post-complete per-session Globus transfer

## Locked decisions
- **Default scope (A):** files written under `collected_outputs` during the session run.
- **Optional scope (B):** CLI `--globus-include-session-files` also includes session-folder artifacts (`loadedSessPickle*.pkl`, global computation pickle, `pipeline_results.h5` when written this run).
- **Globus mode:** async submit only (job records task id(s) and exits; poll later with `globus_task_status.py`). No Slurm wait.

## Current gaps
- [lab_transfers.py](C:/Users/pho/repos/PhoGlobusHelpers/src/phoglobushelpers/lab_transfers.py) only discovers folders (`copy_collected_outputs` / `copy_gen_scripts_logs`); no explicit file-list API/CLI ([Explore PhoGlobusHelpers transfers](73c3db84-3549-4b00-8a13-2cfefe14ddbd)).
- Batch completion writes many CSVs/PNGs/H5 under `collected_outputs` but **does not** call `register_output_file`; `registered_output_files` is also cleared after figure gen before completions ([Explore batch completion hooks](a1a6a238-62c4-4274-b604-7cdc4a826faf)).
- Natural hooks: last user completion function in `on_complete_success_execution_session`, plus `status.json` in [python_template.py.j2](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Resources/Templates/python_template.py.j2).

```mermaid
flowchart LR
  Exports[Completion exports] --> Tracker[Session output tracker]
  Tracker --> Manifest[run_outputs_manifest.json]
  Manifest --> XferFn[globus_transfer completion fn]
  XferFn --> LabAPI[lab_transfers.copy_file_list]
  LabAPI --> GroupCO[collected_outputs bookmark]
  LabAPI --> GroupData[data bookmark if B]
  GroupCO --> Globus[Scratch to Apogee async]
  GroupData --> Globus
  XferFn --> Status[status.json task ids]
```

## 1. PhoGlobusHelpers: explicit file-list transfer
In [lab_transfers.py](C:/Users/pho/repos/PhoGlobusHelpers/src/phoglobushelpers/lab_transfers.py):
- Add `copy_file_list(paths, *, source="scratch", dest="apogee", synchronous_wait=False, dry_run=False, interactive=False)`.
- Build `active_file_df` rows (`parent_path`, `name`, `last_modified`) from local paths or CSV.
- **Group paths by bookmark root** (`collected_outputs` vs `data` under the remote profile) and submit one `TransferRequest` + `perform_copy_files` per group (prefix rewrite must stay within a single source bookmark path).
- Dest mapping: collected_outputs → Apogee collected_outputs; session Data paths → Apogee data root (add/confirm Apogee data bookmark in [lab_bookmarks.py](C:/Users/pho/repos/PhoGlobusHelpers/src/phoglobushelpers/lab_bookmarks.py) if missing).
- Add thin CLI [scripts/copy_file_list.py](C:/Users/pho/repos/PhoGlobusHelpers/scripts/copy_file_list.py): `--from-csv` / positional paths; `--source`, `--dest`, `--dry-run`, `--login` (optional `--wait` for manual use only; batch path never waits).

## 2. Track exports during completion
In [batch_user_completion_helpers.py](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py):
- Add `register_batch_output_file(curr_active_pipeline, path, metadata=None, result_handler=None)` that:
  - calls `curr_active_pipeline.register_output_file(...)`
  - appends to `result_handler.session_run_output_paths` when present
- Wire common CSV export helpers (`export_marginals_df_csv` / `_subfn_custom_export_df_to_csv` and similar write sites that return `out_path`) to register after successful write.
- Register figure/PNG/H5 export paths at existing return sites (minimal; do not retrofit every unrelated helper).

On [BatchCompletionHandler](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/BatchCompletionHandler.py):
- Add `session_run_output_paths: List[Path]`, `enable_post_complete_globus_transfer: bool = False`, `globus_include_session_files: bool = False`.
- Clear `session_run_output_paths` at the start of `on_complete_success_execution_session` (after any figure-gen clear of registered outputs).
- After the completion-function loop:
  - Always merge tracked paths → manifest (collected_outputs filter for default A).
  - If `globus_include_session_files`: also include this-run session pickle / global pickle / pipeline h5 paths from pipeline attrs when they exist and were written.
  - Write `run_outputs_manifest.json` next to the generated script dir when discoverable (else under `collected_outputs_path / BATCH_DATE_TO_USE / {session}_run_outputs_manifest.json`), with optional `kind` tags (`collected_outputs` | `session_data`).

## 3. Post-complete transfer completion function
Add `globus_transfer_registered_outputs_completion_function` in `batch_user_completion_helpers.py`:
- Skip unless `result_handler.enable_post_complete_globus_transfer` (or kwargs `enable=True`).
- Build path list from tracked/manifest paths; if `globus_include_session_files` / kwargs `include_session_files=True`, include B paths.
- Call `copy_file_list(..., source="scratch", dest="apogee", synchronous_wait=False, interactive=False)`.
- Store `globus_task_ids` + counts into `across_session_results_extended_dict`; Globus errors log + continue unless `fail_on_exception`.
- Register **last** in `final_run` and `figure_run` in [ProcessBatchOutputs_qclus1246789_Only.ipy](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy).

## 4. Batch CLI flags ([ProcessBatchOutputs_qclus1246789_Only.ipy](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy))
- `--globus-transfer` → enable post-complete async Scratch→Apogee for tracked collected_outputs (A).
- `--globus-include-session-files` → also transfer session-folder pickles/h5 (B); auto-enables `--globus-transfer` if omitted (with a clear print).
- Wire into `batch_session_completion_handler_kwargs` / completion override kwargs so generated `run_*.py` jobs inherit the flags.
- Document in CALL EXAMPLES:
  ```bash
  ipython ProcessBatchOutputs_qclus1246789_Only.ipy -- --date 2026-12-09 --computer GL --tbin 0.025 --phases 2 --globus-transfer
  ipython ProcessBatchOutputs_qclus1246789_Only.ipy -- --date 2026-12-09 --computer GL --tbin 0.025 --phases 2 --globus-transfer --globus-include-session-files
  ```

## 5. Persist transfer metadata in `status.json`
In [python_template.py.j2](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Resources/Templates/python_template.py.j2), after `run_specific_batch`:
- Add `outputs_manifest` and `globus_task_ids` to `status.json` when available from completion result / sibling manifest file.

## 6. Ops note
- One-time on GL: `uv run python scripts/copy_file_list.py --login --dry-run` to cache tokens.
- Per job: async task ids in logs/`status.json`; `scripts/globus_task_status.py <task_id>`.

## Out of scope
- Scratch→Turbo filesystem copy (already in `PostBatchCopyResults.py`).
- Synchronous wait inside Slurm allocations.
- Transferring arbitrary trees beyond this-run tracked files.
