---
name: Pipeline function profiling
overview: Add always-on, concurrency-safe wall-clock profiling at pipeline function grain (computation functions, post-run user functions, and similar registered pipeline functions). Each batch job writes its own profile files tagged with run parameters, and profiling I/O never fails the pipeline.
todos:
  - id: profiler-class
    content: Add process-local PipelineFunctionProfiler with fail-safe record/flush, run-param capture, and per-session JSON/CSV writes
    status: completed
  - id: hook-dispatch
    content: Time computation, completion, load/post-load, and filter functions at existing dispatch sites; start/flush from run_specific_batch
    status: completed
  - id: batch-params-outputs
    content: Attach batch run parameters and write profile files to both gen_scripts run folders and collected_outputs
    status: completed
  - id: concat-helper
    content: Add a concat helper that loads per-session profile CSVs and ranks functions by elapsed_s
    status: completed
isProject: false
---

# Pipeline function-level profiling

## Scope

Time **pipeline functions only**: registered computation functions, post-run user completion functions, plus the same grain for load/post-load and filter functions. Do **not** instrument inner loops, decoder bins, shuffle iterations, or VizTracer-style call trees.

Existing pieces this builds on:
- Computation dispatch: [`Computation.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Pipeline\Stages\Computation.py) `_execute_computation_functions` currently stores only completion timestamps in `computation_times`.
- Post-run user functions: [`BatchCompletionHandler.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\BatchCompletionHandler.py) loop over `self.completion_functions`.
- Batch entry: [`runBatch.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\runBatch.py) `run_specific_batch` already has coarse `[TIMING START/END] batch_load_session` prints.
- Generated jobs: [`python_template.py.j2`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Resources\Templates\python_template.py.j2) already carries `BATCH_DATE_TO_USE`, `job_suffix`, pickle suffixes, and decoding time-bin suffixes. Optional VizTracer stays as-is and remains off in current batch notebooks.

## Design

```mermaid
flowchart TD
  runStart[run_specific_batch start] --> profilerCtx[Start process-local profiler with run params]
  profilerCtx --> loadFns[Time load and post-load functions]
  loadFns --> filterFns[Time filter functions]
  filterFns --> compFns[Time each computation function]
  compFns --> completeFns[Time each post-run completion function]
  completeFns --> flush[Atomic write per-session JSON and CSV]
  flush --> genScripts[gen_scripts session run folder]
  flush --> collected[collected_outputs dated folder]
```

Add a small profiler class in [`pyphoplacecellanalysis/General/Batch/`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch) (new module, classmethods only; no new top-level helpers). Use `contextvars` so each process/worker has its own profiler. If no profiler is active, hooks are no-ops, so interactive pipeline use is unchanged.

Each record is one function invocation:
- `kind`: `load` / `post_load` / `filter` / `computation_local` / `computation_global` / `completion` / `stage`
- `function_name`, `filter_name` when relevant
- `elapsed_s`, `start_datetime`, `end_datetime`, `status` (`ok` / `error`)
- denormalized run params on every row

Run params to attach:
- `run_start_datetime`, `day_date` / `BATCH_DATE_TO_USE`
- session context, `job_suffix`, `curr_session_complete_identifier`, `script_type`
- `time_bin_size` plus laps/ripple decoding time-bin sizes when present
- pickle suffixes, `decoding_time_bin_filename_suffix`
- `num_shuffles`, qclu/frate thresholds when present in batch kwargs

## Concurrency and failure safety

Great Lakes jobs are one process per session; local `BatchRun.execute_all` can use `multiprocessing.Pool`. Each job writes **its own** files; no shared append CSV.

Filenames include session, job suffix, script type, and `run_start_datetime` so concurrent or rerun jobs do not collide.

Write JSON + CSV with temp-file then replace. After each function, flush incrementally so a later crash still leaves partial timings.

All profiler start/record/write paths catch exceptions, print a `WARN`, and continue. Computation/completion exceptions still propagate as they do today.

Write to **both**:
- the session `gen_scripts` run folder (same place as logs / `status.json`)
- `collected_outputs/<BATCH_DATE_TO_USE>/` so post-batch ranking can glob one folder

Also register the files on the pipeline / `session_run_output_paths` so they appear in the existing run-outputs manifest.

## Hook points

Minimal edits at dispatch sites only:
- Start profiler in `run_specific_batch`; flush in `finally` so failed loads still emit what was timed.
- Pass batch params from the generated script / `BatchSessionCompletionHandler` (`BATCH_DATE_TO_USE`, `collected_outputs_path`, override kwargs).
- Time each call in `_execute_computation_functions` (local and global). Keep existing `computation_times` timestamps; also store elapsed seconds there if it stays picklable.
- Time each `completion_functions` call in `on_complete_success_execution_session`.
- Time each filter in `select_filters`, the session load function, and each `post_load_functions` entry.
- Coarse stage rows for `batch_load_session`, pipeline save, global save, and figure generation, so the per-function rows can be compared against total run time.

Add a small concat helper that reads the per-session CSVs from `collected_outputs/<BATCH_DATE_TO_USE>/` and returns a dataframe sorted by `elapsed_s`.

Do not edit Jupyter notebooks. Existing generated `run_*.py` scripts will pick this up on the next script generation / code deploy.

## Out of scope

- Line/function tracing inside computation bodies
- Changing VizTracer defaults
- Tests unless you ask for them later
