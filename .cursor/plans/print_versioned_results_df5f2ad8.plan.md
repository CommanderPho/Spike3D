---
name: Print versioned results
overview: Add a standalone `--print-all-versioned-results` flag that lists every named pickle snapshot for the included sessions, then exits before scratch staging or script generation.
todos:
  - id: index-helper
    content: Add BatchResultVersionHelpers.saved_version_index using iterdir (not glob) on local and active-tbin global stems
    status: completed
  - id: cli-print-exit
    content: "Add --print-all-versioned-results: print Turbo and scratch versions per included session, then exit before staging"
    status: completed
  - id: docs-print
    content: Add a CALL EXAMPLES line for --print-all-versioned-results
    status: completed
isProject: false
---

# Print all versioned result snapshots

Add `--print-all-versioned-results` (`store_true`) to [ProcessBatchOutputs_qclus1246789_Only.ipy](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy). It does not take a name and does not require `--make-versioned-results` or `--use-versioned-results`. When set, print and exit before scratch staging, snapshot copy, or script generation (so it never copies pickles or submits jobs).

## How a version is recognized

[BatchResultVersionHelpers.pickle_paths](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/pythonScriptTemplating.py) names snapshots as the canonical stem plus `_{version}` before `.pkl`:

- local: `loadedSessPickle{qclu/frate}_{version}.pkl` (not tbin-specific)
- global: `output/global_computation_results{qclu/frate}{tbin}_{version}.pkl` (active `--tbin` only)

Add `saved_version_index(session_basedir, pickle_suffix, tbin_suffix)` on `BatchResultVersionHelpers`. Scan the session directory and `output/` with `iterdir` (the qclu suffix contains `[]`, so `Path.glob` would treat those as character classes). A file is a version when its name starts with `{canonical_stem}_` and ends with `.pkl`. The version name is the text between that prefix and `.pkl`. Return `{version_name: {local: Path|None, global: Path|None}}`. The exact canonical file is not a version.

## What gets printed

For each included session with a discovered basedir, print the context, then one line per version name (`local` / `global` present or missing, plus the path that exists). Also print whether the canonical local and global files for this `--tbin` exist. Sessions with no `_{version}` files print `(none)`.

On Great Lakes, scan both the Turbo discovery basedir and the matching scratch basedir (`scratch_write_root / session_relpath`) without calling `stage_sessions_for_scratch_run`. Label each root so a snapshot that exists only on scratch is visible. Elsewhere, scan the discovered basedir only.

## CLI

- Argument next to the existing versioned-results flags, plus one CALL EXAMPLES line.
- Run the print immediately before the `use_scratch_writes` staging block, then `_print_timing_summary()` and `ipython_friendly_exit(0)`.
