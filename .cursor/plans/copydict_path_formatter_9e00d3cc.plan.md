---
name: Copydict path formatter
overview: Add a shared copy-dict path formatter in pyPhoCoreHelpers, then use it from PostBatchCopyResults so dry-run previews print every mapping as plain paths with compact roots.
todos:
  - id: add-format-helper
    content: Add format_copydict_paths() to pyPhoCoreHelpers path_helpers.py for dict/DataFrame inputs, plain paths, all items, and show_roots_once mode
    status: completed
  - id: wire-postbatch-preview
    content: Use the helper in PostBatchCopyResults dry-run summaries; enable show_roots_once for scratch-to-turbo
    status: completed
isProject: false
---

# Copydict path formatter

## Goal

Add a reusable printer for copy-movedict mappings, then switch `PostBatchCopyResults` dry-run previews to it so a 28- or 399-item plan can be read without `PosixPath(...)` wrappers or a 20-item cutoff.

## Helper in path_helpers

Add `format_copydict_paths(...)` next to [`copy_movedict`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoCoreHelpers\src\pyphocorehelpers\Filesystem\path_helpers.py) in [`pyPhoCoreHelpers/src/pyphocorehelpers/Filesystem/path_helpers.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoCoreHelpers\src\pyphocorehelpers\Filesystem\path_helpers.py). Keep the `def` on one line if it stays within 400 characters.

Accept either:

- a `planned`-style `Dict[Path, Path]`
- a copy-dict DataFrame with flexible columns (`src_file`/`_out_path`, `src`/`dest`, or the first two columns)

Normalize every path with `str(Path(...))` so output never shows `PosixPath('...')`.

Default behavior:

- print every item
- compute the common root of all sources and the common root of all dests separately (`os.path.commonpath`), because scratch and turbo do not share a useful joint root
- print those roots once, then `src_rel -> dest_rel`

`show_roots_once=True` (the scratch-to-turbo / IPython example):

- print `source_root` and `dest_root` once at the top
- print only source-relative paths when dest-relative equals source-relative
- if a dest-relative path differs, print `src_rel -> dest_rel`

Return the formatted string and print it by default so IPython can do:

```python
from pyphocorehelpers.Filesystem.path_helpers import format_copydict_paths
format_copydict_paths(planned, show_roots_once=True)
```

Use `## END for ...` comments on new loops. Nested single-use helpers stay inside the formatter as `_subfn_*`.

## Wire into PostBatchCopyResults

In [`Spike3D/PostBatchCopyResults.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\PostBatchCopyResults.py):

- import `format_copydict_paths`
- replace the 20-item body of `_print_copy_dict_summary` with the helper, still printing the existing `label: N file(s)` line
- add a `show_roots_once` argument to that summary method
- pass `show_roots_once=True` only from `run_copy_scratch_session_results_to_turbo`
- leave the other copy previews on the default `src_rel -> dest_rel` mode, but show all items

This keeps renamed collected_outputs H5 copies readable, while the scratch-to-turbo pickle example collapses to relative session paths under the two roots.

## Out of scope

- writing the dry-run copydict CSV
- adding a CLI skip-collected_outputs flag
- changing copy/filter behavior
