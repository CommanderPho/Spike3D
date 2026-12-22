---
name: Override-set CLI overlay
overview: Add a general `--override-set` generate overlay in ProcessBatchOutputs, with named sets defined in one local dict, and ship the Figure 4 slim 0.05 Hz FAT recompute as the first set.
todos:
  - id: add-cli-and-sets
    content: Add --override-set argparse, mutual exclusion with --only, and the localized _OVERRIDE_SETS dict including fig4_fat_minimum_rate_eps
    status: completed
  - id: apply-sparse-overlay
    content: Apply the selected override set sparsely at phases parse, kwargs merge, and phase-generate loop without changing --only behavior
    status: completed
  - id: call-examples
    content: Add GL 25ms/75ms --override-set fig4_fat_minimum_rate_eps call examples
    status: completed
isProject: false
---

# Add `--override-set` generate overlays

## Goal
Add a named overlay mechanism in [Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\ProcessBatchOutputs_qclus1246789_Only.ipy), selected with `--override-set`, so a generate pass can apply a localized bundle of completions / computations / force-recompute kwargs without the `--only` downsides.

`--only` stays unchanged.

## `--only` downsides this avoids
- `--only` always replaces `--phases` with the recipe phases (almost always `final_run`).
- `--only` always applies the 3h SLURM envelope (`_ONLY_MODE_SLURM_DEFAULTS`).
- Many `--only` recipes pin `force_recompute_override_computations_includelist` to `[]`, which skips the default tbin force-recompute and re-exports cached decodes.
- `--only` always replaces the phase completion dict.

`--override-set` is a sparse overlay: omitted keys keep the current generate defaults.

## CLI
In the existing argparse block, add:

```python
_cli_parser.add_argument('--override-set', type=str, default=None, help='Named generate overlay from _OVERRIDE_SETS. Sparse: omitted keys keep defaults. Mutually exclusive with --only.')
```

If both `--only` and `--override-set` are passed, raise `SystemExit`.

`--phases`, `--tbin`, `--date`, `--computer`, `--globus-transfer` remain under user control unless the selected set explicitly overrides that key.

## Localized set dict
Place `_OVERRIDE_SETS` next to `_ONLY_MODE_RECIPES`. Supported optional keys:

- `description`
- `phases` — only if present; otherwise keep `--phases`
- `completion_functions` — only if present; replace completions for each generated phase
- `extended_computations_include_includelist`
- `extra_extended_computations_include_includelist`
- `force_recompute_override_computations_includelist` — only if present; pin the list (may be non-empty)
- `force_recompute_override_computation_kwargs_dict` — shallow-merge onto the shared kwargs dict
- `completion_fn_override_kwargs_dict` — shallow-merge per completion function
- `should_freeze_pipeline_updates`
- `slurm_time` / `slurm_mem` / `should_use_largemem` — only if present; otherwise keep the normal 12h / 82000m template defaults

If `--globus-transfer` is set and completions were replaced, append `globus_transfer_registered_outputs_completion_function` last, same as `--only`.

Apply the selected set in the same three places `--only` currently mutates generate state: after `--phases` parse, after the shared kwargs dicts exist, and inside the phase-generate loop. Keep `--only` branches as they are.

## First set: Figure 4 slim 0.05 Hz FAT recompute
Name: `fig4_fat_minimum_rate_eps`

Figure 4 reads FAT `P_Short` time bins (`decoder_identifier='pseudo2D'`). Those rows come from `merged_directional_placefields`, which constructs a new `BasePositionDecoder` and therefore picks up `minimum_rate_eps=0.05` when force-recomputed. The FAT completion reuses extant `EpochComputations` when the tbin matches, so the phase must also drop/rebuild the generic EpochComputations result.

Set contents:

- completions: only `generalized_decode_epochs_dict_and_export_results_completion_function`
- includelist: `split_to_directional_laps` (prereq only), `merged_directional_placefields`, `non_PBE_epochs_results`, `generalized_specific_epochs_decoding`
- force-recompute: `merged_directional_placefields`, `non_PBE_epochs_results`, `generalized_specific_epochs_decoding`
- do **not** force-recompute `split_to_directional_laps` (Figure 4 is Pseudo2D; 1D DirectionalLaps templates are unused)
- kwargs for `generalized_specific_epochs_decoding`: `drop_previous_result_and_compute_fresh=True`, `compute_2D=False`, and `computation_functions_name_includelist=['merged_directional_placefields', 'non_PBE_epochs_results']` so the inner FAT rebuild does not also run continuous decode, 1D evaluate, or heuristic scoring
- omit `phases` and SLURM keys, so `--phases 2` and the normal 12h envelope stay in effect
- skip sweep/marginals, 1D scores/H5, shuffles, heuristic scoring, spatial subsequences, Fig. 5 occupancy, flickering, and figure_run

Usage after the 0.05 code is on GL:

```bash
ipython ProcessBatchOutputs_qclus1246789_Only.ipy -- --git-pull --date 2026-12-22 --computer GL --tbin 0.025 --phases 2 --override-set fig4_fat_minimum_rate_eps
ipython ProcessBatchOutputs_qclus1246789_Only.ipy -- --date 2026-12-22 --computer GL --tbin 0.075 --phases 2 --override-set fig4_fat_minimum_rate_eps
```

Add those two lines to the CALL EXAMPLES block.

## Out of scope
- Do not migrate existing `--only` recipes onto `--override-set`.
- Do not run tests or generate GL jobs unless asked.
- Do not edit notebooks.