---
name: Pseudo2D raster export
overview: Add an optional (default True) Pseudo2D CoM-sorted spike raster PNG to the per-epoch export path, using the merged all_directional decoder’s neuron set and the same spike pool as decoding.
todos:
  - id: add-helper
    content: Add PosteriorExporting.save_pseudo2D_decoder_raster_as_image (Agg CoM-sorted scatter PNG)
    status: completed
  - id: wire-export
    content: Gate helper in _perform_export_current_epoch_marginal_and_raster_images with include_pseudo2D_raster=True; keep 4-col stack intact
    status: completed
  - id: propagate-api
    content: Pass include_pseudo2D_raster through export_current_epoch_marginal_and_raster_images / kwargs
    status: completed
isProject: false
---

# Pseudo2D per-epoch raster export

## Goal
When exporting a clicked epoch, also write a **Pseudo2D decoder raster** (`pseudo2D_raster.png`) for the spikes that feed `all_directional_pf1D_Decoder`, gated by `include_pseudo2D_raster: bool = True`.

## Spike / sort semantics
- Decoder: `directional_merged_decoders_result.all_directional_pf1D_Decoder`
- Spikes: `_out_ripple_rasters.global_spikes_df` time-sliced to `clicked_epoch` (same widget already used for 1D rasters), restricted to `decoder.neuron_IDs`
- Y-order: CoM sort via `decoder.pf.ratemap.peak_tuning_curve_center_of_masses` (same idea as batch `_subfn_prepare_decoder_sorted_spikes` in [`batch_user_completion_helpers.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py))
- Colors: `build_shared_sorted_neuron_color_maps` so unit colors stay consistent with the 1D panels

## Implementation

### 1. New helper on `PosteriorExporting`
File: [`pyPhoPlaceCellAnalysis/.../Pho2D/data_exporting.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Pho2D/data_exporting.py)

Add `@classmethod save_pseudo2D_decoder_raster_as_image(...)` that:
- Takes `pseudo2D_decoder`, `spikes_df`, `epoch_t_start`/`epoch_t_stop`, `export_path`, optional `desired_width`/`desired_height`
- Renders with Matplotlib Agg (black background, scatter, no axes chrome) so it does not depend on PyQt for this panel
- Saves `{export_path}/pseudo2D_raster.png` and returns that `Path`

### 2. Wire into per-epoch export
In `_perform_export_current_epoch_marginal_and_raster_images` (~1320):
- Add kwarg `include_pseudo2D_raster: bool = True`
- After the existing 4× `RankOrderRastersDebugger.save_figure` call (~1403), if flag is True:
  - call the new helper with `all_directional_pf1D_Decoder` + widget spikes + `clicked_epoch`
  - append the path onto `_out_rasters_save_paths` **after** the four 1D paths
- Keep the 4-column composite zip as-is: build `_raster_imgs` / stack from **only the first 4** raster paths so the existing `all_decoders_posteriors_and_rasters_stack_image.png` layout does not break
- Return signature stays `(folder, (out_image_save_tuple_dict, _out_rasters_save_paths, merged_img_save_path))` so notebook 3-unpacks keep working; callers that want Pseudo2D can use `_out_rasters_save_paths[4]` when present

### 3. Propagate flag from the window API
File: [`stacked_epoch_slices.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Pho2D/stacked_epoch_slices.py)

Update `export_current_epoch_marginal_and_raster_images` to accept `include_pseudo2D_raster: bool = True` (and pass through `**kwargs` into `_perform_export_...`). `perform_export_all_epochs_to_images` already forwards `**kwargs`, so batch epoch sweeps inherit the flag automatically.

## Out of scope
- No changes to the batch PBE concat figure (`figures_export_pbe_4decoder_pseudo2D_concat_completion_function`)
- No notebook edits
- No 5th column in `all_decoders_posteriors_and_rasters_stack_image.png` (standalone `pseudo2D_raster.png` only)
