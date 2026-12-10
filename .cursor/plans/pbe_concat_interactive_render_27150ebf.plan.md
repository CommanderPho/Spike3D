---
name: PBE concat interactive render
overview: Add an opt-in interactive mode to `figures_export_pbe_4decoder_pseudo2D_concat_completion_function`. In that mode it skips the headless Agg setup and the PNG render, then returns its nested `_subfn_render_event_chunk_figure` closure as a function that hands back the live figure. The notebook can then call it directly, without the `sys.settrace` capture and the `exec` of the extracted source.
todos:
  - id: sig-flag
    content: Add return_interactive_render_fn kwarg + docstring; gate Agg/offscreen/ioff setup on it
    status: completed
  - id: render-return-fig
    content: Add return_fig param to _subfn_render_event_chunk_figure (return live fig before PNG tail)
    status: completed
  - id: early-return
    content: Add callback_outputs keys and early return with functools.partial(render fn, return_fig=True) after chunk ranges are built
    status: completed
  - id: notebook
    content: Replace the tracer-capture + exec cells in ReviewOfWork_2026-04-01.ipynb with the direct call
    status: cancelled
isProject: false
---

# Interactive render mode for the PBE 4-decoder concat figure

## Why this approach
`_subfn_render_event_chunk_figure` (`pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py:6623-7007`) uses about 40 closure variables that are computed later in the `try` block (lines 7009-7640). These include `display_x0s`, `per_event_*`, the colormaps, `decoder_xbins`, `t_delta` and the lookup tables. Making it a standalone function would mean passing all of them in by hand. Instead, the parent function will optionally return the closure once all the data is ready. That is the same point where the notebook's tracer captures it today.

```mermaid
flowchart LR
    callFn["completion fn (return_interactive_render_fn=True)"] --> prep["decode + per-event prep (unchanged)"]
    prep --> chunks["chunk_event_ranges built"]
    chunks -->|interactive| ret["callback_outputs: render_event_chunk_figure_fn, chunk_event_ranges, n_pbes; early return"]
    chunks -->|batch default| png["render chunks to PNG + spatial figure exports (unchanged)"]
```

## Changes in `batch_user_completion_helpers.py`
1. **Signature**: add `return_interactive_render_fn: bool = False` to the existing `export_spatial_subsequences, export_decoded_posteriors_h5` continuation line. Add one docstring paragraph describing it.
2. **Headless setup**: put the `os.environ.setdefault('MPLBACKEND'/'QT_QPA_PLATFORM', ...)`, `matplotlib.use('Agg', force=False)` and `plt.ioff()` lines (5938-5939, 5945, 5953) behind `if not return_interactive_render_fn:`. Otherwise these lines switch the notebook's `%matplotlib qt` backend to Agg, and the offscreen platform setting can make Qt windows invisible.
3. **Nested render fn** (line 6623): change the signature to `def _subfn_render_event_chunk_figure(chunk_idx: int, total_chunks: int, event_i0: int, event_i1: int, return_fig: bool = False):`. Before the `buf = io.BytesIO()` tail, add `if return_fig: return fig`. The default PNG path stays the same.
4. **callback_outputs init** (~line 6061): add the keys `'render_event_chunk_figure_fn': None, 'chunk_event_ranges': None`.
5. **Early return** right after `n_chunks` and `combined_image_basename` are computed (~line 7649, before the `output_dir` mkdir and the chunk loop):
```python
if return_interactive_render_fn:
    callback_outputs.update(dict(render_event_chunk_figure_fn=functools.partial(_subfn_render_event_chunk_figure, return_fig=True), chunk_event_ranges=list(chunk_event_ranges), n_chunks=int(n_chunks), n_pbes=int(n_total_pbes), n_significant_pbes=int(n_significant_pbes), pbe_source=str(resolved_pbe_source), used_heldout_train_decoders=bool(used_heldout_train_decoders), shuffle_significance_available=bool(shuffle_significance_available)))
    across_session_results_extended_dict['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'] = callback_outputs
    return across_session_results_extended_dict
```
   Also add `import functools` to the local imports. The combined PNG and the post-render spatial and flow PNG exports are skipped in this mode. The CSV and H5 exports that run before the render are still controlled by their own flags. Batch behavior is unchanged because the flag defaults to `False`, so no function object ever ends up in the batch outputs.

## Notebook update ([ReviewOfWork_2026-04-01.ipynb](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\ReviewOfWork_2026-04-01.ipynb))
Replace the tracer-capture cell (selection 1-51) and the exec/plot cell (selection 1-9) with a single direct call:
```python
%matplotlib qt
import matplotlib.pyplot as plt
plt.ion()
from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import figures_export_pbe_4decoder_pseudo2D_concat_completion_function, SimpleBatchComputationDummy

a_dummy = SimpleBatchComputationDummy(BATCH_DATE_TO_USE, collected_outputs_path, False)
_pbe_out = figures_export_pbe_4decoder_pseudo2D_concat_completion_function(a_dummy, None, curr_session_context=curr_active_pipeline.get_session_context(), curr_session_basedir=curr_active_pipeline.sess.basepath.resolve(), curr_active_pipeline=curr_active_pipeline,
                                            across_session_results_extended_dict={}, split_PBEs_on_heuristic_subsequences=True, use_PBE_epochs_from_subsequences=True, subseq_heuristic_enable_debug_labels=True,
                                            export_spatial_subsequences=False, export_decoded_posteriors_h5=False, return_interactive_render_fn=True, fail_on_exception_for_debugging=True, debug_print=False,
                                            )['figures_export_pbe_4decoder_pseudo2D_concat_completion_function']
render_chunk = _pbe_out['render_event_chunk_figure_fn']
print(f"n_pbes={_pbe_out['n_pbes']}, chunk_event_ranges={_pbe_out['chunk_event_ranges']}")

fig = render_chunk(chunk_idx=0, total_chunks=1, event_i0=0, event_i1=min(20, int(_pbe_out['n_pbes']))) # small event window -> fast redraws
fig.show()
```
Re-running only the last two lines redraws the figure without redoing the decode.