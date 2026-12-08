---
name: PF label style kwargs
overview: Tighten left-axis aclu label spacing and expose font color/size on the reload-safe PF SVG export style path.
todos:
  - id: style-label-kwargs
    content: Add label_color/label_font_size/label_nudge to apply_pf_subplot_export_style; tighten axis width + label pos
    status: completed
  - id: wire-export-api
    content: Forward new kwargs from export_directional_merged_pfs_placefield_svgs; pop in _display_directional_merged_pfs
    status: completed
isProject: false
---

# Left aclu label: tighter padding + font kwargs

## Cause of padding
pyqtgraph `AxisItem.resizeEvent` hardcodes `nudge = 5` and places the left label at `x = -nudge` ([`AxisItem.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/External/pyqtgraph/graphicsItems/AxisItem.py) ~258–281). Axis width also grows from the label’s bounding rect. Font color/size already go through `AxisItem.setLabel(..., **css)` (`color`, `font-size`).

## Changes (reload-safe only)
All edits in [`BinnedImageRenderingExport.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/GUI/PyQtPlot/BinnedImageRenderingExport.py).

### 1. Extend `apply_pf_subplot_export_style`
Add kwargs (with defaults):
- `label_color: str = '#FFFFFF'`
- `label_font_size: str = '9pt'`
- `label_nudge: int = 2`  (px; was effectively 5)

When applying the left label:
```python
left_axis.setLabel(aclu_label, **{'color': label_color, 'font-size': label_font_size})
# after setLabel / showLabel / width update:
br = left_axis.label.boundingRect()
left_axis.label.setPos(QtCore.QPointF(-int(label_nudge), int(left_axis.size().height()/2 + br.width()/2)))
left_axis.setWidth(int(br.height() * 0.85) + int(label_nudge))  # shrink reserved axis gutter
```
Keep existing spine-hiding (`setPen(None)`, `tickLength=0`, `showValues=False`).

### 2. Wire through public export API
On `export_directional_merged_pfs_placefield_svgs(...)`, add the same three kwargs and pass them into `apply_pf_subplot_export_style(...)`.

Also add them to the list of export-only keys popped in [`_display_directional_merged_pfs`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py) (alongside `background_color`) so they never land in `figure_format_config`.

## Notebook usage
```python
export_directional_merged_pfs_placefield_svgs(
    ...,
    background_color='#333333',
    title_position='left',
    label_color='#FFFFFF',
    label_font_size='8pt',
    label_nudge=1,
)
```
