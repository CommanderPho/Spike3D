---
name: Fig4 layout config switch
overview: Pass the same `_figures_config_dict` into LinkedFigures `build_from_notebook`, and switch Artboard 4 between the split 2-bar layout and a widened 4-bar layout from `separate_laps_pbes_figures`.
todos:
  - id: pass-config-build
    content: Add figures_config_dict to build_from_notebook and the archive notebook compose call
    status: completed
  - id: fig4-layout-switch
    content: "Switch fig4 slots/artboard from separate_laps_pbes_figures: split 2-bar vs widened right-side 4-bar"
    status: completed
  - id: manifest-verify-docs
    content: Update figure_manifest.toml, verify rules, and LinkedFigures README for the two Figure 4 layouts
    status: completed
isProject: false
---

# Switch Artboard 4 from the same Figure 4 config

## What went wrong

`main_all_figs` already honored `'separate_laps_pbes_figures': False` and wrote the 4-bar panel as `Figure 4_SummaryStats_all_perTimeBin.svg`. LinkedFigures still slots the split stems:

- `Figure 4_SummaryStats_Laps_perTimeBin`
- `Figure 4_SummaryStats_PBEs_perTimeBin`

Those files are leftovers from the earlier `True` run, so Artboard 4 kept showing two 2-bar panels. The 4-bar file was listed as unslotted.

## Config contract

Use the same Figure 4 key that `FigureS8.main_all_figs` already reads:

- `'separate_laps_pbes_figures': True` → split Laps/PBEs 2-bar summaries
- `'separate_laps_pbes_figures': False` → one combined 4-bar summary

`main_all_figs` default remains `False` when the key is omitted.

## Notebook

In [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb), pass the same dict into the compose call:

```python
linked_figures_build = build_from_notebook(
    enabled_figure_names,
    date=active_figure_export_folder_date,
    figures_config_dict=_figures_config_dict,
)
```

Leave the current Figure 4 setting at `False` so the next compose uses the 4-bar layout.

## LinkedFigures API

Update [`build_from_notebook`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\linked_figures.py) to accept `figures_config_dict` the same way `main_all_figs` does.

- Read `figures_config_dict['Figure 4']['separate_laps_pbes_figures']`
- If the dict or key is missing, use `False` to match `main_all_figs`
- Thread that flag through `build()` / `update()` / `verify_figure()` for `fig4` only
- Other figures keep their current fixed slots

CLI `build` / `update` can take the same switch, e.g. `--separate-laps-pbes-figures` / `--no-separate-laps-pbes-figures`, defaulting to `False`.

## Artboard 4 layouts

Current master slots, from [`figure_manifest.toml`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\figure_manifest.toml):

- scatters: `F4_laps_scatter`, `F4_pbes_scatter`
- split summaries: `F4_laps_summary`, `F4_pbes_summary` (~97×157 pt on the right)

Add a 4-bar slot `F4_all_summary` linked to `Figure 4_SummaryStats_all_perTimeBin`.

When `True` (current published layout):
- Keep the two scatters and the two 2-bar summary slots
- Hide `F4_all_summary`
- Keep the current artboard size

When `False` (user choice: keep scatters, put 4-bar to the right, widen the artboard):
- Keep the two scatters
- Hide `F4_laps_summary` and `F4_pbes_summary`
- Place `F4_all_summary` to the right of the scatters at 100% of the 3.5×3.55 in panel (~252×256 pt)
- Widen the artboard so that panel stays fully on the board and readable
- Vertically align the 4-bar with the stacked scatter block

`update` currently only relinks existing slots and requires every slot to be visible. Extend it so a layout switch can:
- create `slot:F4_all_summary` if it is missing
- show/hide the active vs inactive summary slots
- move/resize the 4-bar slot and artboard
- verify only the slots that belong to the active layout

Ignore the unused primary stems for the inactive layout, plus the existing secondary/legend files.

## Files

- [`linked_figures.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\linked_figures.py): config plumbing, layout switch, verify
- [`figure_manifest.toml`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\figure_manifest.toml): add `F4_all_summary`; document the two layouts
- [`README.md`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\README.md): notebook call now takes `figures_config_dict`
- Archive notebook compose cell

Do not change `PhoDibaPaper2024.ipynb` unless asked. Do not run tests or rebuild Artboard 4 unless asked; after the code change, re-run the notebook export/compose cells to refresh the final PDF.