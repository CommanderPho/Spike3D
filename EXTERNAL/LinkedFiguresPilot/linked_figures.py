"""Linked-panel figure pipeline: every generated panel lives in its master figure as a *linked PDF*.

A master is a VectorCraft-saved PDF (it carries its editing document). Each panel in it is one Placed Document
named ``slot:<name>``, linked to ``<inputs>/<YYYY-MM-DD>/<file>.pdf``. Updating a figure is a headless
``links.relink`` to a newer dated folder: no hardcoded geometry, no live GUI, the layout stays in the master.

Which files go into which master is listed once, in ``figure_manifest.toml`` (see :func:`load_manifest`). Its paths are
relative to a *tree*: ``testing`` (the Dropbox working-master folder ``Figures/LinkedFiguresPilot``; the default) or ``deploy``
(the paper's ``Figures`` folder; only with ``--tree deploy``). Masters and finals must resolve inside the chosen tree.
Panel Inputs resolve against the paper ``Figures`` folder. Overlay SVGs resolve against the working-master folder.
Embedded finals default to ``<tree>/_final/`` and may be written elsewhere with ``out_dir``.

The notebook writes the panel SVGs, then can call :func:`build_from_notebook`. A dated inputs folder is used only once it is *complete* (every
slot file present and readable). Optionally ``--settle-minutes`` also skips folders that changed too recently.

Subcommands (``python linked_figures.py <cmd> [--tree testing|deploy] [--figures figS8 ...]``):
    status    read-only: per figure, the dated inputs folder an update would use, and why newer ones are skipped
    layers    read-only: the panel-like objects in each master (names, visibility, links), to write manifest slots
    migrate   one-time: replace each embedded panel with a linked PDF placed where the visible panel is,
              delete hidden leftover copies; writes ``<master>__LINKED_REVIEW.pdf`` unless ``--apply``
    update    relink every slot to the chosen inputs folder, verify, back up and swap the master, write a report
              (a figure already linked to those very files is left alone); on the testing tree, runs
              ``copy_dropbox_figures`` first (``--no-sync`` to skip)
    verify    read-only: every slot linked, visible and current; static figures' links present; published links intact
    build     update every figure, verify all, write the finished PDFs to ``<tree>/_final/<YYYY-MM-DD>/``
              (or ``--out-dir``) with linked panels embedded (build.json, index.html); PNG previews only
              with ``--previews``; the master stays linked;
              exits non-zero if any figure failed (a failed figure is never swapped);
              on the testing tree, runs ``copy_dropbox_figures`` first (``--no-sync`` to skip)
    Notebooks call :func:`build_from_notebook` with the figure names just exported instead of this CLI.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field, replace
from datetime import date as _date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

if sys.version_info >= (3, 11):
    import tomllib
else:  ## the `tomli` backport (same API) on older interpreters such as the spike3d venv (3.9)
    import tomli as tomllib

HERE: Path = Path(__file__).resolve().parent
_VC_SRC: Path = HERE.parent.joinpath('VectorCraft_Scripting', 'src')  ## reuse the bridge package as is
if str(_VC_SRC) not in sys.path:
    sys.path.insert(0, str(_VC_SRC))

from vectorcraft_scripting.cli import run_cli, abs_path, dumps_params, parse_json_lines  # noqa: E402
from vectorcraft_scripting.client import VectorCraftClient as _BaseClient  # noqa: E402
from vectorcraft_scripting.find import bounds_xywh  # noqa: E402

from copy_dropbox_figures import DEFAULT_SOURCE as DROPBOX_FIGURES_SOURCE, sync as sync_dropbox_figures  # noqa: E402


class VectorCraftClient(_BaseClient):
    """The bridge's headless client, plus ``ppi`` for raster exports (report previews)."""

    def run(self, *, input: Any = None, commands: Sequence[Any] = (), exports: Sequence[Any] = (), scale: float = 1.0, ppi: Optional[int] = None) -> List[Any]:
        if ppi is None:
            return super().run(input=input, commands=commands, exports=exports, scale=scale)
        args: List[str] = ['run'] + (['--in', abs_path(input)] if input is not None else [])
        for command in commands:
            cmd_id, params = (command, None) if isinstance(command, str) else (command[0], command[1])
            args.extend(['--cmd', cmd_id])
            params_json = dumps_params(params)
            if params_json is not None:
                args.extend(['--params', params_json])
        ## END for command in commands...
        for export_path in exports:
            args.extend(['--export', abs_path(export_path)])
        if scale != 1.0:
            args.extend(['--scale', str(scale)])
        args.extend(['--ppi', str(int(ppi))])
        return parse_json_lines(run_cli(args, cli=self.cli_path, timeout=self.timeout).stdout)


SLOT_PREFIX: str = 'slot:'
DEFAULT_MANIFEST: Path = HERE.joinpath('figure_manifest.toml')
DATE_DIR_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
PANEL_EXTENSIONS: Tuple[str, ...] = ('.pdf', '.svg')
SCALE_TOLERANCE: float = 0.03  ## a legacy panel within 3% of the new art's size is taken as placed at 100%
BOUNDS_TOLERANCE_PT: float = 0.5
DEFAULT_SETTLE_MINUTES: float = 0.0  ## settle wait disabled by default; pass --settle-minutes N to require stillness
DATE_MTIME_SLACK_DAYS: int = 1  ## a dated folder whose files were written more than this far from its name is suspicious
FIG4_KEY: str = 'fig4'
FIG4_SCATTER_SLOTS: Tuple[str, ...] = ('F4_laps_scatter', 'F4_pbes_scatter')
FIG4_SPLIT_SUMMARY_SLOTS: Tuple[str, ...] = ('F4_laps_summary', 'F4_pbes_summary')
FIG4_ALL_SUMMARY_SLOT: str = 'F4_all_summary'
FIG4_LAYOUT_GAP_PT: float = 8.0
FIG4_OVERLAY_LAYER: str = 'Layer 2'
FIG4_OVERLAY_SOURCE_NAME: str = 'ShortLongArrowAxis_y'
FIG4_LETTER_LAYER: str = 'SubfigureLetters'
FIG4_SUMMARY_LETTER_LAYER: str = 'Layer 2'
FIG4_C_SUMMARY_OFFSET_X: float = 17.0652977002716  ## summary.x - c.x on the hand-labeled reference
FIG4_LETTER_SPECS: Dict[str, Dict[str, Any]] = {
    'a': {'layer': FIG4_LETTER_LAYER, 'x': 9.1108, 'y': 4.03201875000002},
    'b': {'layer': FIG4_LETTER_LAYER, 'x': 9.1108, 'y': 148.29601875000003},
    'c': {'layer': FIG4_SUMMARY_LETTER_LAYER, 'x': 379.4725460965418, 'y': 4.03201875000002},
    'd': {'layer': FIG4_LETTER_LAYER, 'x': 9.1108, 'y': 306.24801875},
}
FIG4_SPLIT_PRIMARY_STEMS: Tuple[str, ...] = (
    'Figure 4_SummaryStats_Laps_perTimeBin', 'Figure 4_SummaryStats_PBEs_perTimeBin',
    'Figure 4_SummaryStats_Laps_perTimeBin_animal_legend', 'Figure 4_SummaryStats_PBEs_perTimeBin_animal_legend',
    'Figure 4_SummaryStats_PBEs_perTimeBin_series_legend',
)
FIG4_ALL_PRIMARY_STEMS: Tuple[str, ...] = (
    'Figure 4_SummaryStats_all_perTimeBin', 'Figure 4_SummaryStats_all_perTimeBin_animal_legend',
    'Figure 4_SummaryStats_all_perTimeBin_series_legend', 'Figure 4_SummaryStats_extreme_all_perTimeBin',
    'Figure 4_SummaryStats_mean_P_Short_all_perTimeBin',
)
FIGS8_KEY: str = 'figS8'
FIGS8_SCATTER_SLOT_BY_PANEL: Dict[str, str] = {'S8a': 'a', 'S8b': 'b'}
FIGS8_SUMMARY_SLOT: str = 'c'
FIGS8_KNOWN_SUMMARY_STEMS: Tuple[str, ...] = (
    'Figure S8_SummaryStats_PBEs_perTimeBin-PBEs', 'Figure S8_SummaryStats_PBEs_perTimeBin',
    'Figure S8_SummaryStats_all_perTimeBin', 'Figure S8_SummaryStats_track_identity_all_perTimeBin',
    'Figure S8_SummaryStats_Laps_perTimeBin',
)
FIG2_KEY: str = 'fig2'
FIG2_MAIN_LAYER: str = 'MAIN'
FIG2_NOTEBOOK_PANEL_NAMES: Tuple[str, ...] = ('Fig2a.svg', 'Fig2b.svg')
FIG2_SLOT_NAMES: Tuple[str, ...] = ('F2a', 'F2b')
FIG2_RESTYLED_LAYER_NAMES: Tuple[str, ...] = ('2026-10-14', 'fig2b_xaxis2', 'fig1a_xaxes_2')
FIG2_RESTYLED_TITLE_NAMES: Tuple[str, ...] = ('Lap (θ) Firing Rates', 'PBE Firing Rates', 'for Long / Short dominant Cells')
FIG2_ARTBOARD_WIDTH_PT: float = 468.0  ## 6.5 in publication width
FIG2_LAYOUT_MARGIN_PT: float = 4.0
FIG2_LAYOUT_GAP_PT: float = 6.0
FIG2_TITLE_GAP_PT: float = 4.0  ## space between the panel letter and the panel title/art top
FIG2_SCALE_TOLERANCE: float = 0.03
FIG5_KEY: str = 'fig5'
FIG5_MOSAIC_SLOT: str = 'F5_by_animal'
FIG5_LEGEND_SLOT: str = 'F5_legend'
FIG5_ENDCAP_SLOT: str = 'F5_endcap_legend'
FIG5_ARTBOARD_WIDTH_PT: float = 468.0
FIG5_LAYOUT_MARGIN_PT: float = 4.0
FIG5_LAYOUT_GAP_PT: float = 4.0
FIG5_SCALE_TOLERANCE: float = 0.03
FIG5_DEFAULT_EXPORT_TYPE: str = 'by_animal'
FIG5_EXPORT_TYPE_ALIASES: Dict[str, str] = {
    'by_session': 'by_session',
    'by_animal': 'by_animal',
    'across_all_animals': 'across_all_animals',
    'sum_across_animals': 'across_all_animals',
    'all_animals_separate_series': 'all_animals_separate_series',
}
FIG5_EXPORT_STEMS: Dict[str, str] = {
    'by_session': 'Figure5_by_session_soft_Pr_LongShort',
    'by_animal': 'Figure5_by_animal_soft_Pr_LongShort',
    'across_all_animals': 'Figure5_sum_across_animals_soft_Pr_LongShort',
    'all_animals_separate_series': 'Figure5_all_animals_separate_series_soft_Pr_LongShort',
}
FIG5_KNOWN_MOSAIC_STEMS: Tuple[str, ...] = tuple(FIG5_EXPORT_STEMS.values())


# ==================================================================================================================== #
# Manifest                                                                                                             #
# ==================================================================================================================== #

@dataclass(frozen=True)
class SlotSpec:
    name: str  ## slot id; the master object is named f"slot:{name}"
    file: str  ## file stem inside a dated inputs folder (``.pdf`` preferred, else built from ``.svg``); may hold a subfolder
    legacy_name: Optional[str] = None  ## name of the embedded panel `migrate` replaces
    legacy_kind: Optional[str] = None  ## its Layers-panel kind (e.g. "Group"), when the name alone is shared (e.g. "a")

    @property
    def object_name(self) -> str:
        return f'{SLOT_PREFIX}{self.name}'


@dataclass(frozen=True)
class OverlaySpec:
    name: str  ## master object name, e.g. "Fig4a_ShortLongArrowAxis_y"
    x: float
    y: float
    width: float
    height: float
    layer: str = 'Layer 2'  ## printable layer that holds the placed copy
    source_name: str = 'ShortLongArrowAxis_y'  ## in-master art duplicated when the named overlay is missing
    file: Optional[Path] = None  ## SVG exported from the hand-placed master; preferred source when the named overlay is missing


@dataclass(frozen=True)
class LabelSpec:
    name: str  ## name of the Type object in the master, e.g. "a" or "xlabel_pre"
    text: str
    layer: str  ## printable layer that holds it; every label on one layer shares one text style
    slot: str  ## the slot it is positioned against
    dx: float  ## label left edge minus slot left edge (pt)
    dy: float  ## top of the label's type bounds minus the slot's ``anchor`` edge (pt)
    anchor: str = 'top'  ## slot edge ``dy`` counts from: 'top', or 'bottom' for a label below the panel (it follows a panel that grows)
    when_files: Tuple[str, ...] = ()  ## shown only while the slot links one of these file stems (empty: always)


@dataclass(frozen=True)
class FigureSpec:
    key: str
    master: Path  ## the master file (as listed; may be a symlink, see `master_file`)
    inputs: Optional[Path]  ## folder holding the dated YYYY-MM-DD subfolders (None for a static figure)
    slots: Tuple[SlotSpec, ...]
    ignore_files: Tuple[str, ...] = ()
    purge_hidden_containing: Tuple[str, ...] = ()
    static: bool = False  ## no generated panels: only verified and exported
    published: Optional[Path] = None  ## the name the paper uses, when it is not `master`
    note: str = ''
    hold: str = ''  ## why this figure is not relinked yet (a layout/content decision is pending); `build` exports it as is
    overlays: Tuple[OverlaySpec, ...] = ()  ## named decorations placed at saved bounds
    labels: Tuple[LabelSpec, ...] = ()  ## live text in the master (panel letters, axis labels) kept in place relative to a slot

    @property
    def relinked(self) -> bool:
        """Whether `update` / `build` relink this figure's slots (not static, not on hold)."""
        return (not self.static) and (not self.hold)

    @property
    def master_file(self) -> Path:
        """The real file behind ``master`` (symlinks followed), which is what gets rewritten."""
        return self.master.resolve()

    @property
    def published_name(self) -> str:
        return (self.published or self.master).name


def figure_config(figures_config_dict: Optional[Mapping[str, Any]], figure_name: str) -> Dict[str, Any]:
    if not figures_config_dict:
        return {}
    return dict(figures_config_dict.get(figure_name) or {})


def resolve_separate_laps_pbes_figures(figures_config_dict: Optional[Mapping[str, Any]] = None, *, figure_name: str = 'Figure 4', default: bool = False) -> bool:
    """Read ``separate_laps_pbes_figures`` the same way ``FigureS8.main_all_figs`` does."""
    cfg = figure_config(figures_config_dict, figure_name)
    if 'separate_laps_pbes_figures' not in cfg:
        return bool(default)
    return bool(cfg['separate_laps_pbes_figures'])


def figs8_summary_stem(cfg: Mapping[str, Any]) -> str:
    """Primary Figure S8 summary stem written by ``main_all_figs`` for this config."""
    primary = str(cfg.get('summary_bar_primary') or 'extreme_occupancy').strip() or 'extreme_occupancy'
    separate = bool(cfg['separate_laps_pbes_figures']) if ('separate_laps_pbes_figures' in cfg) else False
    epoch_kinds = tuple(cfg.get('enabled_epoch_kinds') or ('PBEs',))
    pbes_only = ('PBEs' in epoch_kinds) and ('Laps' not in epoch_kinds)
    if primary == 'track_identity':
        return 'Figure S8_SummaryStats_track_identity_PBEs_perTimeBin' if separate else 'Figure S8_SummaryStats_track_identity_all_perTimeBin'
    if primary in ('confident_long_like_share', 'diff_of_diff'):
        return 'Figure S8_SummaryStats_PBEs_perTimeBin' if separate else 'Figure S8_SummaryStats_all_perTimeBin'
    if separate:
        return 'Figure S8_SummaryStats_PBEs_perTimeBin'
    if pbes_only:
        return 'Figure S8_SummaryStats_PBEs_perTimeBin-PBEs'
    return 'Figure S8_SummaryStats_all_perTimeBin'


def figs8_active_scatter_slots(cfg: Mapping[str, Any]) -> Tuple[str, ...]:
    panels = cfg.get('overlay_filter_panels')
    if not panels:
        return ('a', 'b')
    active = []
    for panel_id, _pred in panels:
        slot_name = FIGS8_SCATTER_SLOT_BY_PANEL.get(str(panel_id))
        if slot_name and slot_name not in active:
            active.append(slot_name)
    ## END for panel_id, _pred in panels...
    return tuple(active) if active else ('a', 'b')


def figure_for_fig4_layout(fig: FigureSpec, separate_laps_pbes_figures: bool = False) -> FigureSpec:
    """Return ``fig`` unchanged, or a fig4 copy whose slots/ignore_files match the active summary layout."""
    if fig.key != FIG4_KEY:
        return fig
    active_names = set(FIG4_SCATTER_SLOTS) | (set(FIG4_SPLIT_SUMMARY_SLOTS) if separate_laps_pbes_figures else {FIG4_ALL_SUMMARY_SLOT})
    slots = tuple(s for s in fig.slots if s.name in active_names)
    extra_ignore = FIG4_ALL_PRIMARY_STEMS if separate_laps_pbes_figures else FIG4_SPLIT_PRIMARY_STEMS
    ignore_files = tuple(dict.fromkeys(list(fig.ignore_files) + list(extra_ignore)))
    return replace(fig, slots=slots, ignore_files=ignore_files)


def fig4_inactive_slot_names(separate_laps_pbes_figures: bool = False) -> Tuple[str, ...]:
    return (FIG4_ALL_SUMMARY_SLOT,) if separate_laps_pbes_figures else FIG4_SPLIT_SUMMARY_SLOTS


def fig5_config(figures_config_dict: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Figure 5 linked-figure config from ``{'Figure 5': cfg}`` or a bare ``export_type`` dict."""
    if not figures_config_dict:
        return {}
    if 'Figure 5' in figures_config_dict:
        return dict(figures_config_dict.get('Figure 5') or {})
    if 'export_type' in figures_config_dict:
        return dict(figures_config_dict)
    return {}


def fig5_export_type(cfg: Optional[Mapping[str, Any]] = None, *, default: str = FIG5_DEFAULT_EXPORT_TYPE) -> str:
    """Resolved Figure 5 mosaic export: ``by_session``, ``by_animal``, ``across_all_animals``, or ``all_animals_separate_series``."""
    raw = str((cfg or {}).get('export_type') or default).strip() or default
    export_type = FIG5_EXPORT_TYPE_ALIASES.get(raw)
    if export_type is None:
        raise ValueError(f"Figure 5 export_type {raw!r} is not one of {sorted(set(FIG5_EXPORT_TYPE_ALIASES))}")
    if (export_type == 'across_all_animals') and bool((cfg or {}).get('all_animals_separate_series')):
        return 'all_animals_separate_series'
    return export_type


def fig5_mosaic_stem(cfg: Optional[Mapping[str, Any]] = None) -> str:
    """LongShort mosaic stem written by ``Figure5.export_decoded_occupancy_mosaics`` for this config."""
    return FIG5_EXPORT_STEMS[fig5_export_type(cfg)]


def figure_for_fig5_layout(fig: FigureSpec, figures_config_dict: Optional[Mapping[str, Any]] = None) -> FigureSpec:
    """Return ``fig`` unchanged, or a fig5 copy whose mosaic/legend stems match ``export_type``."""
    if fig.key != FIG5_KEY:
        return fig
    cfg = fig5_config(figures_config_dict)
    if not cfg:
        return fig
    stem = fig5_mosaic_stem(cfg)
    slots = []
    for slot in fig.slots:
        if slot.name == FIG5_MOSAIC_SLOT:
            slots.append(replace(slot, file=stem))
        elif slot.name == FIG5_LEGEND_SLOT:
            slots.append(replace(slot, file=f'{stem}_legend'))
        elif slot.name == FIG5_ENDCAP_SLOT:
            slots.append(replace(slot, file=f'{stem}_endcap_legend'))
        else:
            slots.append(slot)
    ## END for slot in fig.slots...

    extra_ignore: List[str] = []
    for other in FIG5_KNOWN_MOSAIC_STEMS:
        if other != stem:
            extra_ignore.extend([other, f'{other}_legend', f'{other}_endcap_legend'])
    ## END for other in FIG5_KNOWN_MOSAIC_STEMS...
    used = {stem, f'{stem}_legend', f'{stem}_endcap_legend'}
    ignore_files = tuple(s for s in dict.fromkeys(list(fig.ignore_files) + extra_ignore) if s not in used)
    return replace(fig, slots=tuple(slots), ignore_files=ignore_files)


def figure_for_figs8_layout(fig: FigureSpec, figures_config_dict: Optional[Mapping[str, Any]] = None) -> FigureSpec:
    """Return ``fig`` unchanged, or a figS8 copy whose scatter slots and summary stem match the notebook config."""
    if (fig.key != FIGS8_KEY) or (not figures_config_dict) or ('Figure S8' not in figures_config_dict):
        return fig
    cfg = figure_config(figures_config_dict, 'Figure S8')
    active_scatter = set(figs8_active_scatter_slots(cfg))
    summary_stem = figs8_summary_stem(cfg)
    slots = []
    for slot in fig.slots:
        if slot.name in FIGS8_SCATTER_SLOT_BY_PANEL.values() and slot.name not in active_scatter:
            continue
        if slot.name == FIGS8_SUMMARY_SLOT:
            slots.append(replace(slot, file=summary_stem))
        else:
            slots.append(slot)
    ## END for slot in fig.slots...
    extra_ignore = [stem for stem in FIGS8_KNOWN_SUMMARY_STEMS if stem != summary_stem]
    extra_ignore.extend([f'{stem}_animal_legend' for stem in FIGS8_KNOWN_SUMMARY_STEMS] + [f'{stem}_series_legend' for stem in FIGS8_KNOWN_SUMMARY_STEMS])
    ignore_files = tuple(dict.fromkeys(list(fig.ignore_files) + extra_ignore))
    return replace(fig, slots=tuple(slots), ignore_files=ignore_files)


def figs8_inactive_slot_names(figures_config_dict: Optional[Mapping[str, Any]] = None, layout_fig: Optional[FigureSpec] = None) -> Tuple[str, ...]:
    if layout_fig is not None:
        active = {s.name for s in layout_fig.slots}
        return tuple(slot_name for slot_name in FIGS8_SCATTER_SLOT_BY_PANEL.values() if slot_name not in active)
    if (not figures_config_dict) or ('Figure S8' not in figures_config_dict):
        return ()
    active = set(figs8_active_scatter_slots(figure_config(figures_config_dict, 'Figure S8')))
    return tuple(slot_name for slot_name in FIGS8_SCATTER_SLOT_BY_PANEL.values() if slot_name not in active)


def drop_missing_figs8_scatter_slots(fig: FigureSpec, folder: Path) -> Tuple[FigureSpec, List[str]]:
    """Drop S8 scatter slots whose exported panel file is absent, matching main_all_figs optional-overlay skips."""
    if fig.key != FIGS8_KEY:
        return fig, []
    kept = []
    missing = []
    for slot in fig.slots:
        if (slot.name in FIGS8_SCATTER_SLOT_BY_PANEL.values()) and (panel_source(folder, slot.file) is None):
            missing.append(slot.file)
            continue
        kept.append(slot)
    ## END for slot in fig.slots...
    if not missing:
        return fig, []
    return replace(fig, slots=tuple(kept)), missing


def layout_figure(fig: FigureSpec, *, figures_config_dict: Optional[Mapping[str, Any]] = None, separate_laps_pbes_figures: bool = False) -> FigureSpec:
    if fig.key == FIG4_KEY:
        separate = resolve_separate_laps_pbes_figures(figures_config_dict, figure_name='Figure 4', default=separate_laps_pbes_figures) if figures_config_dict else separate_laps_pbes_figures
        return figure_for_fig4_layout(fig, separate)
    if fig.key == FIG5_KEY:
        return figure_for_fig5_layout(fig, figures_config_dict)
    if fig.key == FIGS8_KEY:
        return figure_for_figs8_layout(fig, figures_config_dict)
    return fig


def layout_separate_laps_pbes_figures(fig: FigureSpec, *, figures_config_dict: Optional[Mapping[str, Any]] = None, separate_laps_pbes_figures: bool = False) -> bool:
    figure_name = 'Figure 4' if fig.key == FIG4_KEY else ('Figure S8' if fig.key == FIGS8_KEY else '')
    if figures_config_dict and figure_name:
        return resolve_separate_laps_pbes_figures(figures_config_dict, figure_name=figure_name, default=separate_laps_pbes_figures)
    return bool(separate_laps_pbes_figures)


@dataclass(frozen=True)
class Manifest:
    path: Path
    root: Path  ## the manifest's folder
    tree: str  ## which tree the figure paths resolve in ('testing' or 'deploy')
    sandbox: Path  ## the tree's root: every master / output path must resolve inside it
    inputs_root: Path  ## paper Figures folder: every inputs folder and slot link must resolve inside it
    reports_dir: Path
    final_dir: Path
    figures: Tuple[FigureSpec, ...]

    def select(self, keys: Optional[Sequence[str]] = None) -> List[FigureSpec]:
        if not keys:
            return list(self.figures)
        by_key = {f.key: f for f in self.figures}
        unknown = [k for k in keys if k not in by_key]
        if unknown:
            raise KeyError(f"unknown figure key(s) {unknown}; manifest has {sorted(by_key)}")
        return [by_key[k] for k in keys]


def _resolve_rel(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root.joinpath(p)


class SandboxError(PermissionError):
    """A path the pipeline would read or write resolves outside the manifest's tree."""


def assert_inside(path: Path, sandbox: Path, what: str) -> None:
    """Raise :class:`SandboxError` unless ``path`` (symlinks followed) is ``sandbox`` or inside it."""
    real, box = Path(path).resolve(), Path(sandbox).resolve()
    if real != box and box not in real.parents:
        raise SandboxError(f"{what} '{real.as_posix()}' is outside the sandbox '{box.as_posix()}'")


def parse_manifest(data: Mapping[str, Any], *, path: Path, tree: Optional[str] = None) -> Manifest:
    """Build a :class:`Manifest` from parsed TOML ``data``.

    ``[trees]`` maps tree names to root folders (relative to ``path``'s folder or absolute); figure paths are relative
    to the chosen tree's root. ``tree`` defaults to ``default_tree``, else the first tree. Without ``[trees]`` the one
    tree is ``sandbox`` (default ``figures``), named ``testing``.
    """
    root: Path = Path(path).parent
    trees: Dict[str, str] = {str(k): str(v) for k, v in (data.get('trees') or {}).items()} or {'testing': str(data.get('sandbox') or 'figures')}
    tree = tree or str(data.get('default_tree') or next(iter(trees)))
    if tree not in trees:
        raise KeyError(f"unknown tree {tree!r}; manifest has {sorted(trees)}")
    tree_root = _resolve_rel(root, trees[tree])
    inputs_root = _resolve_rel(root, str(data['inputs_root'])) if data.get('inputs_root') else tree_root
    overlays_root = _resolve_rel(root, str(data['overlays_root'])) if data.get('overlays_root') else root
    figures: List[FigureSpec] = []
    seen_keys = set()
    for fig in data.get('figure') or []:
        key = str(fig['key'])
        assert key not in seen_keys, f"duplicate figure key {key!r} in {path}"
        seen_keys.add(key)
        static = bool(fig.get('static', False))
        slots = tuple(SlotSpec(name=str(s['name']), file=str(s['file']), legacy_name=s.get('legacy_name'), legacy_kind=s.get('legacy_kind')) for s in (fig.get('slot') or []))
        overlays = tuple(OverlaySpec(name=str(o['name']), x=float(o['x']), y=float(o['y']), width=float(o['width']), height=float(o['height']),
                                     layer=str(o.get('layer') or FIG4_OVERLAY_LAYER), source_name=str(o.get('source_name') or FIG4_OVERLAY_SOURCE_NAME),
                                     file=_resolve_rel(overlays_root, str(o['file'])) if o.get('file') else None)
                         for o in (fig.get('overlay') or []))
        labels = tuple(LabelSpec(name=str(l['name']), text=str(l['text']), layer=str(l['layer']), slot=str(l['slot']), dx=float(l['dx']), dy=float(l['dy']), anchor=str(l.get('anchor') or 'top'),
                                 when_files=tuple(str(f) for f in (l.get('when_files') or ()))) for l in (fig.get('label') or []))
        assert slots or static, f"figure {key!r} has no [[figure.slot]] entries (mark it `static = true` if it has no generated panels)"
        assert not (static and slots), f"figure {key!r} is static but lists slots"
        slot_names = [s.name for s in slots]
        assert len(set(slot_names)) == len(slot_names), f"figure {key!r} has duplicate slot names {slot_names}"
        overlay_names = [o.name for o in overlays]
        assert len(set(overlay_names)) == len(overlay_names), f"figure {key!r} has duplicate overlay names {overlay_names}"
        label_names = [l.name for l in labels]
        assert len(set(label_names)) == len(label_names), f"figure {key!r} has duplicate label names {label_names}"
        unknown_slots = sorted({l.slot for l in labels} - set(slot_names))
        assert not unknown_slots, f"figure {key!r} has labels on unknown slots {unknown_slots}"
        assert all(l.anchor in ('top', 'bottom') for l in labels), f"figure {key!r} has a label whose anchor is not 'top' or 'bottom'"
        inputs = fig.get('inputs')
        assert static or inputs, f"figure {key!r} has slots but no `inputs` folder"
        published = fig.get('published')
        figures.append(FigureSpec(key=key, master=_resolve_rel(tree_root, str(fig['master'])), inputs=_resolve_rel(inputs_root, str(inputs)) if inputs else None, slots=slots,
                                  ignore_files=tuple(fig.get('ignore_files') or ()), purge_hidden_containing=tuple(fig.get('purge_hidden_containing') or ()),
                                  static=static, published=_resolve_rel(tree_root, str(published)) if published else None, note=str(fig.get('note') or ''),
                                  hold=str(fig.get('hold') or ''), overlays=overlays, labels=labels))
    ## END for fig in data.get('figure')...
    reports_dir = _resolve_rel(root, str(data.get('reports_dir') or 'reports'))
    final_dir = _resolve_rel(tree_root, str(data.get('final_dir') or '_final'))
    for fig in figures:
        assert_inside(fig.master, tree_root, f'[{fig.key}] master')
        if fig.inputs is not None:
            assert_inside(fig.inputs, inputs_root, f'[{fig.key}] inputs')
        if fig.published is not None:
            assert_inside(fig.published.parent, tree_root, f'[{fig.key}] published')
    ## END for fig in figures...
    assert_inside(reports_dir, root, 'reports_dir')
    assert_inside(final_dir, tree_root, 'final_dir')
    return Manifest(path=Path(path), root=root, tree=tree, sandbox=tree_root, inputs_root=inputs_root, reports_dir=reports_dir, final_dir=final_dir, figures=tuple(figures))


def load_manifest(path: Optional[Path] = None, *, tree: Optional[str] = None) -> Manifest:
    """Read the manifest at ``path``, else :data:`DEFAULT_MANIFEST`, resolving figure paths in ``tree``."""
    path = Path(path or DEFAULT_MANIFEST)
    with open(path, 'rb') as f:
        data = tomllib.load(f)
    return parse_manifest(data, path=path, tree=tree)


# ==================================================================================================================== #
# Dated inputs folders                                                                                                 #
# ==================================================================================================================== #

def dated_input_folders(inputs: Optional[Path]) -> List[Path]:
    """``YYYY-MM-DD`` subfolders of ``inputs``, newest first."""
    if inputs is None or not inputs.is_dir():
        return []
    return sorted((p for p in inputs.iterdir() if p.is_dir() and DATE_DIR_RE.match(p.name)), key=lambda p: p.name, reverse=True)


def panel_source(folder: Path, stem: str) -> Optional[Path]:
    """The panel file for ``stem`` in ``folder``: its ``.pdf``, else its ``.svg``, else ``None``."""
    for ext in PANEL_EXTENSIONS:
        candidate = folder.joinpath(f'{stem}{ext}')
        if candidate.is_file():
            return candidate
    return None


def path_inside(path: Any, root: Path) -> bool:
    """Whether ``path`` resolves to ``root`` or a file/folder inside it."""
    try:
        real, box = Path(str(path)).resolve(), Path(root).resolve()
    except OSError:
        return False
    return (real == box) or (box in real.parents)


def newest_folder_with_panel(inputs: Optional[Path], stem: str, *, prefer: Optional[Path] = None) -> Optional[Path]:
    """Newest dated Inputs folder that still has ``stem``, checking ``prefer`` first."""
    folders: List[Path] = []
    if prefer is not None:
        folders.append(prefer)
    folders.extend(dated_input_folders(inputs))
    seen = set()
    for folder in folders:
        key = _norm_path(folder)
        if key in seen:
            continue
        seen.add(key)
        if panel_source(folder, stem) is not None:
            return folder
    ## END for folder in folders...
    return None


def missing_slot_files(folder: Path, fig: FigureSpec) -> List[str]:
    return [s.file for s in fig.slots if panel_source(folder, s.file) is None]


def unslotted_files(folder: Path, fig: FigureSpec) -> List[str]:
    """Panel-like files in ``folder`` that no slot uses and that ``ignore_files`` does not list."""
    used = {s.file for s in fig.slots} | set(fig.ignore_files)
    stems = {p.stem for p in folder.iterdir() if p.is_file() and p.suffix.lower() in PANEL_EXTENSIONS and not p.name.startswith('.')} if folder.is_dir() else set()
    return sorted(stems - used)


def validate_panel(path: Path) -> Optional[str]:
    """Why ``path`` is not a usable panel file (empty, truncated, not an SVG/PDF), or ``None`` when it looks whole."""
    try:
        size = path.stat().st_size
    except OSError as e:
        return f'unreadable ({e})'
    if size == 0:
        return 'empty file'
    suffix = path.suffix.lower()
    if suffix == '.svg':
        try:
            root_tag: Optional[str] = None
            for event, elem in ET.iterparse(path, events=('start',)):
                if root_tag is None:
                    root_tag = elem.tag
            ## END for event, elem in ET.iterparse(...)
        except ET.ParseError as e:
            return f'not well-formed XML (truncated?): {e}'
        if not (root_tag or '').endswith('svg'):
            return f'root element is {root_tag!r}, not <svg>'
        return None
    if suffix == '.pdf':
        with open(path, 'rb') as f:
            head = f.read(5)
            f.seek(max(0, size - 2048))
            tail = f.read()
        if not head.startswith(b'%PDF'):
            return 'no %PDF header'
        if b'%%EOF' not in tail:
            return 'no %%EOF trailer (truncated?)'
        return None
    return None


def _is_pipeline_product(p: Path) -> bool:
    """Files this pipeline writes into an inputs folder itself (they must not make a folder look 'still being written')."""
    return p.name.startswith('.') or (p.suffix.lower() == '.pdf' and p.with_suffix('.svg').is_file())


def newest_input_mtime(folder: Path) -> Optional[float]:
    """Newest modification time of the notebook's files in ``folder`` (recursively), ignoring this pipeline's own products."""
    mtimes = [p.stat().st_mtime for p in folder.rglob('*') if p.is_file() and not _is_pipeline_product(p) and p.name.lower() not in ('desktop.ini', 'thumbs.db')]
    return max(mtimes) if mtimes else None


@dataclass
class FolderCheck:
    folder: Path
    missing: List[str]
    invalid: Dict[str, str]
    newest_mtime: Optional[float]
    settled: bool

    @property
    def empty(self) -> bool:
        return self.newest_mtime is None

    @property
    def usable(self) -> bool:
        return (not self.missing) and (not self.invalid) and self.settled

    def reason(self) -> str:
        if self.empty:
            return 'empty'
        parts = []
        if self.missing:
            parts.append(f'lacks {self.missing}')
        if self.invalid:
            parts.append(f'unreadable {self.invalid}')
        if not self.settled:
            parts.append('still changing (written less than the settle time ago)')
        return '; '.join(parts) or 'ok'


def check_folder(folder: Path, fig: FigureSpec, *, settle_seconds: float = 0.0, now: Optional[float] = None) -> FolderCheck:
    missing = missing_slot_files(folder, fig)
    invalid: Dict[str, str] = {}
    for slot in fig.slots:
        src = panel_source(folder, slot.file)
        if src is None:
            continue
        ## a pipeline-made PDF next to its SVG is rebuilt from the SVG when stale, so the SVG is what must be whole
        svg = folder.joinpath(f'{slot.file}.svg')
        problem = validate_panel(svg if svg.is_file() else src)
        if problem:
            invalid[slot.file] = problem
    ## END for slot in fig.slots...
    newest = newest_input_mtime(folder)
    now = time.time() if now is None else now
    settled = newest is None or settle_seconds <= 0 or (now - newest) >= settle_seconds
    return FolderCheck(folder=folder, missing=missing, invalid=invalid, newest_mtime=newest, settled=settled)


@dataclass
class InputsChoice:
    folder: Path
    skipped: List[Tuple[str, str]] = field(default_factory=list)  ## (newer folder name, why it was not used)
    warnings: List[str] = field(default_factory=list)


def date_warnings(folder: Path, newest_mtime: Optional[float], *, today: Optional[_date] = None) -> List[str]:
    """Signs the dated folder's name is wrong: a date in the future, or files written far from that date."""
    out: List[str] = []
    try:
        named = datetime.strptime(folder.name, '%Y-%m-%d').date()
    except ValueError:
        return out
    today = today or _date.today()
    if named > today:
        out.append(f"inputs folder '{folder.name}' is dated after today ({today.isoformat()})")
    if newest_mtime is not None:
        written = datetime.fromtimestamp(newest_mtime).date()
        if abs((written - named).days) > DATE_MTIME_SLACK_DAYS:
            out.append(f"inputs folder '{folder.name}' holds files last written on {written.isoformat()} (date typed wrong in the notebook?)")
    return out


def select_inputs(fig: FigureSpec, date: Optional[str] = None, *, settle_seconds: float = 0.0, now: Optional[float] = None, today: Optional[_date] = None) -> InputsChoice:
    """The dated inputs folder an update uses: ``date`` if given (it must be usable), else the newest usable one.

    Newer folders that were passed over are listed in ``skipped`` (with why); a non-empty one is also a warning,
    since it usually means the notebook run for that date is unfinished or failed for this figure.
    """
    assert fig.inputs is not None, f'[{fig.key}] is static: it has no inputs'
    if date is not None:
        folder = fig.inputs.joinpath(date)
        if not folder.is_dir():
            raise FileNotFoundError(f"[{fig.key}] inputs folder for {date} does not exist: '{folder.as_posix()}'")
        chk = check_folder(folder, fig, settle_seconds=settle_seconds, now=now)
        if not chk.usable:
            raise FileNotFoundError(f"[{fig.key}] '{folder.as_posix()}' {chk.reason()}")
        return InputsChoice(folder=folder, warnings=date_warnings(folder, chk.newest_mtime, today=today))
    folders = dated_input_folders(fig.inputs)
    skipped: List[Tuple[str, str]] = []
    for folder in folders:
        chk = check_folder(folder, fig, settle_seconds=settle_seconds, now=now)
        if chk.usable:
            warns = [f"newer inputs folder '{name}' not used: {why}" for name, why in skipped if why != 'empty']
            return InputsChoice(folder=folder, skipped=skipped, warnings=warns + date_warnings(folder, chk.newest_mtime, today=today))
        skipped.append((folder.name, chk.reason()))
    ## END for folder in folders...
    detail = f"; newest {skipped[0][0]} {skipped[0][1]}" if skipped else ''
    raise FileNotFoundError(f"[{fig.key}] no complete dated inputs folder under '{fig.inputs.as_posix()}'{detail}")


def resolve_inputs_folder(fig: FigureSpec, date: Optional[str] = None, *, sandbox: Optional[Path] = None, settle_seconds: float = 0.0) -> Path:
    """The dated inputs folder to use (inside ``sandbox`` when given); see :func:`select_inputs`."""
    folder = select_inputs(fig, date, settle_seconds=settle_seconds).folder
    if sandbox is not None:
        assert_inside(folder, sandbox, f'[{fig.key}] inputs folder')
    return folder


def linked_input_date(fig: FigureSpec, link_path: Optional[str]) -> Optional[str]:
    """The ``YYYY-MM-DD`` inputs folder a slot's link points into, or ``None`` when it points elsewhere."""
    if not link_path or fig.inputs is None:
        return None
    try:
        rel = Path(_norm_path(link_path)).relative_to(Path(_norm_path(fig.inputs.resolve())))
    except ValueError:
        return None
    return rel.parts[0] if rel.parts and DATE_DIR_RE.match(rel.parts[0]) else None


def file_fingerprint(path: Path) -> Dict[str, Any]:
    """``{path, size, modified, sha256}`` of ``path``: what a build used, so a later build can say what changed."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    st = path.stat()
    return {'path': path.as_posix(), 'size': st.st_size, 'modified': datetime.fromtimestamp(st.st_mtime).isoformat(timespec='seconds'), 'sha256': h.hexdigest()}


_SVG_TEXT_PREP_VERSION = 1  ## bump when `_prepare_matplotlib_svg_text` changes, so already-built panel PDFs are rendered again


def _prepare_matplotlib_svg_text(svg_text: str) -> str:
    """One ``<text>`` per letter for per-glyph runs whose string contains ff/fi/fl (or the upper-case forms).

    Matplotlib mathtext writes a separate ``x`` per glyph. ``{f\\hspace{...}}`` twice becomes the single string ``ff``.
    VectorCraft ligates that string and draws one glyph at the first ``x``, so the second base sits on the first
    (the extreme-occupancy titles on the summary panels). Splitting the run keeps each absolute position. Runs that
    cannot ligate (``pre-``, the superscripts) are left as matplotlib wrote them. The source file is not changed.
    """
    text_re = re.compile(r'<text\b([^>]*)>(.*?)</text>', re.DOTALL)
    tspan_re = re.compile(r'<tspan\b([^>]*)>([^<]*)</tspan>')
    attr_re = re.compile(r"""([^\s=]+)\s*=\s*(['"])(.*?)\2""", re.DOTALL)
    position_attrs = {'x', 'y', 'dx', 'dy', 'rotate'}
    ligature_pairs = ('ff', 'fi', 'fl', 'FF', 'FI', 'FL')

    def _subfn_tokens(value: str) -> List[str]:
        return value.replace(',', ' ').split()

    def _subfn_split_tspan(attr_str: str, body: str, open_attrs: str) -> Optional[str]:
        attrs = [(m.group(1), m.group(2), m.group(3)) for m in attr_re.finditer(attr_str)]
        by_name = {name: value for name, _quote, value in attrs}
        chars = list(html.unescape(body))
        xs = _subfn_tokens(by_name.get('x', ''))
        if len(xs) < 2 or len(xs) != len(chars) or not any(pair in ''.join(chars) for pair in ligature_pairs):
            return None
        ys, dxs, dys, rots = (_subfn_tokens(by_name.get(key, '')) for key in ('y', 'dx', 'dy', 'rotate'))
        pieces: List[str] = []
        for i, ch in enumerate(chars):
            rendered: List[str] = []
            for name, quote, value in attrs:
                if name == 'x':
                    value = xs[i]
                elif name == 'y':
                    if not ys:
                        continue
                    value = ys[i] if i < len(ys) else ys[-1]
                elif name == 'dx':
                    if i >= len(dxs):
                        continue
                    value = dxs[i]
                elif name == 'dy':
                    if i >= len(dys):
                        continue
                    value = dys[i]
                elif name == 'rotate':
                    if not rots:
                        continue
                    value = rots[i] if i < len(rots) else rots[-1]
                elif name in position_attrs:
                    continue
                rendered.append(f'{name}={quote}{value}{quote}')
            ## END for name, quote, value in attrs...

            attr_txt = (' ' + ' '.join(rendered)) if rendered else ''
            pieces.append(f'<text{open_attrs}><tspan{attr_txt}>{html.escape(ch, quote=False)}</tspan></text>')
        ## END for i, ch in enumerate(chars)...

        return ''.join(pieces)

    def _subfn_rewrite_text(match: 're.Match[str]') -> str:
        open_attrs, inner = match.group(1), match.group(2)
        out: List[str] = []
        buf: List[str] = []
        changed = False

        def _subfn_flush() -> None:
            content = ''.join(buf)
            buf.clear()
            if content.strip():
                out.append(f'<text{open_attrs}>{content}</text>')

        pos = 0
        for m in tspan_re.finditer(inner):
            buf.append(inner[pos:m.start()])
            split = _subfn_split_tspan(m.group(1), m.group(2), open_attrs)
            if split is None:
                buf.append(m.group(0))
            else:
                changed = True
                _subfn_flush()
                out.append(split)
            pos = m.end()
        ## END for m in tspan_re.finditer(inner)...

        buf.append(inner[pos:])
        if not changed:
            return match.group(0)
        _subfn_flush()
        return ''.join(out)

    return text_re.sub(_subfn_rewrite_text, svg_text)


def _matplotlib_svg_needs_text_prep(svg: Path) -> bool:
    """Whether ``svg`` has a per-glyph run VectorCraft would ligate. False when the file is not UTF-8 text."""
    try:
        text = svg.read_text(encoding='utf-8')
    except (OSError, UnicodeError):
        return False
    if '<tspan' not in text or not any(pair in text for pair in ('ff', 'fi', 'fl', 'FF', 'FI', 'FL')):
        return False
    return _prepare_matplotlib_svg_text(text) != text


def _svg_text_prep_stamp(svg: Path) -> Path:
    return svg.with_name(f'.{svg.stem}.svgprep')


def _svg_text_prep_token(svg: Path) -> str:
    st = svg.stat()
    return f'{_SVG_TEXT_PREP_VERSION} {st.st_mtime_ns} {st.st_size}'


def _svg_text_prep_current(svg: Path) -> bool:
    """The panel PDF beside ``svg`` was rendered by this prep version of this exact SVG."""
    stamp = _svg_text_prep_stamp(svg)
    if not stamp.is_file():
        return False
    try:
        recorded = stamp.read_text(encoding='utf-8').strip()
    except OSError:
        return False
    return recorded == _svg_text_prep_token(svg)


def _mark_svg_text_prep(svg: Path) -> None:
    _svg_text_prep_stamp(svg).write_text(_svg_text_prep_token(svg) + '\n', encoding='utf-8')


def convert_svg_to_pdf(client: VectorCraftClient, svg: Path, pdf: Path) -> bool:
    """Render ``svg`` to ``pdf`` with VectorCraft (the same rendering as placing the SVG used to give).

    When art spills past the SVG's page (e.g. a matplotlib legend outside the figure box) the page is first fitted to the
    art, so the linked PDF does not crop it. Returns whether the page was fitted.

    A matplotlib summary SVG is handed to VectorCraft only after :func:`_prepare_matplotlib_svg_text`. That rewrite
    is a temporary copy; the notebook SVG stays as exported.
    """
    try:
        original = svg.read_text(encoding='utf-8')
    except UnicodeError:
        original = None
    fixed = original if original is None else _prepare_matplotlib_svg_text(original)

    def _subfn_render(source: Path) -> bool:
        _page_w, _page_h, art = _page_and_art(_inspect_top(client, source))
        spills = (art[0] < -BOUNDS_TOLERANCE_PT) or (art[1] < -BOUNDS_TOLERANCE_PT) or (art[0] + art[2] > _page_w + BOUNDS_TOLERANCE_PT) or (art[1] + art[3] > _page_h + BOUNDS_TOLERANCE_PT)
        client.run(input=source, commands=[('artboard.fitToArt', {'index': 0})] if spills else [], exports=[pdf])
        return spills

    if fixed is None or fixed == original:
        return _subfn_render(svg)
    with tempfile.TemporaryDirectory(prefix='linked_figures_svg_') as scratch:
        source = Path(scratch).joinpath(svg.name)
        source.write_bytes(fixed.encode('utf-8'))
        return _subfn_render(source)


def ensure_panel_pdf(client: VectorCraftClient, folder: Path, stem: str, *, dry_run: bool = False, rebuild: bool = False) -> Tuple[Path, str]:
    """Return ``(<folder>/<stem>.pdf, action)``, building the PDF from ``<stem>.svg`` when it is missing, older, or ``rebuild``.

    ``action`` is ``'existing'``, ``'converted'``, ``'converted (page fitted to art)'``,
    ``'converted (mathtext ligatures split)'`` (with ``page fitted to art`` when both apply), or (``dry_run``) ``'would-convert'``.
    A PDF with no SVG beside it (written by the notebook itself) is always used as is.

    A matplotlib SVG whose per-glyph text VectorCraft would ligate is rendered again even when the PDF is newer than the
    SVG, until a stamp records that this prep version already rendered this SVG. The stamp is a pipeline dotfile
    (``.<stem>.svgprep``); the notebook SVG is not edited.
    """
    pdf, svg = folder.joinpath(f'{stem}.pdf'), folder.joinpath(f'{stem}.svg')
    needs_prep = svg.is_file() and _matplotlib_svg_needs_text_prep(svg)
    prep_stale = needs_prep and not _svg_text_prep_current(svg)
    if pdf.is_file() and ((not svg.is_file()) or ((not rebuild) and (not prep_stale) and pdf.stat().st_mtime >= svg.stat().st_mtime)):
        return pdf, 'existing'
    assert svg.is_file(), f"neither '{pdf.as_posix()}' nor '{svg.as_posix()}' exists"
    if dry_run:
        return pdf, 'would-convert'
    tmp = svg.parent.joinpath(f'.{svg.stem}.converting.pdf')
    fitted = convert_svg_to_pdf(client, svg, tmp)
    os.replace(tmp, pdf)
    if needs_prep:
        _mark_svg_text_prep(svg)
    if needs_prep and fitted:
        return pdf, 'converted (page fitted to art, mathtext ligatures split)'
    if needs_prep:
        return pdf, 'converted (mathtext ligatures split)'
    return pdf, ('converted (page fitted to art)' if fitted else 'converted')


# ==================================================================================================================== #
# Reading a master                                                                                                     #
# ==================================================================================================================== #

@dataclass(frozen=True)
class DocNode:
    id: Any
    name: str
    kind: str
    visible: bool
    locked: bool
    bounds: Optional[Dict[str, float]]
    ancestors: Tuple[Any, ...] = ()  ## ancestor ids, the layer first


def kind_label(kind: Any) -> str:
    if isinstance(kind, dict):
        return str(kind.get('label') or kind.get('type') or '')
    return str(kind or '')


def build_nodes(find_matches: Iterable[Mapping[str, Any]], inspected: Iterable[Mapping[str, Any]]) -> Dict[Any, DocNode]:
    """Merge ``document.find`` matches (for ancestor paths) with ``document.inspect {ids}`` nodes (for flags and bounds)."""
    ancestors_by_id: Dict[Any, Tuple[Any, ...]] = {}
    for m in find_matches:
        ancestors_by_id[m['id']] = tuple(m.get('path') or ())
    nodes: Dict[Any, DocNode] = {}
    for n in inspected:
        nid = n['id']
        nodes[nid] = DocNode(id=nid, name=str(n.get('name') or ''), kind=kind_label(n.get('kind')), visible=bool(n.get('visible', True)), locked=bool(n.get('locked', False)),
                             bounds=bounds_xywh(n.get('bounds')), ancestors=ancestors_by_id.get(nid, ()))
    ## END for n in inspected...
    return nodes


def effective_visible(node: DocNode, nodes: Mapping[Any, DocNode]) -> bool:
    """Visible itself and in every ancestor (an ancestor missing from ``nodes`` counts as visible)."""
    return node.visible and all(nodes[a].visible for a in node.ancestors if a in nodes)


def on_artboard(bounds: Optional[Mapping[str, float]], artboards: Sequence[Mapping[str, float]]) -> bool:
    """Whether ``bounds`` overlaps any artboard (art left on the pasteboard does not print). No artboards known: True."""
    if not artboards:
        return True
    if not bounds:
        return False
    x0, y0, x1, y1 = bounds['x'], bounds['y'], bounds['x'] + bounds['width'], bounds['y'] + bounds['height']
    for a in artboards:
        ax0, ay0 = float(a.get('x', 0.0)), float(a.get('y', 0.0))
        ax1, ay1 = ax0 + float(a['width']), ay0 + float(a['height'])
        if x0 < ax1 and x1 > ax0 and y0 < ay1 and y1 > ay0:
            return True
    ## END for a in artboards...
    return False


def _cmd_results(steps: Sequence[Mapping[str, Any]]) -> List[Any]:
    return [s.get('result') for s in steps if s.get('step') == 'cmd']


@dataclass
class DocQuery:
    path: Path
    nodes: Dict[Any, DocNode]
    links: List[Dict[str, Any]]  ## links.list rows
    check: Dict[str, Any]  ## links.check result
    artboards: List[Dict[str, Any]] = field(default_factory=list)

    def named(self, name: str, kind: Optional[str] = None) -> List[DocNode]:
        return [n for n in self.nodes.values() if n.name == name and (kind is None or n.kind.lower() == kind.lower())]

    def link_of(self, node_id: Any) -> Optional[Dict[str, Any]]:
        return next((l for l in self.links if l.get('id') == node_id), None)

    def check_status_of(self, node_id: Any) -> Optional[str]:
        """``links.check`` status (ok / modified / missing) of the link that ``node_id`` shows."""
        for row in self.check.get('links') or []:
            if node_id in (row.get('ids') or []):
                return row.get('status')
        return None


Needle = Union[str, Tuple[str, Optional[str]]]  ## a name substring, or (name substring, kind)


def query_document(client: VectorCraftClient, path: Path, needles: Sequence[Needle]) -> DocQuery:
    """Find objects whose names contain any of ``needles`` (plus their ancestors' flags), the document's links and artboards. Read-only."""
    needles = list(dict.fromkeys((n, None) if isinstance(n, str) else (n[0], n[1]) for n in needles))
    finds = [('document.find', {'name': name, 'limit': 10000, **({'kind': kind} if kind else {})}) for name, kind in needles]
    steps = client.run(input=path, commands=finds + [('links.list', {}), ('links.check', {})])
    results = _cmd_results(steps)
    find_results, links_list, links_check = results[:len(needles)], results[len(needles)], results[len(needles) + 1]
    matches: Dict[Any, Dict[str, Any]] = {}
    for r in find_results:
        for m in (r or {}).get('matches') or []:
            matches[m['id']] = m
    ## END for r in find_results...
    ids: List[Any] = list(dict.fromkeys(list(matches) + [a for m in matches.values() for a in (m.get('path') or [])]))
    inspect_params: Dict[str, Any] = {'ids': ids, 'depth': 0} if ids else {'kind': 'Layer', 'limit': 1}
    top = _cmd_results(client.run(input=path, commands=[('document.inspect', inspect_params)]))[0] or {}
    inspected = list(top.get('nodes') or []) if ids else []
    return DocQuery(path=Path(path), nodes=build_nodes(matches.values(), inspected), links=list((links_list or {}).get('links') or []), check=dict(links_check or {}),
                    artboards=list(top.get('artboards') or []))


@dataclass(frozen=True)
class PanelBox:
    """A panel PDF's page size and the bounds of its visible art on that page (pt, page origin top-left)."""
    page_w: float
    page_h: float
    art_x: float
    art_y: float
    art_w: float
    art_h: float


def _inspect_top(client: VectorCraftClient, path: Path) -> Dict[str, Any]:
    steps = client.run(input=path, commands=[('document.inspect', {'depth': 1, 'childLimit': 100000})])
    return _cmd_results(steps)[0] or {}


def _page_and_art(tree: Mapping[str, Any]) -> Tuple[float, float, Tuple[float, float, float, float]]:
    """``(page_w, page_h, (art_x, art_y, art_w, art_h))`` of the first artboard, art relative to the page's top-left."""
    board = (tree.get('artboards') or [{}])[0]
    ox, oy = float(board.get('x', 0.0)), float(board.get('y', 0.0))
    boxes = [bounds_xywh(n.get('bounds')) for n in (tree.get('layers') or []) if n.get('visible', True)]
    boxes = [b for b in boxes if b and b['width'] > 0 and b['height'] > 0]
    assert boxes, f"no visible art in '{tree.get('path')}'"
    x0, y0 = min(b['x'] for b in boxes), min(b['y'] for b in boxes)
    x1, y1 = max(b['x'] + b['width'] for b in boxes), max(b['y'] + b['height'] for b in boxes)
    return float(board['width']), float(board['height']), (x0 - ox, y0 - oy, x1 - x0, y1 - y0)


def panel_box(client: VectorCraftClient, pdf: Path) -> PanelBox:
    page_w, page_h, (ax, ay, aw, ah) = _page_and_art(_inspect_top(client, pdf))
    return PanelBox(page_w=page_w, page_h=page_h, art_x=ax, art_y=ay, art_w=aw, art_h=ah)


TOP_LEFT_100: Dict[str, str] = {'preserve': 'fileDimensions', 'align': 'topLeft'}
KEEP_TRANSFORM: Dict[str, str] = {'preserve': 'transforms'}


def placement_options_for(bounds: Optional[Mapping[str, float]], link: Optional[Mapping[str, Any]], *, tolerance: float = 0.01) -> Dict[str, str]:
    """How a slot takes a re-read file: at 100% with its top-left kept (so a page that grows, e.g. a longer legend label,
    grows right/down instead of shifting the panel) when the slot shows its file at 100%; otherwise keep its scale/position."""
    page_w = float((link or {}).get('pageWidth') or 0.0)
    if bounds and page_w > 0 and abs(bounds['width'] / page_w - 1.0) <= tolerance:
        return dict(TOP_LEFT_100)
    return dict(KEEP_TRANSFORM)


def _norm_path(p: Any) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


# ==================================================================================================================== #
# Migration (one-time): embedded panels -> linked PDF slots                                                            #
# ==================================================================================================================== #

@dataclass
class SlotPlacement:
    slot: str
    object_name: str
    source_id: Any
    source_bounds: Dict[str, float]
    pdf: str
    scale: float
    rect: List[float]  ## [x, y, w, h] of the placed PDF page


@dataclass
class MigrationPlan:
    figure: str
    placements: List[SlotPlacement] = field(default_factory=list)
    already_migrated: List[str] = field(default_factory=list)
    delete_ids: List[Any] = field(default_factory=list)  ## replaced panels + purged hidden copies (outermost only)
    delete_names: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def migration_needles(fig: FigureSpec) -> List[Needle]:
    return [SLOT_PREFIX] + [(s.legacy_name, s.legacy_kind) for s in fig.slots if s.legacy_name] + list(fig.purge_hidden_containing)


def place_rect_for(source: Mapping[str, float], box: PanelBox, *, tolerance: float = SCALE_TOLERANCE) -> Tuple[float, List[float], Optional[str]]:
    """Scale and page rect that put the new panel's art where ``source`` (the old embedded panel's bounds) is, top-left anchored.

    Panels are exported at a fixed physical size, so the old panel is taken as placed at 100% when *either* dimension
    matches the new art's within ``tolerance`` (the other one changing means the art itself grew or shrank, e.g. a new
    legend: warned). Only when neither matches is the mean of the two ratios used.
    """
    sw, sh = source['width'] / box.art_w, source['height'] / box.art_h
    warning: Optional[str] = None
    w_ok, h_ok = abs(sw - 1.0) <= tolerance, abs(sh - 1.0) <= tolerance
    if w_ok and h_ok:
        s = 1.0
    elif w_ok or h_ok:
        s = 1.0
        dim, old, new = ('width', source['width'], box.art_w) if not w_ok else ('height', source['height'], box.art_h)
        warning = f"art {dim} changed {old:.1f} -> {new:.1f} pt at 100% (new legend/labels?); placed at 100%, top-left aligned: check the layout"
    else:
        s = (sw + sh) / 2.0
        if abs(sw - sh) / s > tolerance:
            warning = f"width ratio {sw:.4f} and height ratio {sh:.4f} disagree; using their mean {s:.4f}"
    rect = [source['x'] - s * box.art_x, source['y'] - s * box.art_y, s * box.page_w, s * box.page_h]
    return s, rect, warning


def plan_migration(fig: FigureSpec, query: DocQuery, boxes: Mapping[str, PanelBox], pdfs: Mapping[str, Path]) -> MigrationPlan:
    """Decide, without touching anything, what `migrate` does to ``fig``'s master. Raises when a slot is ambiguous.

    The panel a slot replaces is the one visible object named ``legacy_name`` (of kind ``legacy_kind`` when given).
    When several are visible, only those on an artboard count (leftovers on the pasteboard do not print).
    """
    plan = MigrationPlan(figure=fig.key)
    nodes = query.nodes
    errors: List[str] = []
    for slot in fig.slots:
        existing = query.named(slot.object_name)
        if len(existing) == 1:
            plan.already_migrated.append(slot.name)
            continue
        if len(existing) > 1:
            errors.append(f"{slot.object_name!r}: {len(existing)} objects already carry this name (ids {[n.id for n in existing]})")
            continue
        if not slot.legacy_name:
            plan.warnings.append(f"{slot.name}: optional layout slot is not in the master yet")
            continue
        all_named = query.named(slot.legacy_name, slot.legacy_kind)
        candidates = [n for n in all_named if effective_visible(n, nodes)]
        if len(candidates) > 1:
            on_board = [n for n in candidates if on_artboard(n.bounds, query.artboards)]
            if len(on_board) == 1:
                plan.warnings.append(f"{slot.name}: {len(candidates) - 1} other visible {slot.legacy_name!r} off the artboard left in place (ids {[n.id for n in candidates if n is not on_board[0]]})")
            candidates = on_board
        if len(candidates) != 1:
            kind = f' {slot.legacy_kind}' if slot.legacy_kind else ''
            errors.append(f"{slot.legacy_name!r}: expected exactly 1 visible{kind} object, found {len(candidates)} visible of {len(all_named)} (ids {[n.id for n in all_named]})")
            continue
        source = candidates[0]
        assert source.bounds is not None, f"{slot.legacy_name!r} (id {source.id}) has no bounds"
        if not on_artboard(source.bounds, query.artboards):
            plan.warnings.append(f"{slot.name}: {slot.legacy_name!r} lies off the artboard (on the pasteboard), so it does not print: is this the right panel?")
        scale, rect, warning = place_rect_for(source.bounds, boxes[slot.file])
        if warning:
            plan.warnings.append(f"{slot.name}: {warning}")
        plan.placements.append(SlotPlacement(slot=slot.name, object_name=slot.object_name, source_id=source.id, source_bounds=dict(source.bounds), pdf=str(pdfs[slot.file]), scale=scale, rect=rect))
    ## END for slot in fig.slots...
    if errors:
        raise ValueError(f"[{fig.key}] cannot migrate:\n  " + '\n  '.join(errors))

    ## Delete: the replaced panels, and explicitly hidden objects whose names contain a purge needle. Never a slot object,
    ## never anything inside an object already being deleted (deleting the outer one removes it).
    slot_names = {s.object_name for s in fig.slots}
    doomed = {p.source_id for p in plan.placements}
    doomed |= {n.id for n in nodes.values() if (not n.visible) and n.name not in slot_names and any(k in n.name for k in fig.purge_hidden_containing)}
    outermost = [nid for nid in doomed if not any(a in doomed for a in nodes[nid].ancestors)]
    plan.delete_ids = sorted(outermost, key=str)
    for nid in plan.delete_ids:
        plan.delete_names[nodes[nid].name] = plan.delete_names.get(nodes[nid].name, 0) + 1
    return plan


# ==================================================================================================================== #
# Verification, backup, reports                                                                                        #
# ==================================================================================================================== #

def verify_master(client: VectorCraftClient, path: Path, fig: FigureSpec, expected_pdfs: Optional[Mapping[str, Path]] = None, *, sandbox: Optional[Path] = None,
                  inactive_slot_names: Sequence[str] = ()) -> Dict[str, Any]:
    """Check that every slot is one visible linked Placed Document whose file is current (and, optionally, is
    ``expected_pdfs`` / lies inside ``sandbox``), and that no other link of the master is missing."""
    q = query_document(client, path, [SLOT_PREFIX])
    problems: List[str] = []
    warns: List[str] = []
    slots: Dict[str, Any] = {}
    slot_ids = set()
    inactive_ids = set()
    for slot_name in inactive_slot_names:
        named = q.named(f'{SLOT_PREFIX}{slot_name}')
        for node in named:
            inactive_ids.add(node.id)
            if effective_visible(node, q.nodes):
                problems.append(f"[{fig.key}] 'slot:{slot_name}' is visible but inactive for this layout")
            link = q.link_of(node.id) or {}
            status = q.check_status_of(node.id)
            if not link.get('path'):
                problems.append(f"[{fig.key}] inactive 'slot:{slot_name}' is not linked")
            elif status == 'missing':
                problems.append(f"[{fig.key}] inactive 'slot:{slot_name}' link is missing: '{link.get('path')}'")
            if (sandbox is not None) and link.get('path'):
                try:
                    assert_inside(Path(str(link.get('path'))), sandbox, f"inactive 'slot:{slot_name}' link")
                except SandboxError as e:
                    problems.append(str(e))
        ## END for node in named...
    ## END for slot_name in inactive_slot_names...
    slot_ids |= inactive_ids
    for slot in fig.slots:
        named = q.named(slot.object_name)
        if len(named) != 1:
            problems.append(f"{slot.object_name!r}: {len(named)} objects")
            continue
        node = named[0]
        slot_ids.add(node.id)
        link = q.link_of(node.id) or {}
        status = q.check_status_of(node.id)
        slots[slot.name] = {'id': node.id, 'kind': node.kind, 'bounds': node.bounds, 'link': link.get('path'), 'status': status or link.get('status')}
        if node.kind != 'Placed Document':
            problems.append(f"{slot.object_name!r} is a {node.kind!r}, not a Placed Document")
        if not effective_visible(node, q.nodes):
            problems.append(f"{slot.object_name!r} is hidden")
        if not link or not link.get('path'):
            problems.append(f"{slot.object_name!r} is not linked")
            continue
        if status in ('missing', 'modified'):
            problems.append(f"{slot.object_name!r} link is {status}: '{link.get('path')}'")
        if expected_pdfs is not None and _norm_path(link.get('path')) != _norm_path(expected_pdfs[slot.file]):
            problems.append(f"{slot.object_name!r} links '{link.get('path')}', expected '{expected_pdfs[slot.file]}'")
        if sandbox is not None:
            try:
                assert_inside(Path(str(link.get('path'))), sandbox, f'{slot.object_name!r} link')
            except SandboxError as e:
                problems.append(str(e))
    ## END for slot in fig.slots...
    for row in q.check.get('links') or []:
        if set(row.get('ids') or []) & slot_ids:
            continue
        if row.get('status') == 'missing':
            problems.append(f"link {row.get('name')!r} is missing: '{row.get('path')}'")
        elif row.get('status') == 'modified':
            warns.append(f"link {row.get('name')!r} changed on disk since the master last read it: '{row.get('path')}'")
    ## END for row in q.check.get('links')...
    result: Dict[str, Any] = {'ok': not problems, 'problems': problems, 'warnings': warns, 'slots': slots}
    if fig.labels:
        label_verification = verify_labels(client, path, fig)
        problems.extend(label_verification['problems'])
        result['labels'] = label_verification['labels']
        result['ok'] = not problems
    return result


# ==================================================================================================================== #
# Labels: live text in a master (panel letters, axis labels), listed as [[figure.label]] in the manifest               #
# ==================================================================================================================== #

def inspect_labels(client: VectorCraftClient, path: Path, labels: Sequence[LabelSpec]) -> Tuple[Dict[str, DocNode], Dict[str, Any]]:
    """``(label name -> its Type object, layer name -> layer id)`` for the ``labels`` present in the master. A hidden layer counts as a hidden label."""
    wanted = {(l.layer, l.name) for l in labels}
    layer_names = list(dict.fromkeys(l.layer for l in labels))
    q = query_document(client, path, layer_names)
    found: Dict[str, DocNode] = {}
    layer_ids: Dict[str, Any] = {}
    for layer_name in layer_names:
        layers = q.named(layer_name, 'Layer')
        if len(layers) > 1:
            raise ValueError(f"expected 1 '{layer_name}' layer, found {len(layers)}")
        if not layers:
            continue
        layer = layers[0]
        layer_ids[layer_name] = layer.id
        inspected = _cmd_results(client.run(input=path, commands=[('document.inspect', {'ids': [layer.id], 'depth': 1, 'childLimit': 1000})]))[0] or {}
        info = next((n for n in (inspected.get('nodes') or []) if n.get('id') == layer.id), {})
        for child in info.get('children') or []:
            name = str(child.get('name') or '')
            if ((layer_name, name) not in wanted) or (kind_label(child.get('kind')).lower() != 'type'):
                continue
            if name in found:
                raise ValueError(f"more than one label '{name}' on '{layer_name}'")
            found[name] = DocNode(id=child['id'], name=name, kind='Type', visible=layer.visible and bool(child.get('visible', True)), locked=bool(child.get('locked', False)),
                                  bounds=bounds_xywh(child.get('bounds')), ancestors=(layer.id,))
        ## END for child in info.get('children')...
    ## END for layer_name in layer_names...
    return found, layer_ids


def label_targets(query: DocQuery, labels: Sequence[LabelSpec]) -> Dict[str, Dict[str, Any]]:
    """``{label name: {x, y, active}}`` from where each label's slot sits now and which file that slot links."""
    targets: Dict[str, Dict[str, Any]] = {}
    for label in labels:
        named = query.named(f'{SLOT_PREFIX}{label.slot}')
        if (len(named) != 1) or (not named[0].bounds):
            raise ValueError(f"label '{label.name}': expected 1 'slot:{label.slot}' with bounds, found {len(named)}")
        linked = str((query.link_of(named[0].id) or {}).get('path') or '')
        linked_stem = Path(linked.replace('\\', '/')).stem
        edge_y = float(named[0].bounds['y']) + (float(named[0].bounds['height']) if label.anchor == 'bottom' else 0.0)
        targets[label.name] = {'x': float(named[0].bounds['x']) + label.dx, 'y': edge_y + label.dy, 'active': (not label.when_files) or (linked_stem in label.when_files)}
    ## END for label in labels...
    return targets


def verify_labels(client: VectorCraftClient, path: Path, fig: FigureSpec) -> Dict[str, Any]:
    """Check that every label the current layout shows is present, visible, in place and on the artboard, and that the others are hidden. Read-only."""
    problems: List[str] = []
    labels_out: Dict[str, Any] = {}
    q = query_document(client, path, [SLOT_PREFIX])
    try:
        targets = label_targets(q, fig.labels)
        found, _layer_ids = inspect_labels(client, path, fig.labels)
    except ValueError as e:
        return {'ok': False, 'problems': [f'[{fig.key}] {e}'], 'labels': labels_out}
    for label in fig.labels:
        target, node = targets[label.name], found.get(label.name)
        if not target['active']:
            if (node is not None) and node.visible:
                problems.append(f"[{fig.key}] label '{label.name}' is visible but does not belong to this layout")
            continue
        if node is None:
            problems.append(f"[{fig.key}] missing label '{label.name}' on layer '{label.layer}'")
            continue
        bounds = node.bounds or {}
        labels_out[label.name] = {'id': node.id, 'bounds': node.bounds, 'target': {'x': target['x'], 'y': target['y']}, 'visible': node.visible}
        if not node.visible:
            problems.append(f"[{fig.key}] label '{label.name}' is hidden")
        dx, dy = float(bounds.get('x', 0.0)) - target['x'], float(bounds.get('y', 0.0)) - target['y']
        if (abs(dx) > BOUNDS_TOLERANCE_PT) or (abs(dy) > BOUNDS_TOLERANCE_PT):
            problems.append(f"[{fig.key}] label '{label.name}' bounds moved {{'x': {round(dx, 3)}, 'y': {round(dy, 3)}}}")
        if q.artboards:
            board = q.artboards[0]
            overhang = float(bounds.get('y', 0.0)) + float(bounds.get('height', 0.0)) - (float(board.get('y', 0.0)) + float(board['height']))
            if overhang > BOUNDS_TOLERANCE_PT:
                problems.append(f"[{fig.key}] label '{label.name}' runs {round(overhang, 3)} pt past the bottom of the artboard")
    ## END for label in fig.labels...
    return {'ok': not problems, 'problems': problems, 'labels': labels_out}


def apply_labels(client: VectorCraftClient, master: Path, dest: Path, fig: FigureSpec) -> Dict[str, Any]:
    """Show and position the labels of the current layout, hide the others, and write ``dest``.

    A missing label is made by copying another label of the same layer, so it keeps that layer's text style. When the layer has
    none left to copy it is skipped here, and ``verify_labels`` then stops the update before the master is replaced.
    """
    targets = label_targets(query_document(client, master, [SLOT_PREFIX]), fig.labels)
    found, layer_ids = inspect_labels(client, master, fig.labels)
    created: List[str] = []
    for label in fig.labels:
        if (label.name in found) or (not targets[label.name]['active']):
            continue
        source = next((found[other.name] for other in fig.labels if (other.layer == label.layer) and (other.name in found)), None)
        if source is None:
            continue
        copied = _cmd_results(client.run(input=master, commands=[('layer.move', {'ids': [source.id], 'target': layer_ids[label.layer], 'place': 'inside', 'copy': True}),
                                                                 ('file.saveCopy', {'path': str(dest)})]))[0] or {}
        new_ids = list(copied.get('ids') or [])
        if len(new_ids) != 1:
            raise RuntimeError(f"[{fig.key}] could not create label '{label.name}': ids {new_ids}")
        client.run(input=dest, commands=[('object.setProps', {'ids': new_ids, 'name': label.name, 'visible': True}), ('text.setText', {'id': new_ids[0], 'text': label.text}),
                                         ('file.saveCopy', {'path': str(dest)})])
        master = dest
        found, layer_ids = inspect_labels(client, master, fig.labels)
        created.append(label.name)
    ## END for label in fig.labels...

    cmds: List[Any] = []
    placed: Dict[str, Dict[str, float]] = {}
    bottom = 0.0
    for label in fig.labels:
        node, target = found.get(label.name), targets[label.name]
        if node is None:
            continue
        cmds.append(('object.setProps', {'ids': [node.id], 'visible': bool(target['active'])}))
        if not target['active']:
            continue
        cmds.append(('text.setText', {'id': node.id, 'text': label.text}))
        bounds = node.bounds or {}
        dx, dy = target['x'] - float(bounds.get('x', 0.0)), target['y'] - float(bounds.get('y', 0.0))
        if (abs(dx) > BOUNDS_TOLERANCE_PT) or (abs(dy) > BOUNDS_TOLERANCE_PT):
            cmds.append(('object.move', {'ids': [node.id], 'dx': dx, 'dy': dy}))
        placed[label.name] = {'x': target['x'], 'y': target['y']}
        bottom = max(bottom, target['y'] + float(bounds.get('height', 0.0)))
    ## END for label in fig.labels...
    cmds.append(('file.saveCopy', {'path': str(dest)}))
    client.run(input=master, commands=cmds)
    return {'created': created, 'placed': placed, 'bottom': bottom}


def check_published(fig: FigureSpec) -> List[str]:
    """``published`` must lead to the master when it is set; absent in this tree is fine."""
    pub = fig.published
    if pub is None or (not pub.exists() and not pub.is_symlink()):
        return []
    if pub.resolve() != fig.master_file:
        kind = 'symlink' if pub.is_symlink() else 'file'
        return [f"published {kind} '{pub.as_posix()}' leads to '{pub.resolve().as_posix()}', not the master '{fig.master_file.as_posix()}'"]
    return []


def conflicted_copies(path: Path) -> List[str]:
    """Dropbox ``<stem> (... conflicted copy ...)<ext>`` siblings of ``path``."""
    return sorted(p.name for p in path.parent.glob(f'{glob_escape(path.stem)} (*conflicted copy*){path.suffix}'))


def glob_escape(s: str) -> str:
    return re.sub(r'([\[\]\*\?])', r'[\1]', s)


def verify_figure(client: VectorCraftClient, manifest: Manifest, fig: FigureSpec, *, separate_laps_pbes_figures: bool = False,
                  figures_config_dict: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Read-only check of one figure as it stands: slots (or, for a static figure, its links), published link, Dropbox conflicts."""
    master = fig.master_file
    if not master.is_file():
        return {'ok': False, 'problems': [f"master '{master.as_posix()}' does not exist"], 'warnings': []}
    separate = layout_separate_laps_pbes_figures(fig, figures_config_dict=figures_config_dict, separate_laps_pbes_figures=separate_laps_pbes_figures)
    layout_fig = layout_figure(fig, figures_config_dict=figures_config_dict, separate_laps_pbes_figures=separate)
    if fig.key == FIG4_KEY:
        inactive = fig4_inactive_slot_names(separate)
    elif fig.key == FIGS8_KEY:
        inactive = figs8_inactive_slot_names(figures_config_dict, layout_fig=layout_fig)
        folders = dated_input_folders(fig.inputs)
        if folders:
            layout_fig, _missing = drop_missing_figs8_scatter_slots(layout_fig, folders[0])
            inactive = figs8_inactive_slot_names(figures_config_dict, layout_fig=layout_fig)
    else:
        inactive = ()
    if not fig.relinked:  ## static, or on hold (not migrated yet): only its links are checked
        result = verify_master(client, master, FigureSpec(key=fig.key, master=fig.master, inputs=None, slots=(), static=True))
        result.pop('slots', None)
    else:
        result = verify_master(client, master, layout_fig, sandbox=manifest.inputs_root, inactive_slot_names=inactive)
        if fig.key == FIG4_KEY:
            overlay_verification = verify_fig4_overlays(client, master, layout_fig)
            letter_verification = verify_fig4_letters(client, master)
            result['overlays'] = overlay_verification['overlays']
            result['letters'] = letter_verification['letters']
            result['problems'] = list(result['problems']) + list(overlay_verification['problems']) + list(letter_verification['problems'])
    result['problems'] = list(result['problems']) + check_published(fig)
    conflicts = conflicted_copies(master)
    if conflicts:
        result['warnings'] = list(result['warnings']) + [f'Dropbox conflicted copies beside the master: {conflicts}']
    result['ok'] = not result['problems']
    return result


def backup_master(fig: FigureSpec, *, tag: str) -> Path:
    real = fig.master_file
    bak_dir = real.parent.joinpath('_BAK')
    bak_dir.mkdir(exist_ok=True)
    dst = bak_dir.joinpath(f"{real.stem}_{datetime.now():%Y-%m-%d_%H%M%S}_{tag}{real.suffix}")
    shutil.copy2(real, dst)
    return dst


def replace_with_retry(src: Path, dst: Path, *, attempts: int = 12, delay_s: float = 0.25) -> None:
    """``os.replace`` with a short retry: Dropbox or VectorCraft can keep a just-written PDF locked on Windows."""
    last: Optional[BaseException] = None
    for _attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError as e:
            last = e
            time.sleep(delay_s)
    ## END for _attempt in range(attempts)...
    raise last


def swap_into_place(tmp: Path, fig: FigureSpec) -> Path:
    """Replace the master's real file (never a symlink that leads to it) with ``tmp``; return the real file."""
    real = fig.master_file
    assert tmp.parent.resolve() == real.parent, f"'{tmp}' must be beside '{real}' so the swap is one rename"
    replace_with_retry(tmp, real)
    return real


def gui_running() -> bool:
    if sys.platform != 'win32':
        return False
    try:
        out = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq vectorcraft.exe', '/NH'], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return 'vectorcraft.exe' in out.lower()


class GuiOpenError(RuntimeError):
    """VectorCraft is running, so a master this run rewrites may be open (and a later save there would undo the update)."""


def ensure_gui_closed(force: bool = False) -> None:
    if gui_running():
        if not force:
            raise GuiOpenError('VectorCraft is running: close it (or at least every master this run rewrites) and run again, or pass --force')
        warnings.warn('VectorCraft is running (--force): do not save any master it has open, or that save will overwrite this update.')


def write_report(client: VectorCraftClient, report_dir: Path, *, title: str, before: Path, after: Path, details: Mapping[str, Any], ppi: int = 150) -> Path:
    """Render ``before``/``after`` to PNG and write ``report.html`` + ``report.json`` side by side in ``report_dir``."""
    report_dir.mkdir(parents=True, exist_ok=True)
    before_png, after_png = report_dir.joinpath('before.png'), report_dir.joinpath('after.png')
    client.run(input=before, exports=[before_png], ppi=ppi)
    client.run(input=after, exports=[after_png], ppi=ppi)
    report_dir.joinpath('report.json').write_text(json.dumps(details, indent=2, default=str), encoding='utf-8')
    rows = ''.join(f"<tr><th>{html.escape(str(k))}</th><td><pre>{html.escape(json.dumps(v, indent=2, default=str))}</pre></td></tr>" for k, v in details.items())
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:14px system-ui,sans-serif;margin:16px}} .pair{{display:flex;gap:16px}} .pair figure{{margin:0;flex:1}} img{{width:100%;border:1px solid #ccc;background:#fff}} th{{text-align:left;vertical-align:top;padding-right:12px}} pre{{margin:0;white-space:pre-wrap}}</style></head>
<body><h1>{html.escape(title)}</h1><div class="pair"><figure><figcaption>Before: {html.escape(before.name)}</figcaption><img src="before.png"></figure>
<figure><figcaption>After: {html.escape(after.name)}</figcaption><img src="after.png"></figure></div><table>{rows}</table></body></html>"""
    out = report_dir.joinpath('report.html')
    out.write_text(page, encoding='utf-8')
    return out


def _report_dir(manifest: Manifest, fig: FigureSpec, action: str) -> Path:
    tree = '' if manifest.tree == 'testing' else f'_{manifest.tree}'
    return manifest.reports_dir.joinpath(f"{datetime.now():%Y-%m-%d_%H%M%S}{tree}_{fig.key}_{action}")


# ==================================================================================================================== #
# Commands                                                                                                             #
# ==================================================================================================================== #

def status(manifest: Manifest, keys: Optional[Sequence[str]] = None, *, settle_seconds: float = 0.0, separate_laps_pbes_figures: bool = False,
           figures_config_dict: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for fig in manifest.select(keys):
        separate = layout_separate_laps_pbes_figures(fig, figures_config_dict=figures_config_dict, separate_laps_pbes_figures=separate_laps_pbes_figures)
        layout_fig = layout_figure(fig, figures_config_dict=figures_config_dict, separate_laps_pbes_figures=separate)
        row: Dict[str, Any] = {'figure': fig.key, 'static': fig.static, 'master': fig.master_file.as_posix(), 'master_exists': fig.master_file.is_file()}
        if fig.note:
            row['note'] = fig.note
        if fig.hold:
            row['hold'] = fig.hold
        if not fig.static:
            try:
                choice: Optional[InputsChoice] = select_inputs(layout_fig, settle_seconds=settle_seconds)
            except FileNotFoundError as e:
                choice, row['error'] = None, str(e)
            row['use_inputs'] = choice.folder.name if choice else None
            row['skipped_newer'] = [f'{name}: {why}' for name, why in choice.skipped] if choice else []
            row['unslotted_in_used'] = unslotted_files(choice.folder, layout_fig) if choice else []
            row['warnings'] = choice.warnings if choice else []
        rows.append(row)
    ## END for fig in manifest.select(keys)...
    return rows


PANEL_HINTS: Tuple[str, ...] = ('.svg', '.pdf', '.png', SLOT_PREFIX)


def layers(client: VectorCraftClient, fig: FigureSpec) -> List[Dict[str, Any]]:
    """Panel-like objects in ``fig``'s master: names with a file extension or ``slot:``, plus every linked object."""
    q = query_document(client, fig.master_file, list(PANEL_HINTS))
    linked_ids = {l.get('id') for l in q.links}
    rows: List[Dict[str, Any]] = []
    for n in q.nodes.values():
        if not any(h in n.name for h in PANEL_HINTS) and n.id not in linked_ids:
            continue
        link = q.link_of(n.id) or {}
        rows.append({'id': n.id, 'name': n.name, 'kind': n.kind, 'visible': effective_visible(n, q.nodes), 'on_artboard': on_artboard(n.bounds, q.artboards),
                     'bounds': {k: round(v, 1) for k, v in (n.bounds or {}).items()}, 'link': link.get('path'), 'link_status': q.check_status_of(n.id) or link.get('status')})
    ## END for n in q.nodes.values()...
    rows.sort(key=lambda r: (not r['visible'], not r['on_artboard'], r['name']))
    return rows


def migrate(client: VectorCraftClient, manifest: Manifest, fig: FigureSpec, *, date: Optional[str] = None, apply: bool = False, dry_run: bool = False, rebuild_pdfs: bool = False,
            settle_seconds: float = 0.0) -> Dict[str, Any]:
    """Replace ``fig``'s embedded panels with linked-PDF slots. Writes ``<master>__LINKED_REVIEW.pdf`` unless ``apply``."""
    assert not fig.static, f'[{fig.key}] is static: nothing to migrate'
    fig = figure_for_fig4_layout(fig, separate_laps_pbes_figures=True)  ## original Artboard 4 master is the split 2-bar layout
    master = fig.master_file
    source_master = master
    fig2_prep: Optional[Path] = None
    if fig.key == FIG2_KEY:
        fig2_prep = master.parent.joinpath(f'.{master.stem}.fig2prep.pdf')
        prepare_fig2_notebook_panels(client, master, fig2_prep)
        source_master = fig2_prep
    choice = select_inputs(fig, date, settle_seconds=settle_seconds)
    folder = choice.folder
    assert_inside(folder, manifest.inputs_root, f'[{fig.key}] inputs folder')
    pdf_actions = {s.file: ensure_panel_pdf(client, folder, s.file, dry_run=dry_run, rebuild=rebuild_pdfs) for s in fig.slots}
    pdfs = {stem: p for stem, (p, _a) in pdf_actions.items()}
    query = query_document(client, source_master, migration_needles(fig))
    boxes: Dict[str, PanelBox] = {}
    with tempfile.TemporaryDirectory(prefix='linked_figures_') as scratch:
        for stem, p in pdfs.items():
            if not p.is_file():  ## dry-run before the PDF exists: measure a throwaway conversion, write nothing beside the inputs
                p = Path(scratch).joinpath(f'{Path(stem).name}.pdf')
                convert_svg_to_pdf(client, folder.joinpath(f'{stem}.svg'), p)
            boxes[stem] = panel_box(client, p)
        ## END for stem, p in pdfs.items()...
    try:
        plan = plan_migration(fig, query, boxes, pdfs)
        if fig.key in (FIG2_KEY, FIG5_KEY):
            for placement in plan.placements:
                box = boxes[next(s.file for s in fig.slots if s.name == placement.slot)]
                placement.rect = [placement.source_bounds['x'], placement.source_bounds['y'], box.page_w, box.page_h]
                placement.scale = 1.0
            ## END for placement in plan.placements...
    except Exception:
        if fig2_prep is not None and fig2_prep.exists():
            fig2_prep.unlink()
        raise
    summary: Dict[str, Any] = {'figure': fig.key, 'tree': manifest.tree, 'master': master.as_posix(), 'inputs': folder.as_posix(), 'input_warnings': choice.warnings,
                               'pdfs': {k: a for k, (_p, a) in pdf_actions.items()}, 'plan': asdict(plan)}
    if dry_run or not plan.placements:
        summary['result'] = 'dry-run' if dry_run else 'nothing to migrate'
        if fig2_prep is not None and fig2_prep.exists():
            fig2_prep.unlink()
        return summary

    work = master.parent
    stage1 = work.joinpath(f'.{master.stem}.migrating1.pdf')
    stage2 = work.joinpath(f'.{master.stem}.migrating2.pdf')
    layout_tmp: Optional[Path] = work.joinpath(f'.{master.stem}.figlayout.pdf') if fig.key in (FIG2_KEY, FIG5_KEY) else None
    try:
        ## 1) place every linked PDF (ids are only known afterwards)
        steps = client.run(input=source_master, commands=[('file.place', {'path': p.pdf, 'link': True, 'rect': p.rect, 'crop': 'crop', 'showImportOptions': False}) for p in plan.placements] + [('file.saveCopy', {'path': str(stage1)})])
        placed = [r['ids'][0] for r in _cmd_results(steps)[:len(plan.placements)]]
        assert all(r.get('linked') for r in _cmd_results(steps)[:len(plan.placements)]), 'file.place did not link every panel'
        ## 2) name the new slots, put each where its panel was in the stacking order, delete the old panels and hidden copies
        cmds: List[Any] = []
        for p, new_id in zip(plan.placements, placed):
            cmds.append(('object.setProps', {'ids': [new_id], 'name': p.object_name}))
            cmds.append(('layer.move', {'ids': [new_id], 'target': p.source_id, 'place': 'above'}))
            cmds.append(('links.placementOptions', {'ids': [new_id], **(TOP_LEFT_100 if p.scale == 1.0 else KEEP_TRANSFORM)}))
        ## END for p, new_id in zip(...)
        if plan.delete_ids:
            cmds.append(('object.setProps', {'ids': plan.delete_ids, 'locked': False}))
            cmds.append(('layer.delete', {'ids': plan.delete_ids}))
        cmds.append(('file.saveCopy', {'path': str(stage2)}))
        client.run(input=stage1, commands=cmds)
        if fig.key == FIG2_KEY and layout_tmp is not None:
            summary['layout'] = apply_fig2_layout(client, stage2, layout_tmp)
            os.replace(layout_tmp, stage2)
            layout_tmp = None
        elif fig.key == FIG5_KEY and layout_tmp is not None:
            summary['layout'] = apply_fig5_layout(client, stage2, layout_tmp, fig)
            os.replace(layout_tmp, stage2)
            layout_tmp = None
        verification = verify_master(client, stage2, fig, expected_pdfs=pdfs, sandbox=manifest.inputs_root)
        summary['verification'] = verification
        if not verification['ok']:
            raise RuntimeError(f"[{fig.key}] migrated document failed verification: {verification['problems']} (left at '{stage2.as_posix()}')")
        if apply:
            summary['backup'] = backup_master(fig, tag='pre-migrate').as_posix()
            out = swap_into_place(stage2, fig)
            conflicts = conflicted_copies(out)
            if conflicts:
                summary['dropbox_conflicts'] = conflicts
        else:
            out = master.with_name(f'{master.stem}__LINKED_REVIEW{master.suffix}')
            os.replace(stage2, out)
        summary['output'] = out.as_posix()
        summary['report'] = write_report(client, _report_dir(manifest, fig, 'migrate' if apply else 'migrate-review'), title=f'{fig.key}: migrate to linked slots',
                                         before=Path(summary.get('backup') or fig.master_file), after=out, details=summary).as_posix()
    finally:
        for p in (stage1, stage2, fig2_prep, layout_tmp):
            if p is not None and Path(p).exists() and (p != stage2 or summary.get('output')):
                Path(p).unlink()
    return summary


def fig4_layout_needles(fig: FigureSpec) -> List[Needle]:
    names: List[Needle] = [SLOT_PREFIX, FIG4_OVERLAY_SOURCE_NAME, FIG4_OVERLAY_LAYER, FIG4_LETTER_LAYER, FIG4_SUMMARY_LETTER_LAYER]
    for overlay in fig.overlays:
        names.extend([overlay.name, overlay.layer, overlay.source_name])
    ## END for overlay in fig.overlays...
    return names


def overlay_bounds_delta(node: DocNode, overlay: OverlaySpec) -> Dict[str, float]:
    bounds = node.bounds or {}
    return {k: float(bounds.get(k, 0.0)) - float(getattr(overlay, k)) for k in ('x', 'y', 'width', 'height')}


def overlay_on_layer(node: DocNode, query: DocQuery, layer_name: str) -> bool:
    layer_ids = {n.id for n in (query.named(layer_name, 'Layer') or query.named(layer_name))}
    return bool(node.ancestors) and (node.ancestors[0] in layer_ids)


def fig4_overlay_needs_update(query: DocQuery, overlays: Sequence[OverlaySpec]) -> bool:
    """Whether any Figure 4 helper-arrow overlay is missing, hidden, on the wrong layer, or off its saved bounds."""
    for overlay in overlays:
        named = query.named(overlay.name)
        if len(named) != 1:
            return True
        node = named[0]
        if (not effective_visible(node, query.nodes)) or (not overlay_on_layer(node, query, overlay.layer)):
            return True
        if any(abs(v) > BOUNDS_TOLERANCE_PT for v in overlay_bounds_delta(node, overlay).values()):
            return True
    ## END for overlay in overlays...
    return False


def fig4_layout_needs_update(query: DocQuery, separate_laps_pbes_figures: bool, overlays: Sequence[OverlaySpec] = ()) -> bool:
    """Whether Artboard 4 still shows the other summary layout, or is missing the helper-arrow overlays."""
    if FIG4_ALL_SUMMARY_SLOT and len(query.named(f'{SLOT_PREFIX}{FIG4_ALL_SUMMARY_SLOT}')) != 1 and (not separate_laps_pbes_figures):
        return True
    for slot_name in FIG4_SPLIT_SUMMARY_SLOTS:
        named = query.named(f'{SLOT_PREFIX}{slot_name}')
        if len(named) != 1:
            return True
        visible = effective_visible(named[0], query.nodes)
        if separate_laps_pbes_figures != visible:
            return True
    ## END for slot_name in FIG4_SPLIT_SUMMARY_SLOTS...
    all_named = query.named(f'{SLOT_PREFIX}{FIG4_ALL_SUMMARY_SLOT}')
    if len(all_named) == 1:
        all_visible = effective_visible(all_named[0], query.nodes)
        if (not separate_laps_pbes_figures) != all_visible:
            return True
    return fig4_overlay_needs_update(query, overlays)


def inspect_fig4_letters(client: VectorCraftClient, path: Path) -> Dict[str, DocNode]:
    """Return the Figure 4 panel-letter Type objects keyed by ``a``/``b``/``c``/``d``."""
    q = query_document(client, path, [FIG4_LETTER_LAYER, FIG4_SUMMARY_LETTER_LAYER])
    letters: Dict[str, DocNode] = {}
    for layer_name in (FIG4_LETTER_LAYER, FIG4_SUMMARY_LETTER_LAYER):
        layers = q.named(layer_name, 'Layer') or q.named(layer_name)
        if len(layers) != 1:
            raise ValueError(f"[fig4] expected 1 '{layer_name}' layer, found {len(layers)}")
        inspected = _cmd_results(client.run(input=path, commands=[('document.inspect', {'ids': [layers[0].id], 'depth': 1, 'childLimit': 100})]))[0] or {}
        layer_info = next((n for n in (inspected.get('nodes') or []) if n.get('id') == layers[0].id), {})
        for child in layer_info.get('children') or []:
            name = str(child.get('name') or '')
            if name in FIG4_LETTER_SPECS and kind_label(child.get('kind')).lower() == 'type' and layer_name == FIG4_LETTER_SPECS[name]['layer']:
                letters[name] = DocNode(id=child['id'], name=name, kind='Type', visible=bool(child.get('visible', True)), locked=bool(child.get('locked', False)),
                                        bounds=bounds_xywh(child.get('bounds')), ancestors=(layers[0].id,))
            elif (name == 'c') and (layer_name == FIG4_LETTER_LAYER) and kind_label(child.get('kind')).lower() == 'type':
                letters['_legacy_bottom_c'] = DocNode(id=child['id'], name=name, kind='Type', visible=bool(child.get('visible', True)), locked=bool(child.get('locked', False)),
                                                      bounds=bounds_xywh(child.get('bounds')), ancestors=(layers[0].id,))
        ## END for child in layer_info.get('children')...
    ## END for layer_name in (FIG4_LETTER_LAYER, FIG4_SUMMARY_LETTER_LAYER)...
    return letters


def fig4_letter_target_bounds(letter: str, summary_bounds: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    spec = FIG4_LETTER_SPECS[letter]
    x = float(spec['x'])
    y = float(spec['y'])
    if (letter == 'c') and summary_bounds:
        x = float(summary_bounds.get('x', 0.0)) - FIG4_C_SUMMARY_OFFSET_X
        y = float(FIG4_LETTER_SPECS['a']['y'])
    return {'x': x, 'y': y}


def fig4_letters_need_update(client: VectorCraftClient, path: Path) -> bool:
    """Whether any Figure 4 panel letter is missing, hidden, on the wrong layer, or off its saved bounds."""
    try:
        letters = inspect_fig4_letters(client, path)
    except ValueError:
        return True
    q = query_document(client, path, [SLOT_PREFIX])
    summary = q.named(f'{SLOT_PREFIX}{FIG4_ALL_SUMMARY_SLOT}')
    summary_bounds = summary[0].bounds if (len(summary) == 1 and effective_visible(summary[0], q.nodes)) else None
    for letter, spec in FIG4_LETTER_SPECS.items():
        node = letters.get(letter)
        if node is None or (not node.visible):
            return True
        target = fig4_letter_target_bounds(letter, summary_bounds)
        bounds = node.bounds or {}
        if (abs(float(bounds.get('x', 0.0)) - target['x']) > BOUNDS_TOLERANCE_PT) or (abs(float(bounds.get('y', 0.0)) - target['y']) > BOUNDS_TOLERANCE_PT):
            return True
        layer_nodes = q.named(str(spec['layer']), 'Layer') or q.named(str(spec['layer']))
        if (not layer_nodes) or (node.ancestors[0] != layer_nodes[0].id):
            return True
    ## END for letter, spec in FIG4_LETTER_SPECS.items()...
    return False


def apply_fig4_letters(client: VectorCraftClient, master: Path, dest: Path) -> Dict[str, Any]:
    """Ensure Figure 4 panel letters a/b/c/d match the hand-labeled reference."""
    letters = inspect_fig4_letters(client, master)
    q = query_document(client, master, [SLOT_PREFIX, FIG4_LETTER_LAYER, FIG4_SUMMARY_LETTER_LAYER])
    summary = q.named(f'{SLOT_PREFIX}{FIG4_ALL_SUMMARY_SLOT}')
    summary_bounds = summary[0].bounds if (len(summary) == 1 and effective_visible(summary[0], q.nodes)) else None
    cmds: List[Any] = []
    created: List[str] = []

    legacy_c = letters.pop('_legacy_bottom_c', None)
    if ('d' not in letters) and (legacy_c is not None):
        cmds.append(('object.setProps', {'ids': [legacy_c.id], 'name': 'd'}))
        cmds.append(('text.setText', {'id': legacy_c.id, 'text': 'd'}))

    source = letters.get('a') or letters.get('b') or letters.get('d')
    if source is None:
        raise ValueError('[fig4] missing panel letter a/b/d to copy for missing labels')

    missing = [letter for letter in FIG4_LETTER_SPECS if letter not in letters]
    if cmds or missing:
        cmds.append(('file.saveCopy', {'path': str(dest)}))
        client.run(input=master, commands=cmds)
        master = dest
        letters = inspect_fig4_letters(client, master)
        q = query_document(client, master, [SLOT_PREFIX, FIG4_LETTER_LAYER, FIG4_SUMMARY_LETTER_LAYER])
        source = letters.get('a') or letters.get('b') or letters.get('d')

    for letter, spec in FIG4_LETTER_SPECS.items():
        if letter in letters:
            continue
        layers = q.named(str(spec['layer']), 'Layer') or q.named(str(spec['layer']))
        if len(layers) != 1:
            raise ValueError(f"[fig4] expected 1 '{spec['layer']}' layer, found {len(layers)}")
        copied = _cmd_results(client.run(input=master, commands=[('layer.move', {'ids': [source.id], 'target': layers[0].id, 'place': 'inside', 'copy': True}),
                                                                ('file.saveCopy', {'path': str(dest)})]))[0] or {}
        new_ids = list(copied.get('ids') or [])
        if len(new_ids) != 1:
            raise RuntimeError(f"[fig4] could not create panel letter '{letter}': ids {new_ids}")
        client.run(input=dest, commands=[('object.setProps', {'ids': new_ids, 'name': letter, 'visible': True}),
                                         ('text.setText', {'id': new_ids[0], 'text': letter}),
                                         ('file.saveCopy', {'path': str(dest)})])
        master = dest
        letters = inspect_fig4_letters(client, master)
        q = query_document(client, master, [SLOT_PREFIX, FIG4_LETTER_LAYER, FIG4_SUMMARY_LETTER_LAYER])
        created.append(letter)
    ## END for letter, spec in FIG4_LETTER_SPECS.items()...

    cmds = []
    placed: Dict[str, Dict[str, float]] = {}
    for letter, spec in FIG4_LETTER_SPECS.items():
        node = letters.get(letter)
        if node is None:
            raise ValueError(f"[fig4] missing panel letter '{letter}'")
        layers = q.named(str(spec['layer']), 'Layer') or q.named(str(spec['layer']))
        if len(layers) != 1:
            raise ValueError(f"[fig4] expected 1 '{spec['layer']}' layer, found {len(layers)}")
        if node.ancestors[0] != layers[0].id:
            cmds.append(('layer.move', {'ids': [node.id], 'target': layers[0].id, 'place': 'inside'}))
        cmds.append(('object.setProps', {'ids': [node.id], 'name': letter, 'visible': True}))
        cmds.append(('text.setText', {'id': node.id, 'text': letter}))
        target = fig4_letter_target_bounds(letter, summary_bounds)
        bounds = node.bounds or {}
        dx = target['x'] - float(bounds.get('x', 0.0))
        dy = target['y'] - float(bounds.get('y', 0.0))
        if (abs(dx) > BOUNDS_TOLERANCE_PT) or (abs(dy) > BOUNDS_TOLERANCE_PT):
            cmds.append(('object.move', {'ids': [node.id], 'dx': dx, 'dy': dy}))
        placed[letter] = target
    ## END for letter, spec in FIG4_LETTER_SPECS.items()...
    cmds.append(('file.saveCopy', {'path': str(dest)}))
    client.run(input=master, commands=cmds)
    return {'created': created, 'placed': placed}


def verify_fig4_letters(client: VectorCraftClient, path: Path) -> Dict[str, Any]:
    """Check that Figure 4 panel letters a/b/c/d are present, visible, and at the saved bounds."""
    problems: List[str] = []
    letters_out: Dict[str, Any] = {}
    try:
        letters = inspect_fig4_letters(client, path)
    except ValueError as e:
        return {'ok': False, 'problems': [str(e)], 'letters': letters_out}
    q = query_document(client, path, [SLOT_PREFIX, FIG4_LETTER_LAYER, FIG4_SUMMARY_LETTER_LAYER])
    summary = q.named(f'{SLOT_PREFIX}{FIG4_ALL_SUMMARY_SLOT}')
    summary_bounds = summary[0].bounds if (len(summary) == 1 and effective_visible(summary[0], q.nodes)) else None
    for letter, spec in FIG4_LETTER_SPECS.items():
        node = letters.get(letter)
        if node is None:
            problems.append(f"[fig4] missing panel letter '{letter}'")
            continue
        target = fig4_letter_target_bounds(letter, summary_bounds)
        bounds = node.bounds or {}
        letters_out[letter] = {'id': node.id, 'bounds': bounds, 'target': target, 'visible': node.visible}
        if not node.visible:
            problems.append(f"[fig4] panel letter '{letter}' is hidden")
        layer_nodes = q.named(str(spec['layer']), 'Layer') or q.named(str(spec['layer']))
        if (not layer_nodes) or (node.ancestors[0] != layer_nodes[0].id):
            problems.append(f"[fig4] panel letter '{letter}' is not on '{spec['layer']}'")
        dx = float(bounds.get('x', 0.0)) - target['x']
        dy = float(bounds.get('y', 0.0)) - target['y']
        if (abs(dx) > BOUNDS_TOLERANCE_PT) or (abs(dy) > BOUNDS_TOLERANCE_PT):
            problems.append(f"[fig4] panel letter '{letter}' bounds moved {{'x': {round(dx, 3)}, 'y': {round(dy, 3)}}}")
    ## END for letter, spec in FIG4_LETTER_SPECS.items()...
    return {'ok': not problems, 'problems': problems, 'letters': letters_out}


def pick_fig4_overlay_source(query: DocQuery, overlay: OverlaySpec) -> DocNode:
    """Choose the in-master arrow art nearest the saved overlay centre, preferring the same side of the scatter."""
    sources = query.named(overlay.source_name, 'Group')
    if not sources:
        raise ValueError(f"[fig4] no '{overlay.source_name}' art to duplicate for overlay '{overlay.name}'")
    overlay_cx = overlay.x + (overlay.width / 2.0)
    overlay_cy = overlay.y + (overlay.height / 2.0)

    def _subfn_source_score(node: DocNode) -> Tuple[float, float]:
        bounds = node.bounds or {}
        cx = float(bounds.get('x', 0.0)) + (float(bounds.get('width', 0.0)) / 2.0)
        cy = float(bounds.get('y', 0.0)) + (float(bounds.get('height', 0.0)) / 2.0)
        return (abs(cy - overlay_cy), abs(cx - overlay_cx))

    return min(sources, key=_subfn_source_score)


def apply_fig4_overlays(client: VectorCraftClient, master: Path, dest: Path, overlays: Sequence[OverlaySpec]) -> Dict[str, Any]:
    """Ensure each Figure 4 helper-arrow overlay exists on its printable layer at the saved bounds."""
    if not overlays:
        if Path(master) != Path(dest):
            shutil.copy2(master, dest)
        return {'created': [], 'placed': []}
    needles: List[Needle] = [FIG4_OVERLAY_SOURCE_NAME]
    for overlay in overlays:
        needles.extend([overlay.name, overlay.layer, overlay.source_name])
    ## END for overlay in overlays...
    q = query_document(client, master, needles)
    created: List[str] = []
    for overlay in overlays:
        named = q.named(overlay.name)
        if len(named) > 1:
            raise ValueError(f"[fig4] {len(named)} objects named '{overlay.name}'")
        if len(named) == 1:
            continue
        layers = q.named(overlay.layer, 'Layer') or q.named(overlay.layer)
        if len(layers) != 1:
            raise ValueError(f"[fig4] expected 1 '{overlay.layer}' layer, found {len(layers)}")
        if overlay.file is not None:
            if not overlay.file.is_file():
                raise FileNotFoundError(f"[fig4] overlay art '{overlay.file.as_posix()}' is missing")
            placed_art = _cmd_results(client.run(input=master, commands=[('file.place', {'path': str(overlay.file), 'link': False}),
                                                                        ('file.saveCopy', {'path': str(dest)})]))[0] or {}
            new_ids = list(placed_art.get('ids') or [])
        else:
            source = pick_fig4_overlay_source(q, overlay)
            copied = _cmd_results(client.run(input=master, commands=[('layer.move', {'ids': [source.id], 'target': layers[0].id, 'place': 'inside', 'copy': True}),
                                                                    ('file.saveCopy', {'path': str(dest)})]))[0] or {}
            new_ids = list(copied.get('ids') or [])
        if len(new_ids) != 1:
            raise RuntimeError(f"[fig4] could not create overlay '{overlay.name}': ids {new_ids}")
        q = query_document(client, dest, needles)
        extras = [n.id for n in q.named(overlay.name) if n.id not in new_ids]
        rename_cmds: List[Any] = []
        if extras:
            rename_cmds.append(('object.setProps', {'ids': extras, 'name': f'{overlay.name}_art'}))
        rename_cmds.extend([('object.setProps', {'ids': new_ids, 'name': overlay.name, 'visible': True}),
                            ('layer.move', {'ids': new_ids, 'target': layers[0].id, 'place': 'inside'}),
                            ('file.saveCopy', {'path': str(dest)})])
        client.run(input=dest, commands=rename_cmds)
        master = dest
        q = query_document(client, master, needles)
        created.append(overlay.name)
    ## END for overlay in overlays...

    cmds: List[Any] = []
    placed: List[str] = []
    for overlay in overlays:
        named = q.named(overlay.name)
        if len(named) != 1:
            raise ValueError(f"[fig4] expected 1 overlay '{overlay.name}', found {len(named)}")
        layers = q.named(overlay.layer, 'Layer') or q.named(overlay.layer)
        if len(layers) != 1:
            raise ValueError(f"[fig4] expected 1 '{overlay.layer}' layer, found {len(layers)}")
        node = named[0]
        bounds = node.bounds or {}
        if not overlay_on_layer(node, q, overlay.layer):
            cmds.append(('layer.move', {'ids': [node.id], 'target': layers[0].id, 'place': 'inside'}))
        cmds.append(('object.setProps', {'ids': [node.id], 'visible': True, 'locked': False}))
        ## 180° groups keep their unrotated origin, so object.setBounds shifts them by width/height. Move by the visual bounds instead.
        dx = overlay.x - float(bounds.get('x', 0.0))
        dy = overlay.y - float(bounds.get('y', 0.0))
        if (abs(dx) > BOUNDS_TOLERANCE_PT) or (abs(dy) > BOUNDS_TOLERANCE_PT):
            cmds.append(('object.move', {'ids': [node.id], 'dx': dx, 'dy': dy}))
        placed.append(overlay.name)
    ## END for overlay in overlays...
    cmds.append(('file.saveCopy', {'path': str(dest)}))
    client.run(input=master, commands=cmds)
    return {'created': created, 'placed': placed}


def verify_fig4_overlays(client: VectorCraftClient, path: Path, fig: FigureSpec) -> Dict[str, Any]:
    """Check that each Figure 4 helper-arrow overlay is one visible group on its layer at the saved bounds."""
    problems: List[str] = []
    overlays: Dict[str, Any] = {}
    if not fig.overlays:
        return {'ok': True, 'problems': problems, 'overlays': overlays}
    q = query_document(client, path, fig4_layout_needles(fig))
    for overlay in fig.overlays:
        named = q.named(overlay.name)
        overlays[overlay.name] = {'count': len(named)}
        if len(named) != 1:
            problems.append(f"[fig4] overlay '{overlay.name}': {len(named)} objects")
            continue
        node = named[0]
        overlays[overlay.name] = {'id': node.id, 'kind': node.kind, 'bounds': node.bounds, 'visible': effective_visible(node, q.nodes),
                                  'on_layer': overlay_on_layer(node, q, overlay.layer)}
        if node.kind != 'Group':
            problems.append(f"[fig4] overlay '{overlay.name}' is a {node.kind!r}, not a Group")
        if not effective_visible(node, q.nodes):
            problems.append(f"[fig4] overlay '{overlay.name}' is hidden")
        if not overlay_on_layer(node, q, overlay.layer):
            problems.append(f"[fig4] overlay '{overlay.name}' is not on '{overlay.layer}'")
        delta = overlay_bounds_delta(node, overlay)
        if any(abs(v) > BOUNDS_TOLERANCE_PT for v in delta.values()):
            problems.append(f"[fig4] overlay '{overlay.name}' bounds moved { {k: round(v, 3) for k, v in delta.items()} }")
    ## END for overlay in fig.overlays...
    return {'ok': not problems, 'problems': problems, 'overlays': overlays}


def apply_figs8_layout(client: VectorCraftClient, master: Path, dest: Path, *, figures_config_dict: Optional[Mapping[str, Any]] = None,
                      layout_fig: Optional[FigureSpec] = None) -> Dict[str, Any]:
    """Show the Figure S8 scatter slots named by overlay_filter_panels and hide the rest."""
    q = query_document(client, master, [SLOT_PREFIX])
    inactive = set(figs8_inactive_slot_names(figures_config_dict, layout_fig=layout_fig))
    cmds: List[Any] = []
    for slot_name in FIGS8_SCATTER_SLOT_BY_PANEL.values():
        named = q.named(f'{SLOT_PREFIX}{slot_name}')
        if len(named) != 1:
            continue
        cmds.append(('object.setProps', {'ids': [named[0].id], 'visible': slot_name not in inactive}))
    ## END for slot_name in FIGS8_SCATTER_SLOT_BY_PANEL.values()...
    cmds.append(('artboard.fitToArt', {'index': 0}))
    cmds.append(('file.saveCopy', {'path': str(dest)}))
    client.run(input=master, commands=cmds)
    return {'inactive_scatter_slots': sorted(inactive)}


def apply_fig4_layout(client: VectorCraftClient, master: Path, dest: Path, *, folder: Path, separate_laps_pbes_figures: bool, pdfs: Mapping[str, Path],
                    overlays: Sequence[OverlaySpec] = ()) -> Dict[str, Any]:
    """Show the active Figure 4 summary slots, hide the inactive ones, place helper-arrow overlays, and fit the artboard."""
    def _subfn_node_right(node: DocNode) -> float:
        bounds = node.bounds or {}
        return float(bounds.get('x', 0.0)) + float(bounds.get('width', 0.0))


    q = query_document(client, master, [SLOT_PREFIX])
    cmds: List[Any] = []
    created_all = False
    scatter_nodes = []
    for slot_name in FIG4_SCATTER_SLOTS:
        named = q.named(f'{SLOT_PREFIX}{slot_name}')
        if len(named) != 1:
            raise ValueError(f"[fig4] missing scatter slot 'slot:{slot_name}'")
        scatter_nodes.append(named[0])
    ## END for slot_name in FIG4_SCATTER_SLOTS...

    split_ids = []
    for slot_name in FIG4_SPLIT_SUMMARY_SLOTS:
        named = q.named(f'{SLOT_PREFIX}{slot_name}')
        if len(named) != 1:
            raise ValueError(f"[fig4] missing split summary slot 'slot:{slot_name}'")
        split_ids.append(named[0].id)
    ## END for slot_name in FIG4_SPLIT_SUMMARY_SLOTS...

    all_named = q.named(f'{SLOT_PREFIX}{FIG4_ALL_SUMMARY_SLOT}')
    if (not separate_laps_pbes_figures) and (len(all_named) == 0):
        all_pdf = pdfs['Figure 4_SummaryStats_all_perTimeBin']
        box = panel_box(client, all_pdf)
        scatter_right = max(_subfn_node_right(n) for n in scatter_nodes)
        scatter_top = min(float((n.bounds or {}).get('y', 0.0)) for n in scatter_nodes)
        scatter_bottom = max(float((n.bounds or {}).get('y', 0.0)) + float((n.bounds or {}).get('height', 0.0)) for n in scatter_nodes)
        panel_w, panel_h = float(box.page_w), float(box.page_h)
        x = scatter_right + FIG4_LAYOUT_GAP_PT
        y = scatter_top + max(((scatter_bottom - scatter_top) - panel_h) / 2.0, 0.0)
        cmds.append(('file.place', {'path': str(all_pdf), 'link': True, 'rect': [x, y, panel_w, panel_h], 'crop': 'crop', 'showImportOptions': False}))
        created_all = True
    elif len(all_named) > 1:
        raise ValueError(f"[fig4] {len(all_named)} objects named 'slot:{FIG4_ALL_SUMMARY_SLOT}'")

    if cmds:
        placed = client.run(input=master, commands=cmds + [('file.saveCopy', {'path': str(dest)})])
        placed_ids = _cmd_results(placed)[0].get('ids') or []
        if not placed_ids:
            raise RuntimeError('[fig4] file.place did not create slot:F4_all_summary')
        master = dest
        q = query_document(client, master, [SLOT_PREFIX])
        all_named = q.named(f'{SLOT_PREFIX}{FIG4_ALL_SUMMARY_SLOT}')
        if len(all_named) != 1:
            client.run(input=master, commands=[('object.setProps', {'ids': placed_ids, 'name': f'{SLOT_PREFIX}{FIG4_ALL_SUMMARY_SLOT}'}), ('file.saveCopy', {'path': str(dest)})])
            q = query_document(client, dest, [SLOT_PREFIX])
            all_named = q.named(f'{SLOT_PREFIX}{FIG4_ALL_SUMMARY_SLOT}')
        master = dest

    cmds = []
    if created_all and all_named:
        cmds.append(('object.setProps', {'ids': [all_named[0].id], 'name': f'{SLOT_PREFIX}{FIG4_ALL_SUMMARY_SLOT}', 'visible': True}))
        cmds.append(('links.placementOptions', {'ids': [all_named[0].id], **TOP_LEFT_100}))
    cmds.append(('object.setProps', {'ids': split_ids, 'visible': bool(separate_laps_pbes_figures)}))
    if all_named:
        cmds.append(('object.setProps', {'ids': [all_named[0].id], 'visible': (not separate_laps_pbes_figures)}))
        if not separate_laps_pbes_figures:
            all_pdf = pdfs['Figure 4_SummaryStats_all_perTimeBin']
            box = panel_box(client, all_pdf)
            scatter_right = max(_subfn_node_right(n) for n in scatter_nodes)
            scatter_top = min(float((n.bounds or {}).get('y', 0.0)) for n in scatter_nodes)
            scatter_bottom = max(float((n.bounds or {}).get('y', 0.0)) + float((n.bounds or {}).get('height', 0.0)) for n in scatter_nodes)
            panel_w, panel_h = float(box.page_w), float(box.page_h)
            x = scatter_right + FIG4_LAYOUT_GAP_PT
            y = scatter_top + max(((scatter_bottom - scatter_top) - panel_h) / 2.0, 0.0)
            cmds.append(('select.set', {'ids': [all_named[0].id]}))
            cmds.append(('object.setBounds', {'x': x, 'y': y, 'width': panel_w, 'height': panel_h, 'reference': 0}))
            cmds.append(('links.placementOptions', {'ids': [all_named[0].id], **TOP_LEFT_100}))
    cmds.append(('file.saveCopy', {'path': str(dest)}))
    client.run(input=master, commands=cmds)
    overlay_summary = apply_fig4_overlays(client, dest, dest, overlays)
    letter_summary = apply_fig4_letters(client, dest, dest)
    client.run(input=dest, commands=[('artboard.fitToArt', {'index': 0}), ('file.saveCopy', {'path': str(dest)})])
    return {'created_all_summary': created_all, 'separate_laps_pbes_figures': separate_laps_pbes_figures, 'overlays': overlay_summary, 'letters': letter_summary}


def fig2_layout_needles() -> List[Needle]:
    return [SLOT_PREFIX, FIG2_MAIN_LAYER, *FIG2_NOTEBOOK_PANEL_NAMES, *FIG2_RESTYLED_LAYER_NAMES, *FIG2_RESTYLED_TITLE_NAMES, 'Titles']


def fig2_title_letters(client: VectorCraftClient, master: Path) -> Dict[str, DocNode]:
    """Panel letters ``a`` and ``b`` live as Type objects on the Titles layer."""
    q = query_document(client, master, ['Titles'])
    titles = q.named('Titles')
    if not titles:
        raise ValueError("[fig2] missing Titles layer")
    inspected = _cmd_results(client.run(input=master, commands=[('document.inspect', {'ids': [titles[0].id], 'depth': 1, 'childLimit': 100000})]))[0] or {}
    title_info = next((n for n in (inspected.get('nodes') or []) if n.get('id') == titles[0].id), {})
    letters: Dict[str, DocNode] = {}
    child_ids = [ch.get('id') for ch in (title_info.get('children') or []) if ch.get('id') is not None]
    if child_ids:
        child_info = _cmd_results(client.run(input=master, commands=[('document.inspect', {'ids': child_ids, 'depth': 0})]))[0] or {}
        for node in child_info.get('nodes') or []:
            name = str(node.get('name') or '')
            if name in ('a', 'b') and kind_label(node.get('kind')).lower() == 'type':
                letters[name] = DocNode(id=node['id'], name=name, kind='Type', visible=bool(node.get('visible', True)), locked=bool(node.get('locked', False)),
                                        bounds=bounds_xywh(node.get('bounds')))
        ## END for node in child_info.get('nodes')...
    if ('a' not in letters) or ('b' not in letters):
        raise ValueError(f"[fig2] expected panel letters a and b on Titles, found {sorted(letters)}")
    return letters


def prepare_fig2_notebook_panels(client: VectorCraftClient, master: Path, dest: Path) -> Dict[str, Any]:
    """Unhide the notebook Fig2a/Fig2b panels so ``migrate`` can replace them, and hide leftover MAIN labels."""
    q = query_document(client, master, fig2_layout_needles())
    cmds: List[Any] = []
    main_nodes = q.named(FIG2_MAIN_LAYER, 'Layer') or q.named(FIG2_MAIN_LAYER)
    if len(main_nodes) != 1:
        raise ValueError(f"[fig2] expected 1 '{FIG2_MAIN_LAYER}' layer, found {len(main_nodes)}")
    cmds.append(('object.setProps', {'ids': [main_nodes[0].id], 'visible': True}))
    shown = []
    keep_names = set(FIG2_NOTEBOOK_PANEL_NAMES) | {f'{SLOT_PREFIX}{name}' for name in FIG2_SLOT_NAMES}
    for panel_name in FIG2_NOTEBOOK_PANEL_NAMES:
        named = q.named(panel_name)
        if named:
            cmds.append(('object.setProps', {'ids': [n.id for n in named], 'visible': True}))
            shown.append(panel_name)
    ## END for panel_name in FIG2_NOTEBOOK_PANEL_NAMES...
    inspected = _cmd_results(client.run(input=master, commands=[('document.inspect', {'ids': [main_nodes[0].id], 'depth': 1, 'childLimit': 100000})]))[0] or {}
    main_info = next((n for n in (inspected.get('nodes') or []) if n.get('id') == main_nodes[0].id), {})
    leftover_ids = [ch.get('id') for ch in (main_info.get('children') or []) if str(ch.get('name') or '') not in keep_names]
    leftover_ids = [nid for nid in leftover_ids if nid is not None]
    if leftover_ids:
        cmds.append(('object.setProps', {'ids': leftover_ids, 'visible': False}))
    cmds.append(('file.saveCopy', {'path': str(dest)}))
    client.run(input=master, commands=cmds)
    return {'shown_notebook_panels': shown, 'hidden_main_leftovers': len(leftover_ids)}


def apply_fig2_layout(client: VectorCraftClient, master: Path, dest: Path) -> Dict[str, Any]:
    """Place both Figure 2 slots at 100% native size, equal and filling the area beside a)/b)."""
    q = query_document(client, master, fig2_layout_needles())
    cmds: List[Any] = []
    main_nodes = q.named(FIG2_MAIN_LAYER, 'Layer') or q.named(FIG2_MAIN_LAYER)
    if len(main_nodes) == 1:
        cmds.append(('object.setProps', {'ids': [main_nodes[0].id], 'visible': True}))
    slot_nodes = []
    page_sizes = []
    for slot_name in FIG2_SLOT_NAMES:
        named = q.named(f'{SLOT_PREFIX}{slot_name}')
        if len(named) != 1:
            raise ValueError(f"[fig2] missing slot 'slot:{slot_name}'")
        slot_nodes.append(named[0])
        link = q.link_of(named[0].id) or {}
        pdf = Path(str(link.get('path') or ''))
        if not pdf.is_file():
            raise ValueError(f"[fig2] slot 'slot:{slot_name}' has no readable link")
        page_sizes.append(panel_box(client, pdf))
    ## END for slot_name in FIG2_SLOT_NAMES...
    cmds.append(('object.setProps', {'ids': [n.id for n in slot_nodes], 'visible': True}))
    hidden_layers = []
    for layer_name in FIG2_RESTYLED_LAYER_NAMES:
        named = q.named(layer_name)
        if named:
            cmds.append(('object.setProps', {'ids': [n.id for n in named], 'visible': False}))
            hidden_layers.append(layer_name)
    ## END for layer_name in FIG2_RESTYLED_LAYER_NAMES...
    hidden_titles = []
    for title_name in FIG2_RESTYLED_TITLE_NAMES:
        named = q.named(title_name)
        if named:
            cmds.append(('object.setProps', {'ids': [n.id for n in named], 'visible': False}))
            hidden_titles.append(title_name)
    ## END for title_name in FIG2_RESTYLED_TITLE_NAMES...

    letters = fig2_title_letters(client, master)
    letter_w = max(float((letters[k].bounds or {}).get('width', 0.0)) for k in ('a', 'b'))
    letter_h = max(float((letters[k].bounds or {}).get('height', 0.0)) for k in ('a', 'b'))
    page_w = max(box.page_w for box in page_sizes)
    page_h = max(box.page_h for box in page_sizes)
    a_x = FIG2_LAYOUT_MARGIN_PT
    slot_a_x = a_x + letter_w + FIG2_LAYOUT_GAP_PT
    b_x = slot_a_x + page_w + FIG2_LAYOUT_GAP_PT
    slot_b_x = b_x + letter_w + FIG2_LAYOUT_GAP_PT
    needed_w = slot_b_x + page_w + FIG2_LAYOUT_MARGIN_PT
    art_w = max(FIG2_ARTBOARD_WIDTH_PT, needed_w)
    if art_w > needed_w:
        extra = (art_w - needed_w) / 2.0
        slot_a_x += extra
        b_x += extra
        slot_b_x += extra
    letter_bottom = FIG2_LAYOUT_MARGIN_PT + letter_h
    slot_x = {'F2a': slot_a_x, 'F2b': slot_b_x}
    slot_w, slot_h = page_w, page_h
    ## Pull each panel up so its title/art sits just under the letter; the empty SVG page top can sit above the artboard.
    slot_y = {slot_name: (letter_bottom + FIG2_TITLE_GAP_PT - box.art_y) for slot_name, box in zip(FIG2_SLOT_NAMES, page_sizes)}
    art_bottom = max(slot_y[slot_name] + box.art_y + box.art_h for slot_name, box in zip(FIG2_SLOT_NAMES, page_sizes))
    art_h = art_bottom + FIG2_LAYOUT_MARGIN_PT

    cmds.append(('object.setProps', {'ids': [letters['a'].id], 'visible': True}))
    cmds.append(('object.setProps', {'ids': [letters['b'].id], 'visible': True}))
    cmds.append(('select.set', {'ids': [letters['a'].id]}))
    cmds.append(('object.setBounds', {'x': a_x, 'y': FIG2_LAYOUT_MARGIN_PT, 'width': letter_w, 'height': letter_h, 'reference': 0}))
    cmds.append(('select.set', {'ids': [letters['b'].id]}))
    cmds.append(('object.setBounds', {'x': b_x, 'y': FIG2_LAYOUT_MARGIN_PT, 'width': letter_w, 'height': letter_h, 'reference': 0}))
    for slot_name, node, box in zip(FIG2_SLOT_NAMES, slot_nodes, page_sizes):
        cmds.append(('select.set', {'ids': [node.id]}))
        cmds.append(('object.setBounds', {'x': slot_x[slot_name], 'y': slot_y[slot_name], 'width': slot_w, 'height': slot_h, 'reference': 0}))
        cmds.append(('links.placementOptions', {'ids': [node.id], **TOP_LEFT_100}))
    ## END for slot_name, node, box in zip(...)
    cmds.append(('artboard.setProps', {'index': 0, 'width': art_w, 'height': art_h}))
    cmds.append(('file.saveCopy', {'path': str(dest)}))
    client.run(input=master, commands=cmds)
    return {'hidden_restyled_layers': hidden_layers, 'hidden_restyled_titles': hidden_titles, 'slot_size': [slot_w, slot_h], 'slot_y': slot_y,
            'artboard': [art_w, art_h], 'native_page': [page_w, page_h]}


def fig2_layout_needs_update(query: DocQuery) -> bool:
    """Whether Artboard 2 still shows the restyled overlays or hides the linked notebook slots."""
    for slot_name in FIG2_SLOT_NAMES:
        named = query.named(f'{SLOT_PREFIX}{slot_name}')
        if len(named) != 1 or (not effective_visible(named[0], query.nodes)):
            return True
    ## END for slot_name in FIG2_SLOT_NAMES...
    for layer_name in FIG2_RESTYLED_LAYER_NAMES:
        if any(effective_visible(n, query.nodes) for n in query.named(layer_name)):
            return True
    ## END for layer_name in FIG2_RESTYLED_LAYER_NAMES...
    for title_name in FIG2_RESTYLED_TITLE_NAMES:
        if any(effective_visible(n, query.nodes) for n in query.named(title_name)):
            return True
    ## END for title_name in FIG2_RESTYLED_TITLE_NAMES...
    slot_sizes = []
    for slot_name in FIG2_SLOT_NAMES:
        named = query.named(f'{SLOT_PREFIX}{slot_name}')
        bounds = named[0].bounds or {}
        slot_sizes.append((float(bounds.get('width', 0.0)), float(bounds.get('height', 0.0))))
        link = query.link_of(named[0].id) or {}
        page_w = float(link.get('pageWidth') or 0.0)
        if page_w > 0 and abs(float(bounds.get('width', 0.0)) / page_w - 1.0) > FIG2_SCALE_TOLERANCE:
            return True
    ## END for slot_name in FIG2_SLOT_NAMES...
    if len(slot_sizes) == 2 and (abs(slot_sizes[0][0] - slot_sizes[1][0]) > BOUNDS_TOLERANCE_PT or abs(slot_sizes[0][1] - slot_sizes[1][1]) > BOUNDS_TOLERANCE_PT):
        return True
    ## The matplotlib page has empty space above the title; a slot whose top sits on the letter row still shows that gap.
    for slot_name in FIG2_SLOT_NAMES:
        named = query.named(f'{SLOT_PREFIX}{slot_name}')
        if float((named[0].bounds or {}).get('y', 0.0)) >= FIG2_LAYOUT_MARGIN_PT:
            return True
    ## END for slot_name in FIG2_SLOT_NAMES...
    return False


def apply_fig5_layout(client: VectorCraftClient, master: Path, dest: Path, fig: Optional[FigureSpec] = None) -> Dict[str, Any]:
    """Place the Figure 5 mosaic and legends at 100% native size, put ``fig``'s labels back around them, and grow the artboard to fit."""
    q = query_document(client, master, [SLOT_PREFIX])
    slot_nodes = {}
    page_sizes = {}
    for slot_name in (FIG5_LEGEND_SLOT, FIG5_ENDCAP_SLOT, FIG5_MOSAIC_SLOT):
        named = q.named(f'{SLOT_PREFIX}{slot_name}')
        if len(named) != 1:
            raise ValueError(f"[fig5] missing slot 'slot:{slot_name}'")
        slot_nodes[slot_name] = named[0]
        link = q.link_of(named[0].id) or {}
        pdf = Path(str(link.get('path') or ''))
        if not pdf.is_file():
            raise ValueError(f"[fig5] slot 'slot:{slot_name}' has no readable link")
        page_sizes[slot_name] = panel_box(client, pdf)
    ## END for slot_name in ...
    legend = page_sizes[FIG5_LEGEND_SLOT]
    endcap = page_sizes[FIG5_ENDCAP_SLOT]
    mosaic = page_sizes[FIG5_MOSAIC_SLOT]
    legend_h = max(legend.page_h, endcap.page_h)
    mosaic_x = max((FIG5_ARTBOARD_WIDTH_PT - mosaic.page_w) / 2.0, FIG5_LAYOUT_MARGIN_PT)
    mosaic_y = FIG5_LAYOUT_MARGIN_PT + legend_h + FIG5_LAYOUT_GAP_PT
    legend_x = FIG5_LAYOUT_MARGIN_PT + 80.0
    endcap_x = FIG5_ARTBOARD_WIDTH_PT - FIG5_LAYOUT_MARGIN_PT - endcap.page_w
    art_w = max(FIG5_ARTBOARD_WIDTH_PT, mosaic_x + mosaic.page_w + FIG5_LAYOUT_MARGIN_PT)
    art_h = mosaic_y + mosaic.page_h + FIG5_LAYOUT_MARGIN_PT
    cmds: List[Any] = [
        ('object.setProps', {'ids': [slot_nodes[name].id for name in slot_nodes], 'visible': True}),
        ('select.set', {'ids': [slot_nodes[FIG5_LEGEND_SLOT].id]}),
        ('object.setBounds', {'x': legend_x, 'y': FIG5_LAYOUT_MARGIN_PT, 'width': legend.page_w, 'height': legend.page_h, 'reference': 0}),
        ('links.placementOptions', {'ids': [slot_nodes[FIG5_LEGEND_SLOT].id], **TOP_LEFT_100}),
        ('select.set', {'ids': [slot_nodes[FIG5_ENDCAP_SLOT].id]}),
        ('object.setBounds', {'x': endcap_x, 'y': FIG5_LAYOUT_MARGIN_PT, 'width': endcap.page_w, 'height': endcap.page_h, 'reference': 0}),
        ('links.placementOptions', {'ids': [slot_nodes[FIG5_ENDCAP_SLOT].id], **TOP_LEFT_100}),
        ('select.set', {'ids': [slot_nodes[FIG5_MOSAIC_SLOT].id]}),
        ('object.setBounds', {'x': mosaic_x, 'y': mosaic_y, 'width': mosaic.page_w, 'height': mosaic.page_h, 'reference': 0}),
        ('links.placementOptions', {'ids': [slot_nodes[FIG5_MOSAIC_SLOT].id], **TOP_LEFT_100}),
        ('artboard.setProps', {'index': 0, 'width': art_w, 'height': art_h}),
        ('file.saveCopy', {'path': str(dest)}),
    ]
    client.run(input=master, commands=cmds)
    label_summary: Dict[str, Any] = {}
    if (fig is not None) and fig.labels:
        label_summary = apply_labels(client, dest, dest, fig)  ## after the slots: labels are positioned against the mosaic
        label_h = float(label_summary['bottom']) + FIG5_LAYOUT_MARGIN_PT
        if label_h > art_h:
            art_h = label_h
            client.run(input=dest, commands=[('artboard.setProps', {'index': 0, 'width': art_w, 'height': art_h}), ('file.saveCopy', {'path': str(dest)})])
    return {'labels': label_summary, 'artboard': [art_w, art_h], 'mosaic': [mosaic.page_w, mosaic.page_h], 'legend': [legend.page_w, legend.page_h], 'endcap': [endcap.page_w, endcap.page_h]}


def fig5_layout_needs_update(query: DocQuery) -> bool:
    """Whether Artboard 5 still scales the linked Figure 5 panels below native size."""
    for slot_name in (FIG5_LEGEND_SLOT, FIG5_ENDCAP_SLOT, FIG5_MOSAIC_SLOT):
        named = query.named(f'{SLOT_PREFIX}{slot_name}')
        if len(named) != 1 or (not effective_visible(named[0], query.nodes)):
            return True
        bounds = named[0].bounds or {}
        link = query.link_of(named[0].id) or {}
        page_w = float(link.get('pageWidth') or 0.0)
        if page_w > 0 and abs(float(bounds.get('width', 0.0)) / page_w - 1.0) > FIG5_SCALE_TOLERANCE:
            return True
    ## END for slot_name in ...
    return False


def update(client: VectorCraftClient, manifest: Manifest, fig: FigureSpec, *, date: Optional[str] = None, dry_run: bool = False, rebuild_pdfs: bool = False,
           settle_seconds: float = 0.0, separate_laps_pbes_figures: bool = False, figures_config_dict: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Relink every slot of ``fig`` to the chosen dated inputs folder, verify, back up, swap, report.

    A figure whose slots already link those very files, all current, is left untouched (``result: up-to-date``).
    Figure 4, Figure 5, and Figure S8 also switch layout from ``figures_config_dict``. Figure 2 shows the notebook slots and hides the restyled overlays.
    """
    assert fig.relinked, f'[{fig.key}] is ' + (f'on hold: {fig.hold}' if fig.hold else 'static: nothing to update')
    separate_laps_pbes_figures = layout_separate_laps_pbes_figures(fig, figures_config_dict=figures_config_dict, separate_laps_pbes_figures=separate_laps_pbes_figures)
    layout_fig = layout_figure(fig, figures_config_dict=figures_config_dict, separate_laps_pbes_figures=separate_laps_pbes_figures)
    master = fig.master_file
    missing_s8_scatters: List[str] = []
    if (fig.key == FIGS8_KEY) and date and fig.inputs:
        layout_fig, missing_s8_scatters = drop_missing_figs8_scatter_slots(layout_fig, fig.inputs.joinpath(date))
    choice = select_inputs(layout_fig, date, settle_seconds=settle_seconds)
    folder = choice.folder
    assert_inside(folder, manifest.inputs_root, f'[{fig.key}] inputs folder')
    if (fig.key == FIGS8_KEY) and (not missing_s8_scatters):
        layout_fig, missing_s8_scatters = drop_missing_figs8_scatter_slots(layout_fig, folder)
    q = query_document(client, master, fig4_layout_needles(layout_fig) if fig.key == FIG4_KEY else [SLOT_PREFIX])
    slot_ids: Dict[str, Any] = {}
    problems: List[str] = []
    for slot in layout_fig.slots:
        named = q.named(slot.object_name)
        if (fig.key == FIG4_KEY) and (slot.name == FIG4_ALL_SUMMARY_SLOT) and (len(named) == 0):
            continue
        if len(named) != 1:
            problems.append(f"{slot.object_name!r}: {len(named)} objects (run `migrate` first?)")
        else:
            slot_ids[slot.name] = named[0].id
    ## END for slot in layout_fig.slots...
    if problems:
        raise ValueError(f"[{fig.key}] master '{master.as_posix()}' is not ready: {problems}")
    ## Never step back automatically: when the newest usable folder is older than what the slots already show (e.g. today's
    ## folder is still being written), keep the master as it is. `--date` relinks to an older folder on purpose.
    linked_dates = [d for d in (linked_input_date(fig, (q.link_of(nid) or {}).get('path')) for nid in slot_ids.values()) if d]
    keep_newer_links = date is None and linked_dates and folder.name < max(linked_dates)
    overlays_need_update = (fig.key == FIG4_KEY) and fig4_overlay_needs_update(q, layout_fig.overlays)
    letters_need_update = (fig.key == FIG4_KEY) and fig4_letters_need_update(client, master)
    stale_export_links = [row for row in q.links if row.get('linked') and row.get('path') and (not path_inside(row.get('path'), manifest.inputs_root))]
    labels_need_update = bool(layout_fig.labels) and (not verify_labels(client, master, layout_fig)['ok'])
    if keep_newer_links and (not overlays_need_update) and (not letters_need_update) and (not stale_export_links) and (not labels_need_update):
        return {'figure': fig.key, 'tree': manifest.tree, 'master': master.as_posix(), 'inputs': folder.as_posix(), 'result': 'kept',
                'input_warnings': choice.warnings + [f"slots already link inputs from {max(linked_dates)}, newer than the newest usable folder {folder.name}: master left as is"],
                'skipped_newer_inputs': [f'{n}: {w}' for n, w in choice.skipped]}
    if keep_newer_links:
        folder = Path(fig.inputs).joinpath(max(linked_dates))
    pdf_actions = {s.file: ensure_panel_pdf(client, folder, s.file, dry_run=dry_run, rebuild=rebuild_pdfs) for s in layout_fig.slots}
    pdfs = {stem: p for stem, (p, _a) in pdf_actions.items()}
    leftover_relink: Dict[Any, Path] = {}
    leftover_names: Dict[Any, str] = {}
    if fig.inputs:
        active_slot_names = {s.name for s in layout_fig.slots}
        claimed_ids = set(slot_ids.values())
        for slot in fig.slots:
            if slot.name in active_slot_names:
                continue
            named = q.named(slot.object_name)
            if len(named) != 1:
                continue
            src_folder = newest_folder_with_panel(fig.inputs, slot.file, prefer=folder)
            if src_folder is None:
                continue
            pdf_path, action = ensure_panel_pdf(client, src_folder, slot.file, dry_run=dry_run, rebuild=rebuild_pdfs)
            leftover_relink[named[0].id] = pdf_path
            leftover_names[named[0].id] = slot.name
            claimed_ids.add(named[0].id)
            pdf_actions[f'inactive:{slot.file}'] = (pdf_path, action)
        ## END for slot in fig.slots...
        for row in q.links:
            nid = row.get('id')
            path = row.get('path')
            if (not row.get('linked')) or (nid in claimed_ids) or (not path) or path_inside(path, manifest.inputs_root):
                continue
            stem = Path(str(path)).stem
            src_folder = newest_folder_with_panel(fig.inputs, stem, prefer=folder)
            if src_folder is None:
                continue
            pdf_path, action = ensure_panel_pdf(client, src_folder, stem, dry_run=dry_run, rebuild=rebuild_pdfs)
            leftover_relink[nid] = pdf_path
            leftover_names[nid] = str(row.get('name') or stem)
            pdf_actions[f'leftover:{stem}'] = (pdf_path, action)
        ## END for row in q.links...

    before_bounds = {name: q.nodes[nid].bounds for name, nid in slot_ids.items()}
    summary: Dict[str, Any] = {'figure': fig.key, 'tree': manifest.tree, 'master': master.as_posix(), 'inputs': folder.as_posix(), 'input_warnings': choice.warnings,
                               'skipped_newer_inputs': [f'{n}: {w}' for n, w in choice.skipped], 'pdfs': {k: a for k, (_p, a) in pdf_actions.items()},
                               'relink': {s.name: pdfs[s.file].as_posix() for s in layout_fig.slots}, 'unslotted_inputs': unslotted_files(folder, layout_fig),
                               'separate_laps_pbes_figures': separate_laps_pbes_figures if fig.key in (FIG4_KEY, FIGS8_KEY) else None,
                               'fig5_export_type': fig5_export_type(fig5_config(figures_config_dict)) if fig.key == FIG5_KEY else None,
                               'summary_slot_file': next((s.file for s in layout_fig.slots if s.name in (FIG4_ALL_SUMMARY_SLOT, FIGS8_SUMMARY_SLOT, 'F4_laps_summary')), None),
                               'inactive_relink': {leftover_names[nid]: path.as_posix() for nid, path in leftover_relink.items()}}
    if missing_s8_scatters:
        summary['input_warnings'] = list(summary['input_warnings']) + [f'S8 scatter panel missing, slot hidden: {stem}' for stem in missing_s8_scatters]
    if dry_run:
        summary['result'] = 'dry-run'
        return summary
    summary['panels'] = {s.name: file_fingerprint(pdfs[s.file]) for s in layout_fig.slots}

    current = all((s.name in slot_ids) and (_norm_path((q.link_of(slot_ids[s.name]) or {}).get('path')) == _norm_path(pdfs[s.file])) and (q.check_status_of(slot_ids[s.name]) == 'ok') for s in layout_fig.slots)
    leftover_current = all((q.check_status_of(nid) == 'ok') and (_norm_path((q.link_of(nid) or {}).get('path')) == _norm_path(path)) for nid, path in leftover_relink.items())
    layout_current = True
    if fig.key == FIG4_KEY:
        layout_current = (not fig4_layout_needs_update(q, separate_laps_pbes_figures, overlays=layout_fig.overlays)) and (not letters_need_update)
    elif (fig.key == FIGS8_KEY) and figures_config_dict:
        inactive = set(figs8_inactive_slot_names(figures_config_dict, layout_fig=layout_fig))
        for slot_name in FIGS8_SCATTER_SLOT_BY_PANEL.values():
            named = q.named(f'{SLOT_PREFIX}{slot_name}')
            if len(named) == 1 and (effective_visible(named[0], q.nodes) == (slot_name in inactive)):
                layout_current = False
        ## END for slot_name in FIGS8_SCATTER_SLOT_BY_PANEL.values()...
    elif fig.key == FIG2_KEY:
        layout_current = not fig2_layout_needs_update(query_document(client, master, fig2_layout_needles()))
    elif fig.key == FIG5_KEY:
        layout_current = not fig5_layout_needs_update(query_document(client, master, [SLOT_PREFIX]))
    layout_current = layout_current and (not labels_need_update)
    if current and leftover_current and layout_current and all(a == 'existing' for _p, a in pdf_actions.values()):
        summary['result'] = 'up-to-date'
        return summary

    tmp = master.parent.joinpath(f'.{master.stem}.updating.pdf')
    layout_tmp: Optional[Path] = master.parent.joinpath(f'.{master.stem}.layout.pdf')
    try:
        relink_slots = [s for s in layout_fig.slots if s.name in slot_ids]
        paths = [{'ids': [slot_ids[s.name]], 'path': str(pdfs[s.file])} for s in relink_slots]
        paths.extend({'ids': [nid], 'path': str(path)} for nid, path in leftover_relink.items())
        options = {name: placement_options_for(before_bounds[name], q.link_of(nid)) for name, nid in slot_ids.items()}
        summary['placement'] = options
        if keep_newer_links:
            shutil.copy2(master, tmp)  ## keep the newer linked panels; only the overlays/letters/labels still need placing
            leftover_paths = [{'ids': [nid], 'path': str(path)} for nid, path in leftover_relink.items()]
            if leftover_paths:
                client.run(input=tmp, commands=[('links.relink', {'paths': leftover_paths, 'scope': 'each'}), ('file.saveCopy', {'path': str(tmp)})])
        else:
            client.run(input=master, commands=[('links.placementOptions', {'ids': [slot_ids[name]], **opts}) for name, opts in options.items()]
                       + ([('links.relink', {'paths': paths, 'scope': 'each'})] if paths else []) + [('file.saveCopy', {'path': str(tmp)})])
        if fig.key == FIG4_KEY:
            summary['layout'] = apply_fig4_layout(client, tmp, layout_tmp, folder=folder, separate_laps_pbes_figures=separate_laps_pbes_figures, pdfs=pdfs,
                                                overlays=layout_fig.overlays)
            replace_with_retry(layout_tmp, tmp)
            layout_tmp = None
        elif (fig.key == FIGS8_KEY) and figures_config_dict:
            summary['layout'] = apply_figs8_layout(client, tmp, layout_tmp, figures_config_dict=figures_config_dict, layout_fig=layout_fig)
            replace_with_retry(layout_tmp, tmp)
            layout_tmp = None
        elif fig.key == FIG2_KEY:
            summary['layout'] = apply_fig2_layout(client, tmp, layout_tmp)
            replace_with_retry(layout_tmp, tmp)
            layout_tmp = None
        elif fig.key == FIG5_KEY:
            summary['layout'] = apply_fig5_layout(client, tmp, layout_tmp, layout_fig)
            replace_with_retry(layout_tmp, tmp)
            layout_tmp = None
        inactive = ()
        if fig.key == FIG4_KEY:
            inactive = fig4_inactive_slot_names(separate_laps_pbes_figures)
        elif fig.key == FIGS8_KEY:
            inactive = figs8_inactive_slot_names(figures_config_dict, layout_fig=layout_fig)
        verification = verify_master(client, tmp, layout_fig, expected_pdfs=pdfs, sandbox=manifest.inputs_root, inactive_slot_names=inactive)
        if fig.key == FIG4_KEY:
            overlay_verification = verify_fig4_overlays(client, tmp, layout_fig)
            letter_verification = verify_fig4_letters(client, tmp)
            verification['overlays'] = overlay_verification['overlays']
            verification['letters'] = letter_verification['letters']
            verification['problems'] = list(verification['problems']) + list(overlay_verification['problems']) + list(letter_verification['problems'])
            verification['ok'] = not verification['problems']
        moved = {}
        for name, info in verification['slots'].items():
            b0, b1 = before_bounds.get(name), info.get('bounds')
            if b0 and b1:
                d = {k: round(b1[k] - b0[k], 3) for k in ('x', 'y', 'width', 'height')}
                if any(abs(v) > BOUNDS_TOLERANCE_PT for v in d.values()):
                    moved[name] = d
        ## END for name, info in ...
        verification['bounds_changed'] = moved  ## a page-size change upstream shows up here; the art is kept at 100%
        summary['verification'] = verification
        if not verification['ok']:
            raise RuntimeError(f"[{fig.key}] updated document failed verification: {verification['problems']}")
        summary['backup'] = backup_master(fig, tag='pre-update').as_posix()
        swap_into_place(tmp, fig)
        summary['output'] = master.as_posix()
        summary['result'] = 'updated'
        conflicts = conflicted_copies(master)
        if conflicts:
            summary['dropbox_conflicts'] = conflicts
        summary['report'] = write_report(client, _report_dir(manifest, fig, 'update'), title=f'{fig.key}: update from {folder.name}', before=Path(summary['backup']), after=master, details=summary).as_posix()
    finally:
        if tmp.exists():
            tmp.unlink()
        if layout_tmp is not None and Path(layout_tmp).exists():
            Path(layout_tmp).unlink()
    return summary


def embed_linked_copy(client: VectorCraftClient, src: Path, dst: Path) -> Dict[str, Any]:
    """Write ``dst`` as ``src`` with every linked image and placed document embedded (Links → Embed Image).

    ``src`` is not rewritten: ``file.saveCopy`` leaves the open document's path alone. A file with no links is copied as it is.
    Hidden placed documents whose files are missing stay linked; a visible missing link still fails the embed.
    """
    def _subfn_visible_missing_ids(missing_ids: Sequence[Any]) -> List[Any]:
        if not missing_ids:
            return []
        inspected = _cmd_results(client.run(input=src, commands=[('document.inspect', {'ids': list(missing_ids), 'depth': 0})]))[0] or {}
        visible_by_id = {n['id']: bool(n.get('visible', True)) for n in (inspected.get('nodes') or [])}
        return [mid for mid in missing_ids if visible_by_id.get(mid, True)]


    listed = _cmd_results(client.run(input=src, commands=[('links.list', {})]))[0] or {}
    ids = [row['id'] for row in (listed.get('links') or []) if row.get('linked')]
    if not ids:
        shutil.copy2(src, dst)
        return {'embedded': [], 'copied': True}
    tmp = dst.with_name(f'.{dst.stem}.embedding.pdf')
    skipped_hidden_missing: List[Any] = []
    try:
        embedded_result = _cmd_results(client.run(input=src, commands=[('links.embed', {'ids': ids}), ('file.saveCopy', {'path': str(tmp)})]))[0] or {}
        missing = list(embedded_result.get('missing') or [])
        if missing:
            visible_missing = _subfn_visible_missing_ids(missing)
            skipped_hidden_missing = [mid for mid in missing if mid not in visible_missing]
            if visible_missing:
                raise RuntimeError(f"links.embed left {visible_missing} linked (file missing or unreadable): '{src.as_posix()}'")
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()
    return {'embedded': list(embedded_result.get('embedded') or ids), 'copied': False, 'skipped_hidden_missing': skipped_hidden_missing}


def _thumb(client: VectorCraftClient, pdf: Path, png: Path, ppi: int = 330) -> Optional[str]:
    try:
        client.run(input=pdf, exports=[png], ppi=ppi)
        return png.name
    except Exception as e:  # a preview is a convenience; its failure must not fail the build
        warnings.warn(f"preview of '{pdf}' failed: {e}")
        return None


def write_build_index(out_dir: Path, results: Mapping[str, Mapping[str, Any]], *, title: str) -> Path:
    def cell(r: Mapping[str, Any]) -> str:
        bits = []
        upd = r.get('update') or {}
        if upd.get('result'):
            bits.append(f"<b>{html.escape(str(upd['result']))}</b> from {html.escape(Path(str(upd.get('inputs', ''))).name)}")
        if upd.get('report'):
            bits.append(f"<a href=\"{Path(upd['report']).as_uri()}\">before/after report</a>")
        ver = r.get('verify') or {}
        flagged = [('error', [r['error']] if r.get('error') else []),
                   ('problem', ver.get('problems') or []),
                   ('warning', list(upd.get('input_warnings') or []) + list(ver.get('warnings') or [])),
                   ('unused new panel', upd.get('unslotted_inputs') or []),
                   ('moved/resized', list(((upd.get('verification') or {}).get('bounds_changed') or {}).keys()))]
        for label, items in flagged:
            for it in items:
                bits.append(f"<span class=\"{label.split()[0]}\">{html.escape(label)}: {html.escape(str(it))}</span>")
        ## END for label, items in ...
        return '<br>'.join(bits)
    def row(key: str, r: Mapping[str, Any]) -> str:
        css = 'ok' if r.get('ok') else 'bad'
        img = f'<img src="{html.escape(r["preview"])}">' if r.get('preview') else ''
        return f'<tr class="{css}"><th>{html.escape(key)}<br><small>{html.escape(str(r.get("published", "")))}</small></th><td>{img}</td><td>{cell(r)}</td></tr>'
    rows = ''.join(row(key, r) for key, r in results.items())
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:14px system-ui,sans-serif;margin:16px}} table{{border-collapse:collapse}} td,th{{border-top:1px solid #ddd;padding:8px;vertical-align:top;text-align:left}}
img{{width:320px;border:1px solid #ccc;background:#fff}} tr.bad th{{color:#b00}} .problem,.error{{color:#b00}} .warning,.unused,.moved{{color:#a60}}</style></head>
<body><h1>{html.escape(title)}</h1><table>{rows}</table></body></html>"""
    out = out_dir.joinpath('index.html')
    out.write_text(page, encoding='utf-8')
    return out


def _print_windows_folder_link(folder: Path) -> str:
    """Print a Windows-clickable ``file:///`` link to ``folder``. In a notebook, also display it as an HTML link."""
    resolved = Path(folder).resolve()
    uri = resolved.as_uri()
    sys.stdout.write(f'finals folder: {uri}\n')
    get_ipython = getattr(sys.modules.get('IPython'), 'get_ipython', None)
    if get_ipython is not None and get_ipython() is not None:
        from IPython.display import HTML, display
        display(HTML(f'<a href="{html.escape(uri, quote=True)}" target="_blank">{html.escape(str(resolved))}</a>'))
    return uri


def print_build_status(summary: Mapping[str, Any]) -> None:
    """Print a notebook-visible success/failure summary for every figure in this build."""
    figures = summary.get('figures') or {}
    failed = list(summary.get('failed') or [])
    sys.stdout.write('\n========== LINKED FIGURES BUILD ==========\n')
    if failed:
        sys.stdout.write(f'BUILD FAILED: {len(failed)} figure(s) were not written to the finals folder.\n')
    else:
        sys.stdout.write('BUILD OK: every requested figure was written to the finals folder.\n')
    for key, result in figures.items():
        published = result.get('published') or key
        if result.get('ok') and result.get('final'):
            sys.stdout.write(f'  OK    {key}: wrote {published}\n')
            continue
        sys.stdout.write(f'  FAIL  {key}: did NOT write {published}\n')
        if result.get('error'):
            sys.stdout.write(f'         error: {result["error"]}\n')
        for problem in (result.get('verify') or {}).get('problems') or []:
            sys.stdout.write(f'         problem: {problem}\n')
        update = result.get('update') or {}
        for warning in update.get('input_warnings') or []:
            sys.stdout.write(f'         warning: {warning}\n')
    ## END for key, result in figures.items()...
    sys.stdout.write('==========================================\n')
    if failed:
        sys.stderr.write(f'LINKED FIGURES BUILD FAILED for: {", ".join(failed)}\n')


def build(client: VectorCraftClient, manifest: Manifest, figs: Sequence[FigureSpec], *, date: Optional[str] = None, rebuild_pdfs: bool = False, settle_seconds: float = 0.0, out_date: Optional[str] = None, previews: bool = False, out_dir: Optional[Path] = None,
          separate_laps_pbes_figures: bool = False, figures_config_dict: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Update every non-static figure, verify all, and write each finished master to ``<final_dir>/<date>/``.

    The ``_final`` copy has its linked panels embedded so VectorCraft draws vectors; the master stays linked.
    A PNG beside each PDF is written only when ``previews`` is true.
    ``out_dir`` replaces ``<final_dir>/<date>`` for that embedded copy, ``build.json``, and ``index.html``.
    Masters, inputs, and reports stay in the manifest tree; ``out_dir`` may sit outside it.
    """
    dest = Path(out_dir) if out_dir is not None else manifest.final_dir.joinpath(out_date or _date.today().isoformat())
    results: Dict[str, Dict[str, Any]] = {}
    for fig in figs:
        r: Dict[str, Any] = {'static': fig.static, 'hold': fig.hold, 'master': fig.master_file.as_posix(), 'published': fig.published_name}
        try:
            if fig.relinked:
                r['update'] = update(client, manifest, fig, date=date, rebuild_pdfs=rebuild_pdfs, settle_seconds=settle_seconds, separate_laps_pbes_figures=separate_laps_pbes_figures,
                                    figures_config_dict=figures_config_dict)
            r['verify'] = verify_figure(client, manifest, fig, separate_laps_pbes_figures=separate_laps_pbes_figures, figures_config_dict=figures_config_dict)
            r['ok'] = bool(r['verify']['ok'])
        except Exception as e:  # report every figure, then fail
            r['ok'], r['error'] = False, f'{type(e).__name__}: {e}'
            sys.stderr.write(f'LINKED FIGURES ERROR [{fig.key}]: {r["error"]}\n')
        if not r['ok']:
            sys.stderr.write(f'LINKED FIGURES FAILED [{fig.key}]: final PDF will not be written ({r.get("published")})\n')
        results[fig.key] = r
    ## END for fig in figs...
    dest.mkdir(parents=True, exist_ok=True)
    for key, r in results.items():
        if not r['ok']:
            continue
        fig = manifest.select([key])[0]
        dst = dest.joinpath(fig.published_name)
        try:
            r['embed'] = embed_linked_copy(client, fig.master_file, dst)
        except Exception as e:  # a proxy PDF is not a finished figure
            r['ok'], r['error'] = False, f'{type(e).__name__}: {e}'
            continue
        r['final'] = file_fingerprint(dst)
        if previews:
            r['preview'] = _thumb(client, dst, dst.with_suffix('.png'))
    ## END for key, r in results.items()...
    summary = {'time': datetime.now().isoformat(timespec='seconds'), 'tree': manifest.tree, 'out_dir': dest.as_posix(), 'ok': all(r['ok'] for r in results.values()),
               'failed': [k for k, r in results.items() if not r['ok']], 'figures': results}
    ## the day's record covers every figure built into dest today: a partial build (--figures) updates its own entries only
    record_path = dest.joinpath('build.json')
    day: Dict[str, Any] = {}
    if record_path.is_file():
        try:
            day = dict(json.loads(record_path.read_text(encoding='utf-8')).get('figures') or {})
        except (ValueError, OSError):
            day = {}
    day.update(results)
    day = {f.key: day[f.key] for f in manifest.figures if f.key in day}  ## manifest order
    record = {**summary, 'ok': all(r.get('ok') for r in day.values()), 'failed': [k for k, r in day.items() if not r.get('ok')], 'figures': day}
    record_path.write_text(json.dumps(record, indent=2, default=str), encoding='utf-8')
    summary['index'] = write_build_index(dest, day, title=f"Figures build {dest.name} ({manifest.tree})").as_posix()
    log_dir = manifest.reports_dir.joinpath(f"{datetime.now():%Y-%m-%d_%H%M%S}_{manifest.tree}_build")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_dir.joinpath('build.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    summary['out_dir_uri'] = _print_windows_folder_link(dest)
    print_build_status(summary)
    return summary


NOTEBOOK_FIGURE_KEYS: Dict[str, str] = {
    'Figure 2': 'fig2',
    'Figure 3': 'fig3',
    'Figure 4': 'fig4',
    'Figure 5': 'fig5',
    'Figure S2': 'figS2',
    'Figure S3': 'figS3',
    'Figure S4': 'figS4',
    'Figure S7': 'figS7',
    'Figure S8': 'figS8',
}


def build_from_notebook(figure_names: Optional[Sequence[str]], *, date: str, out_dir: Optional[Path] = None, sync: bool = True, rebuild_pdfs: bool = True, previews: bool = False, force: bool = False, manifest_path: Optional[Path] = None,
                        figures_config_dict: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Relink testing-tree masters for notebook figure names and write embedded finals.

    ``figure_names`` uses the notebook labels (``Figure 2``, ``Figure 3``, ``Figure 4``, ``Figure 5``, ``Figure S2``, ``Figure S7``, ``Figure S8``, ...). ``None`` selects every mapped figure.
    Names with no manifest entry (``Figure S9``) are skipped. Held figures are exported as they stand, without relinking.
    Finals go to ``<testing>/_final/<date>/`` unless ``out_dir`` is set. Working masters are refreshed from the paper Figures folder first when ``sync`` is true.
    ``figures_config_dict`` is the same config passed to ``FigureS8.main_all_figs``. Figure 4 reads ``separate_laps_pbes_figures``; Figure S8 reads ``overlay_filter_panels``, ``summary_bar_primary``, and ``separate_laps_pbes_figures``.
    Figure 5 reads ``export_type`` (``by_session``, ``by_animal``, or ``across_all_animals``) from ``figures_config_dict['Figure 5']`` or a bare Figure 5 config dict.
    Figure 2 and Figure 3 use the dated ``Fig2a``/``Fig2b`` and ``Fig3a``/``Fig3b``/``C_Data`` panels. Figure 5 places the mosaic and legends for the chosen export at native size.
    """
    names = list(NOTEBOOK_FIGURE_KEYS) if figure_names is None else list(figure_names)
    keys: List[str] = []
    for name in names:
        key = NOTEBOOK_FIGURE_KEYS.get(str(name))
        if key is None:
            sys.stderr.write(f'skipping "{name}": no LinkedFiguresPilot manifest entry\n')
            continue
        keys.append(key)
    ## END for name in names...

    if not keys:
        raise ValueError(f'no manifest figures in {names}')
    manifest = load_manifest(manifest_path, tree='testing')
    if sync:
        sync_testing_tree_from_dropbox(manifest.sandbox)
    ensure_gui_closed(force)
    client = VectorCraftClient()
    separate_laps_pbes_figures = resolve_separate_laps_pbes_figures(figures_config_dict, figure_name='Figure 4', default=False)
    return build(client, manifest, manifest.select(keys), date=date, rebuild_pdfs=rebuild_pdfs, previews=previews, out_dir=out_dir, out_date=date,
                 separate_laps_pbes_figures=separate_laps_pbes_figures, figures_config_dict=figures_config_dict)


# ==================================================================================================================== #
# CLI                                                                                                                  #
# ==================================================================================================================== #

def _print(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, indent=2, default=str, ensure_ascii=False) + '\n')


def sync_testing_tree_from_dropbox(sandbox: Path, *, dry_run: bool = False) -> Dict[str, List[str]]:
    """Refresh the Dropbox working masters from the paper Figures folder via :func:`copy_dropbox_figures.sync` (masters kept unless rewritten by the notebook)."""
    log = sync_dropbox_figures(DROPBOX_FIGURES_SOURCE, sandbox, n_dates=2, refresh=False, dry_run=dry_run)
    sys.stderr.write(f"synced Dropbox -> {sandbox.as_posix()}: " + ', '.join(f'{k}={len(v)}' for k, v in log.items()) + '\n')
    return log


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog='python linked_figures.py', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('status', 'layers', 'migrate', 'update', 'verify', 'build'))
    parser.add_argument('--manifest', type=Path, default=None, help=f'default: {DEFAULT_MANIFEST}')
    parser.add_argument('--tree', default=None, help="which tree the manifest's paths resolve in: 'testing' (default) or 'deploy'")
    parser.add_argument('--figures', nargs='*', default=None, help='figure keys (default: all in the manifest)')
    parser.add_argument('--date', default=None, help='YYYY-MM-DD inputs folder (default: newest complete one per figure)')
    parser.add_argument('--settle-minutes', type=float, default=DEFAULT_SETTLE_MINUTES, help=f'skip inputs folders changed less than this long ago (default {DEFAULT_SETTLE_MINUTES:g} = off)')
    parser.add_argument('--dry-run', action='store_true', help='report what would happen; write nothing')
    parser.add_argument('--apply', action='store_true', help='migrate: rewrite the master itself (backed up) instead of writing a review copy')
    parser.add_argument('--rebuild-pdfs', action='store_true', help='rebuild every panel PDF from its SVG even when the PDF is newer')
    parser.add_argument('--force', action='store_true', help='write even though VectorCraft is running (do not save any master it has open)')
    parser.add_argument('--no-sync', action='store_true', help='skip refreshing the testing tree from Dropbox before update/build (default is to sync)')
    parser.add_argument('--previews', action='store_true', help='build: also write a 330 ppi PNG beside each finished PDF (default: off)')
    parser.add_argument('--out-dir', type=Path, default=None, help='build: folder for embedded finals (default: <tree>/_final/<today>)')
    parser.add_argument('--separate-laps-pbes-figures', dest='separate_laps_pbes_figures', action='store_true', default=False,
                        help='Figure 4: use the split Laps/PBEs 2-bar summary layout (default: combined 4-bar)')
    parser.add_argument('--no-separate-laps-pbes-figures', dest='separate_laps_pbes_figures', action='store_false',
                        help='Figure 4: use the combined 4-bar summary layout (default)')
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest, tree=args.tree)
    settle = max(0.0, args.settle_minutes) * 60.0
    figs = manifest.select(args.figures)
    if args.command == 'status':
        _print(status(manifest, args.figures, settle_seconds=settle, separate_laps_pbes_figures=args.separate_laps_pbes_figures))
        return 0
    client = VectorCraftClient()
    if args.command == 'layers':
        for fig in figs:
            sys.stdout.write(f"===== {fig.key}: {fig.master_file.as_posix()}\n")
            for r in layers(client, fig):
                b = r['bounds']
                flags = ('V' if r['visible'] else '-') + ('' if r['on_artboard'] else ' off-artboard')
                link = f"  -> {r['link']} [{r['link_status']}]" if r['link'] else ''
                sys.stdout.write(f"  {flags:14} {r['kind'][:16]:16} {r['name']!r:70} {b.get('width', 0):7.1f} x {b.get('height', 0):6.1f} @ ({b.get('x', 0):.1f}, {b.get('y', 0):.1f}){link}\n")
        ## END for fig in figs...
        return 0
    if args.command == 'verify':
        out = {fig.key: verify_figure(client, manifest, fig, separate_laps_pbes_figures=args.separate_laps_pbes_figures) for fig in figs}
        _print(out)
        return 0 if all(v['ok'] for v in out.values()) else 1
    if args.command in ('update', 'build') and not args.no_sync and manifest.tree == 'testing':
        sync_testing_tree_from_dropbox(manifest.sandbox)  ## real sync even for `update --dry-run`, so the report sees fresh inputs
    writes = args.command in ('update', 'build') or (args.command == 'migrate' and args.apply)
    if writes and not args.dry_run:
        try:
            ensure_gui_closed(args.force)
        except GuiOpenError as e:
            sys.stderr.write(f'REFUSED: {e}\n')
            return 2
    if args.command == 'build':
        if args.dry_run:
            sys.stderr.write('build has no --dry-run; use `update --dry-run` and `verify`\n')
            return 2
        summary = build(client, manifest, figs, date=args.date, rebuild_pdfs=args.rebuild_pdfs, settle_seconds=settle, previews=args.previews, out_dir=args.out_dir,
                        separate_laps_pbes_figures=args.separate_laps_pbes_figures)
        brief = {}
        for k, r in summary['figures'].items():
            result = (r.get('update') or {}).get('result') or ('static' if r['static'] else ('on hold' if r['hold'] else None))
            brief[k] = {'ok': r['ok'], 'result': result, 'final': (r.get('final') or {}).get('path'), 'error': r.get('error'), 'problems': (r.get('verify') or {}).get('problems')}
        ## END for k, r in summary['figures'].items()...
        _print({k: v for k, v in summary.items() if k != 'figures'} | {'figures': brief})
        return 0 if summary['ok'] else 1
    failed = 0
    for fig in figs:
        if fig.static:
            sys.stdout.write(f'[{fig.key}] static: skipped\n')
            continue
        if fig.hold and (args.command == 'update' or args.apply):
            sys.stdout.write(f'[{fig.key}] on hold, skipped ({fig.hold}); remove `hold` from the manifest once decided\n')
            continue
        try:
            if args.command == 'migrate':
                result = migrate(client, manifest, fig, date=args.date, apply=args.apply, dry_run=args.dry_run, rebuild_pdfs=args.rebuild_pdfs, settle_seconds=settle)
            else:
                result = update(client, manifest, fig, date=args.date, dry_run=args.dry_run, rebuild_pdfs=args.rebuild_pdfs, settle_seconds=settle,
                                separate_laps_pbes_figures=args.separate_laps_pbes_figures)
            _print(result)
        except Exception as e:  # report every figure, then fail
            failed += 1
            sys.stderr.write(f'FAILED [{fig.key}]: {e}\n')
    ## END for fig in figs...
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
