"""Linked-panel figure pipeline: every generated panel lives in its master figure as a *linked PDF*.

A master is a VectorCraft-saved PDF (it carries its editing document). Each panel in it is one Placed Document
named ``slot:<name>``, linked to ``<inputs>/<YYYY-MM-DD>/<file>.pdf``. Updating a figure is a headless
``links.relink`` to a newer dated folder: no hardcoded geometry, no live GUI, the layout stays in the master.

Which files go into which master is listed once, in ``figure_manifest.toml`` (see :func:`load_manifest`).

PILOT: this copy runs only against the copies in ``./figures`` (made by ``sync_figures.py``). Every master, inputs
folder and report path the manifest names must resolve inside the manifest's ``sandbox`` folder, or nothing runs.

Subcommands (``python linked_figures.py <cmd> [--figures figS8 ...]``):
    status    read-only: per figure, the newest complete dated inputs folder, missing and unslotted files
    migrate   one-time: replace each embedded panel with a linked PDF placed where the visible panel is,
              delete hidden leftover copies; writes ``<master>__LINKED_REVIEW.pdf`` unless ``--apply``
    update    relink every slot to a dated inputs folder, verify, back up and swap the master, write a report
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

HERE: Path = Path(__file__).resolve().parent
_VC_SRC: Path = HERE.parent.joinpath('VectorCraft_Scripting', 'src')  ## reuse the bridge package as is; nothing in it is changed
if str(_VC_SRC) not in sys.path:
    sys.path.insert(0, str(_VC_SRC))

from vectorcraft_scripting.cli import run_cli, abs_path, dumps_params, parse_json_lines  # noqa: E402
from vectorcraft_scripting.client import VectorCraftClient as _BaseClient  # noqa: E402
from vectorcraft_scripting.find import bounds_xywh  # noqa: E402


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


# ==================================================================================================================== #
# Manifest                                                                                                             #
# ==================================================================================================================== #

@dataclass(frozen=True)
class SlotSpec:
    name: str  ## slot id; the master object is named f"slot:{name}"
    file: str  ## file stem inside a dated inputs folder (``.pdf`` preferred, else built from ``.svg``)
    legacy_name: Optional[str] = None  ## name of the embedded panel `migrate` replaces

    @property
    def object_name(self) -> str:
        return f'{SLOT_PREFIX}{self.name}'


@dataclass(frozen=True)
class FigureSpec:
    key: str
    master: Path  ## as listed (may be a symlink); see `master_file`
    inputs: Path  ## folder holding the dated YYYY-MM-DD subfolders
    slots: Tuple[SlotSpec, ...]
    ignore_files: Tuple[str, ...] = ()
    purge_hidden_containing: Tuple[str, ...] = ()

    @property
    def master_file(self) -> Path:
        """The real file behind ``master`` (symlinks followed), which is what gets rewritten."""
        return self.master.resolve()


@dataclass(frozen=True)
class Manifest:
    path: Path
    root: Path
    sandbox: Path  ## every master / inputs folder must resolve inside this folder
    reports_dir: Path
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
    """A path the pipeline would read or write resolves outside the manifest's sandbox."""


def assert_inside(path: Path, sandbox: Path, what: str) -> None:
    """Raise :class:`SandboxError` unless ``path`` (symlinks followed) is ``sandbox`` or inside it."""
    real, box = Path(path).resolve(), Path(sandbox).resolve()
    if real != box and box not in real.parents:
        raise SandboxError(f"{what} '{real.as_posix()}' is outside the sandbox '{box.as_posix()}'")


def parse_manifest(data: Mapping[str, Any], *, path: Path) -> Manifest:
    """Build a :class:`Manifest` from parsed TOML ``data``; relative paths resolve against ``path``'s folder."""
    root: Path = Path(path).parent
    figures: List[FigureSpec] = []
    seen_keys = set()
    for fig in data.get('figure') or []:
        key = str(fig['key'])
        assert key not in seen_keys, f"duplicate figure key {key!r} in {path}"
        seen_keys.add(key)
        slots = tuple(SlotSpec(name=str(s['name']), file=str(s['file']), legacy_name=s.get('legacy_name')) for s in (fig.get('slot') or []))
        assert slots, f"figure {key!r} has no [[figure.slot]] entries"
        slot_names = [s.name for s in slots]
        assert len(set(slot_names)) == len(slot_names), f"figure {key!r} has duplicate slot names {slot_names}"
        figures.append(FigureSpec(key=key, master=_resolve_rel(root, str(fig['master'])), inputs=_resolve_rel(root, str(fig['inputs'])), slots=slots,
                                  ignore_files=tuple(fig.get('ignore_files') or ()), purge_hidden_containing=tuple(fig.get('purge_hidden_containing') or ())))
    ## END for fig in data.get('figure')...
    sandbox = _resolve_rel(root, str(data.get('sandbox') or 'figures'))
    reports_dir = _resolve_rel(root, str(data.get('reports_dir') or 'reports'))
    for fig in figures:
        assert_inside(fig.master, sandbox, f'[{fig.key}] master')
        assert_inside(fig.inputs, sandbox, f'[{fig.key}] inputs')
    assert_inside(reports_dir, root, 'reports_dir')
    return Manifest(path=Path(path), root=root, sandbox=sandbox, reports_dir=reports_dir, figures=tuple(figures))


def load_manifest(path: Optional[Path] = None) -> Manifest:
    """Read the manifest at ``path``, else :data:`DEFAULT_MANIFEST` (the pilot's own)."""
    path = Path(path or DEFAULT_MANIFEST)
    with open(path, 'rb') as f:
        data = tomllib.load(f)
    return parse_manifest(data, path=path)


# ==================================================================================================================== #
# Dated inputs folders                                                                                                 #
# ==================================================================================================================== #

def dated_input_folders(inputs: Path) -> List[Path]:
    """``YYYY-MM-DD`` subfolders of ``inputs``, newest first."""
    if not inputs.is_dir():
        return []
    return sorted((p for p in inputs.iterdir() if p.is_dir() and DATE_DIR_RE.match(p.name)), key=lambda p: p.name, reverse=True)


def panel_source(folder: Path, stem: str) -> Optional[Path]:
    """The panel file for ``stem`` in ``folder``: its ``.pdf``, else its ``.svg``, else ``None``."""
    for ext in PANEL_EXTENSIONS:
        candidate = folder.joinpath(f'{stem}{ext}')
        if candidate.is_file():
            return candidate
    return None


def missing_slot_files(folder: Path, fig: FigureSpec) -> List[str]:
    return [s.file for s in fig.slots if panel_source(folder, s.file) is None]


def unslotted_files(folder: Path, fig: FigureSpec) -> List[str]:
    """Panel-like files in ``folder`` that no slot uses and that ``ignore_files`` does not list."""
    used = {s.file for s in fig.slots} | set(fig.ignore_files)
    stems = {p.stem for p in folder.iterdir() if p.is_file() and p.suffix.lower() in PANEL_EXTENSIONS and not p.name.startswith('.')} if folder.is_dir() else set()
    return sorted(stems - used)


def resolve_inputs_folder(fig: FigureSpec, date: Optional[str] = None, *, sandbox: Optional[Path] = None) -> Path:
    """The dated inputs folder to use (inside ``sandbox`` when given): ``date`` if given (it must be complete), else the newest complete one."""
    folder = _resolve_inputs_folder(fig, date)
    if sandbox is not None:
        assert_inside(folder, sandbox, f'[{fig.key}] inputs folder')
    return folder


def _resolve_inputs_folder(fig: FigureSpec, date: Optional[str] = None) -> Path:
    if date is not None:
        folder = fig.inputs.joinpath(date)
        if not folder.is_dir():
            raise FileNotFoundError(f"[{fig.key}] inputs folder for {date} does not exist: '{folder.as_posix()}'")
        missing = missing_slot_files(folder, fig)
        if missing:
            raise FileNotFoundError(f"[{fig.key}] '{folder.as_posix()}' lacks slot files {missing}")
        return folder
    folders = dated_input_folders(fig.inputs)
    for folder in folders:
        if not missing_slot_files(folder, fig):
            return folder
    ## END for folder in folders...
    newest = folders[0] if folders else None
    detail = f"; newest {newest.name} lacks {missing_slot_files(newest, fig)}" if newest is not None else ''
    raise FileNotFoundError(f"[{fig.key}] no complete dated inputs folder under '{fig.inputs.as_posix()}'{detail}")


def convert_svg_to_pdf(client: VectorCraftClient, svg: Path, pdf: Path) -> bool:
    """Render ``svg`` to ``pdf`` with VectorCraft (the same rendering as placing the SVG used to give).

    When art spills past the SVG's page (e.g. a matplotlib legend outside the figure box) the page is first fitted to the
    art, so the linked PDF does not crop it. Returns whether the page was fitted.
    """
    page_w, page_h, art = _page_and_art(_inspect_top(client, svg))
    spills = (art[0] < -BOUNDS_TOLERANCE_PT) or (art[1] < -BOUNDS_TOLERANCE_PT) or (art[0] + art[2] > page_w + BOUNDS_TOLERANCE_PT) or (art[1] + art[3] > page_h + BOUNDS_TOLERANCE_PT)
    client.run(input=svg, commands=[('artboard.fitToArt', {'index': 0})] if spills else [], exports=[pdf])
    return spills


def ensure_panel_pdf(client: VectorCraftClient, folder: Path, stem: str, *, dry_run: bool = False, rebuild: bool = False) -> Tuple[Path, str]:
    """Return ``(<folder>/<stem>.pdf, action)``, building the PDF from ``<stem>.svg`` when it is missing, older, or ``rebuild``.

    ``action`` is ``'existing'``, ``'converted'``, ``'converted (page fitted to art)'`` or (``dry_run``) ``'would-convert'``.
    A PDF with no SVG beside it (written by the notebook itself) is always used as is.
    """
    pdf, svg = folder.joinpath(f'{stem}.pdf'), folder.joinpath(f'{stem}.svg')
    if pdf.is_file() and ((not svg.is_file()) or ((not rebuild) and pdf.stat().st_mtime >= svg.stat().st_mtime)):
        return pdf, 'existing'
    assert svg.is_file(), f"neither '{pdf.as_posix()}' nor '{svg.as_posix()}' exists"
    if dry_run:
        return pdf, 'would-convert'
    tmp = folder.joinpath(f'.{stem}.converting.pdf')
    fitted = convert_svg_to_pdf(client, svg, tmp)
    os.replace(tmp, pdf)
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


def _cmd_results(steps: Sequence[Mapping[str, Any]]) -> List[Any]:
    return [s.get('result') for s in steps if s.get('step') == 'cmd']


@dataclass
class DocQuery:
    path: Path
    nodes: Dict[Any, DocNode]
    links: List[Dict[str, Any]]  ## links.list rows
    check: Dict[str, Any]  ## links.check result

    def named(self, name: str) -> List[DocNode]:
        return [n for n in self.nodes.values() if n.name == name]

    def link_of(self, node_id: Any) -> Optional[Dict[str, Any]]:
        return next((l for l in self.links if l.get('id') == node_id), None)


def query_document(client: VectorCraftClient, path: Path, needles: Sequence[str]) -> DocQuery:
    """Find objects whose names contain any of ``needles`` (plus their ancestors' flags), and the document's links. Read-only."""
    needles = list(dict.fromkeys(needles))
    steps = client.run(input=path, commands=[('document.find', {'name': n, 'limit': 10000}) for n in needles] + [('links.list', {}), ('links.check', {})])
    results = _cmd_results(steps)
    find_results, links_list, links_check = results[:len(needles)], results[len(needles)], results[len(needles) + 1]
    matches: Dict[Any, Dict[str, Any]] = {}
    for r in find_results:
        for m in (r or {}).get('matches') or []:
            matches[m['id']] = m
    ## END for r in find_results...
    ids: List[Any] = list(dict.fromkeys(list(matches) + [a for m in matches.values() for a in (m.get('path') or [])]))
    inspected: List[Dict[str, Any]] = []
    if ids:
        inspect_steps = client.run(input=path, commands=[('document.inspect', {'ids': ids, 'depth': 0})])
        inspected = list((_cmd_results(inspect_steps)[0] or {}).get('nodes') or [])
    return DocQuery(path=Path(path), nodes=build_nodes(matches.values(), inspected), links=list((links_list or {}).get('links') or []), check=dict(links_check or {}))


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


def migration_needles(fig: FigureSpec) -> List[str]:
    return [SLOT_PREFIX] + [s.legacy_name for s in fig.slots if s.legacy_name] + list(fig.purge_hidden_containing)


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
    """Decide, without touching anything, what `migrate` does to ``fig``'s master. Raises when a slot is ambiguous."""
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
            errors.append(f"{slot.name!r}: not migrated and no legacy_name to replace")
            continue
        candidates = [n for n in query.named(slot.legacy_name) if effective_visible(n, nodes)]
        if len(candidates) != 1:
            all_named = query.named(slot.legacy_name)
            errors.append(f"{slot.legacy_name!r}: expected exactly 1 visible object, found {len(candidates)} visible of {len(all_named)} (ids {[n.id for n in all_named]})")
            continue
        source = candidates[0]
        assert source.bounds is not None, f"{slot.legacy_name!r} (id {source.id}) has no bounds"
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

def verify_master(client: VectorCraftClient, path: Path, fig: FigureSpec, expected_pdfs: Optional[Mapping[str, Path]] = None) -> Dict[str, Any]:
    """Check that every slot is one visible linked Placed Document, links are all current, and (optionally) point at ``expected_pdfs``."""
    q = query_document(client, path, [SLOT_PREFIX])
    problems: List[str] = []
    slots: Dict[str, Any] = {}
    for slot in fig.slots:
        named = q.named(slot.object_name)
        if len(named) != 1:
            problems.append(f"{slot.object_name!r}: {len(named)} objects")
            continue
        node = named[0]
        link = q.link_of(node.id) or {}
        slots[slot.name] = {'id': node.id, 'kind': node.kind, 'bounds': node.bounds, 'link': link.get('path'), 'status': link.get('status')}
        if node.kind != 'Placed Document':
            problems.append(f"{slot.object_name!r} is a {node.kind!r}, not a Placed Document")
        if not effective_visible(node, q.nodes):
            problems.append(f"{slot.object_name!r} is hidden")
        if not link:
            problems.append(f"{slot.object_name!r} is not linked")
        elif expected_pdfs is not None and _norm_path(link.get('path')) != _norm_path(expected_pdfs[slot.file]):
            problems.append(f"{slot.object_name!r} links '{link.get('path')}', expected '{expected_pdfs[slot.file]}'")
    ## END for slot in fig.slots...
    if q.check.get('missing') or q.check.get('modified'):
        problems.append(f"links.check: missing={q.check.get('missing')} modified={q.check.get('modified')}")
    return {'ok': not problems, 'problems': problems, 'slots': slots}


def backup_master(fig: FigureSpec, *, tag: str) -> Path:
    real = fig.master_file
    bak_dir = real.parent.joinpath('_BAK')
    bak_dir.mkdir(exist_ok=True)
    dst = bak_dir.joinpath(f"{real.stem}_{datetime.now():%Y-%m-%d_%H%M%S}_{tag}{real.suffix}")
    shutil.copy2(real, dst)
    return dst


def gui_running() -> bool:
    if sys.platform != 'win32':
        return False
    try:
        out = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq vectorcraft.exe', '/NH'], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return 'vectorcraft.exe' in out.lower()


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
    return manifest.reports_dir.joinpath(f"{datetime.now():%Y-%m-%d_%H%M%S}_{fig.key}_{action}")


# ==================================================================================================================== #
# Commands                                                                                                             #
# ==================================================================================================================== #

def status(manifest: Manifest, keys: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for fig in manifest.select(keys):
        folders = dated_input_folders(fig.inputs)
        newest = folders[0] if folders else None
        try:
            complete: Optional[Path] = resolve_inputs_folder(fig)
        except FileNotFoundError:
            complete = None
        rows.append({'figure': fig.key, 'master': fig.master_file.as_posix(), 'master_exists': fig.master_file.is_file(),
                     'newest_inputs': newest.name if newest else None, 'missing_in_newest': missing_slot_files(newest, fig) if newest else [s.file for s in fig.slots],
                     'newest_complete_inputs': complete.name if complete else None, 'unslotted_in_newest': unslotted_files(newest, fig) if newest else []})
    ## END for fig in manifest.select(keys)...
    return rows


def migrate(client: VectorCraftClient, manifest: Manifest, fig: FigureSpec, *, date: Optional[str] = None, apply: bool = False, dry_run: bool = False, rebuild_pdfs: bool = False) -> Dict[str, Any]:
    """Replace ``fig``'s embedded panels with linked-PDF slots. Writes ``<master>__LINKED_REVIEW.pdf`` unless ``apply``."""
    master = fig.master_file
    folder = resolve_inputs_folder(fig, date, sandbox=manifest.sandbox)
    pdf_actions = {s.file: ensure_panel_pdf(client, folder, s.file, dry_run=dry_run, rebuild=rebuild_pdfs) for s in fig.slots}
    pdfs = {stem: p for stem, (p, _a) in pdf_actions.items()}
    query = query_document(client, master, migration_needles(fig))
    boxes: Dict[str, PanelBox] = {}
    with tempfile.TemporaryDirectory(prefix='linked_figures_') as scratch:
        for stem, p in pdfs.items():
            if not p.is_file():  ## dry-run before the PDF exists: measure a throwaway conversion, write nothing beside the inputs
                p = Path(scratch).joinpath(f'{stem}.pdf')
                convert_svg_to_pdf(client, folder.joinpath(f'{stem}.svg'), p)
            boxes[stem] = panel_box(client, p)
        ## END for stem, p in pdfs.items()...
    plan = plan_migration(fig, query, boxes, pdfs)
    summary: Dict[str, Any] = {'figure': fig.key, 'master': master.as_posix(), 'inputs': folder.as_posix(), 'pdfs': {k: a for k, (_p, a) in pdf_actions.items()}, 'plan': asdict(plan)}
    if dry_run or not plan.placements:
        summary['result'] = 'dry-run' if dry_run else 'nothing to migrate'
        return summary

    work = master.parent
    stage1 = work.joinpath(f'.{master.stem}.migrating1.pdf')
    stage2 = work.joinpath(f'.{master.stem}.migrating2.pdf')
    try:
        ## 1) place every linked PDF (ids are only known afterwards)
        steps = client.run(input=master, commands=[('file.place', {'path': p.pdf, 'link': True, 'rect': p.rect, 'crop': 'crop', 'showImportOptions': False}) for p in plan.placements] + [('file.saveCopy', {'path': str(stage1)})])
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
        verification = verify_master(client, stage2, fig, expected_pdfs=pdfs)
        summary['verification'] = verification
        if not verification['ok']:
            raise RuntimeError(f"[{fig.key}] migrated document failed verification: {verification['problems']} (left at '{stage2.as_posix()}')")
        if apply:
            summary['backup'] = backup_master(fig, tag='pre-migrate').as_posix()
            os.replace(stage2, master)
            out = master
        else:
            out = master.with_name(f'{master.stem}__LINKED_REVIEW{master.suffix}')
            os.replace(stage2, out)
        summary['output'] = out.as_posix()
        summary['report'] = write_report(client, _report_dir(manifest, fig, 'migrate' if apply else 'migrate-review'), title=f'{fig.key}: migrate to linked slots',
                                         before=Path(summary.get('backup') or master), after=out, details=summary).as_posix()
    finally:
        for p in (stage1, stage2):
            if p.exists() and (p != stage2 or summary.get('output')):
                p.unlink()
    return summary


def update(client: VectorCraftClient, manifest: Manifest, fig: FigureSpec, *, date: Optional[str] = None, dry_run: bool = False, rebuild_pdfs: bool = False) -> Dict[str, Any]:
    """Relink every slot of ``fig`` to the dated inputs folder (newest complete one unless ``date``), verify, back up, swap, report."""
    master = fig.master_file
    folder = resolve_inputs_folder(fig, date, sandbox=manifest.sandbox)
    pdf_actions = {s.file: ensure_panel_pdf(client, folder, s.file, dry_run=dry_run, rebuild=rebuild_pdfs) for s in fig.slots}
    pdfs = {stem: p for stem, (p, _a) in pdf_actions.items()}
    q = query_document(client, master, [SLOT_PREFIX])
    slot_ids: Dict[str, Any] = {}
    problems: List[str] = []
    for slot in fig.slots:
        named = q.named(slot.object_name)
        if len(named) != 1:
            problems.append(f"{slot.object_name!r}: {len(named)} objects (run `migrate` first?)")
        else:
            slot_ids[slot.name] = named[0].id
    ## END for slot in fig.slots...
    if problems:
        raise ValueError(f"[{fig.key}] master '{master.as_posix()}' is not ready: {problems}")
    before_bounds = {name: q.nodes[nid].bounds for name, nid in slot_ids.items()}
    summary: Dict[str, Any] = {'figure': fig.key, 'master': master.as_posix(), 'inputs': folder.as_posix(), 'pdfs': {k: a for k, (_p, a) in pdf_actions.items()},
                               'relink': {s.name: pdfs[s.file].as_posix() for s in fig.slots}, 'unslotted_inputs': unslotted_files(folder, fig)}
    if dry_run:
        summary['result'] = 'dry-run'
        return summary

    tmp = master.parent.joinpath(f'.{master.stem}.updating.pdf')
    try:
        paths = [{'ids': [slot_ids[s.name]], 'path': str(pdfs[s.file])} for s in fig.slots]
        options = {name: placement_options_for(before_bounds[name], q.link_of(nid)) for name, nid in slot_ids.items()}
        summary['placement'] = options
        client.run(input=master, commands=[('links.placementOptions', {'ids': [slot_ids[name]], **opts}) for name, opts in options.items()]
                   + [('links.relink', {'paths': paths, 'scope': 'each'}), ('file.saveCopy', {'path': str(tmp)})])
        verification = verify_master(client, tmp, fig, expected_pdfs=pdfs)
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
        os.replace(tmp, master)
        summary['output'] = master.as_posix()
        summary['report'] = write_report(client, _report_dir(manifest, fig, 'update'), title=f'{fig.key}: update from {folder.name}', before=Path(summary['backup']), after=master, details=summary).as_posix()
    finally:
        if tmp.exists():
            tmp.unlink()
    return summary


# ==================================================================================================================== #
# CLI                                                                                                                  #
# ==================================================================================================================== #

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog='python linked_figures.py', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('status', 'migrate', 'update'))
    parser.add_argument('--manifest', type=Path, default=None, help=f'default: {DEFAULT_MANIFEST}')
    parser.add_argument('--figures', nargs='*', default=None, help='figure keys (default: all in the manifest)')
    parser.add_argument('--date', default=None, help='YYYY-MM-DD inputs folder (default: newest complete one per figure)')
    parser.add_argument('--dry-run', action='store_true', help='report what would happen; write nothing')
    parser.add_argument('--apply', action='store_true', help='migrate: rewrite the master itself (backed up) instead of writing a review copy')
    parser.add_argument('--rebuild-pdfs', action='store_true', help='rebuild every panel PDF from its SVG even when the PDF is newer')
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    if args.command == 'status':
        print(json.dumps(status(manifest, args.figures), indent=2))
        return 0
    if (not args.dry_run) and gui_running():
        warnings.warn('VectorCraft is running: close any master this run rewrites, or a later save in the app will overwrite the update.')
    client = VectorCraftClient()
    failed = 0
    for fig in manifest.select(args.figures):
        try:
            if args.command == 'migrate':
                result = migrate(client, manifest, fig, date=args.date, apply=args.apply, dry_run=args.dry_run, rebuild_pdfs=args.rebuild_pdfs)
            else:
                result = update(client, manifest, fig, date=args.date, dry_run=args.dry_run, rebuild_pdfs=args.rebuild_pdfs)
            print(json.dumps(result, indent=2, default=str))
        except Exception as e:  # report every figure, then fail
            failed += 1
            print(f'FAILED [{fig.key}]: {e}', file=sys.stderr)
    ## END for fig in manifest.select(args.figures)...
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
