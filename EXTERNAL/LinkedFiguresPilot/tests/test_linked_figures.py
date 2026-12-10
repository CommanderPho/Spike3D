"""Offline unit tests for the linked-panel figure pipeline (manifest, dated inputs, migration planning)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest

from linked_figures import (TOP_LEFT_100, DocQuery, FigureSpec, PanelBox, SandboxError, SlotSpec, build_nodes, effective_visible, missing_slot_files, parse_manifest,
                            place_rect_for, placement_options_for, plan_migration, resolve_inputs_folder, unslotted_files)


def _fig(tmp_path: Path, **kw: Any) -> FigureSpec:
    slots = (SlotSpec('A', 'panel_a', 'panel_a.svg'), SlotSpec('B', 'panel_b', 'panel_b.svg'))
    return FigureSpec(key='figX', master=tmp_path / 'master.pdf', inputs=tmp_path / 'Inputs', slots=slots, **kw)


def _touch(folder: Path, *names: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        folder.joinpath(n).write_text('x')


def test_parse_manifest_resolves_relative_paths(tmp_path: Path) -> None:
    data = {'reports_dir': 'reports', 'figure': [{'key': 'figS8', 'master': 'figures/figS8.pdf', 'inputs': 'figures/Sources/Inputs', 'ignore_files': ['c'],
                                                  'slot': [{'name': 'S8a', 'file': 'a', 'legacy_name': 'a.svg'}]}]}
    m = parse_manifest(data, path=tmp_path / 'figure_manifest.toml')
    fig = m.select(['figS8'])[0]
    assert fig.master == tmp_path / 'figures' / 'figS8.pdf'
    assert fig.inputs == tmp_path / 'figures' / 'Sources' / 'Inputs'
    assert fig.slots[0].object_name == 'slot:S8a'
    assert m.reports_dir == tmp_path / 'reports'
    assert m.sandbox == tmp_path / 'figures'
    with pytest.raises(KeyError):
        m.select(['nope'])


def test_parse_manifest_rejects_duplicate_slots(tmp_path: Path) -> None:
    data = {'figure': [{'key': 'f', 'master': 'figures/m.pdf', 'inputs': 'figures/I', 'slot': [{'name': 'A', 'file': 'a'}, {'name': 'A', 'file': 'b'}]}]}
    with pytest.raises(AssertionError):
        parse_manifest(data, path=tmp_path / 'm.toml')


def test_resolve_inputs_picks_newest_complete_folder(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    _touch(fig.inputs / '2026-12-08', 'panel_a.svg', 'panel_b.pdf')
    _touch(fig.inputs / '2026-12-09', 'panel_a.svg')  # incomplete (today's partial run)
    _touch(fig.inputs / 'not-a-date', 'panel_a.svg', 'panel_b.svg')
    assert resolve_inputs_folder(fig).name == '2026-12-08'
    assert missing_slot_files(fig.inputs / '2026-12-09', fig) == ['panel_b']
    with pytest.raises(FileNotFoundError, match='lacks'):
        resolve_inputs_folder(fig, '2026-12-09')
    assert resolve_inputs_folder(fig, '2026-12-08').name == '2026-12-08'


def test_resolve_inputs_reports_newest_when_none_complete(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    _touch(fig.inputs / '2026-12-09', 'panel_a.svg')
    with pytest.raises(FileNotFoundError, match=r"2026-12-09 lacks \['panel_b'\]"):
        resolve_inputs_folder(fig)


def test_unslotted_files_skips_ignored_and_hidden(tmp_path: Path) -> None:
    fig = _fig(tmp_path, ignore_files=('panel_c',))
    folder = fig.inputs / '2026-12-09'
    _touch(folder, 'panel_a.svg', 'panel_a.pdf', 'panel_b.svg', 'panel_c.svg', 'panel_d.svg', '.panel_e.converting.pdf', 'notes.txt')
    assert unslotted_files(folder, fig) == ['panel_d']


def _match(nid: int, name: str, path: List[int]) -> Dict[str, Any]:
    return {'id': nid, 'name': name, 'path': path}


def _node(nid: int, name: str, *, visible: bool = True, kind: str = 'Group', bounds=(0.0, 0.0, 100.0, 50.0), locked: bool = False) -> Dict[str, Any]:
    return {'id': nid, 'name': name, 'kind': kind, 'visible': visible, 'locked': locked, 'bounds': {'x': bounds[0], 'y': bounds[1], 'width': bounds[2], 'height': bounds[3]}}


def test_effective_visibility_follows_ancestors() -> None:
    matches = [_match(10, 'panel_a.svg', [1]), _match(11, 'panel_a.svg', [2])]
    inspected = [_node(1, 'Layer 1', kind='Layer'), _node(2, 'Templates', kind='Layer', visible=False), _node(10, 'panel_a.svg'), _node(11, 'panel_a.svg')]
    nodes = build_nodes(matches, inspected)
    assert effective_visible(nodes[10], nodes)
    assert not effective_visible(nodes[11], nodes)


def test_place_rect_for_100pct_and_scaled() -> None:
    box = PanelBox(page_w=200.0, page_h=100.0, art_x=10.0, art_y=5.0, art_w=180.0, art_h=90.0)
    s, rect, warning = place_rect_for({'x': 50.0, 'y': 20.0, 'width': 181.0, 'height': 89.5}, box)
    assert s == 1.0 and warning is None
    assert rect == pytest.approx([40.0, 15.0, 200.0, 100.0])
    s, rect, warning = place_rect_for({'x': 0.0, 'y': 0.0, 'width': 90.0, 'height': 45.0}, box)
    assert s == pytest.approx(0.5) and warning is None
    assert rect == pytest.approx([-5.0, -2.5, 100.0, 50.0])
    _s, _rect, warning = place_rect_for({'x': 0.0, 'y': 0.0, 'width': 90.0, 'height': 90.0}, box)
    assert warning is not None
    ## the new art grew wider (e.g. a legend) but kept its height: stay at 100%, warn
    s, rect, warning = place_rect_for({'x': 50.0, 'y': 20.0, 'width': 85.0, 'height': 90.0}, box)
    assert s == 1.0 and 'width changed' in warning
    assert rect == pytest.approx([40.0, 15.0, 200.0, 100.0])


def _query(matches: List[Dict[str, Any]], inspected: List[Dict[str, Any]]) -> DocQuery:
    return DocQuery(path=Path('master.pdf'), nodes=build_nodes(matches, inspected), links=[], check={})


def test_plan_migration_picks_visible_panel_and_purges_hidden_copies(tmp_path: Path) -> None:
    fig = _fig(tmp_path, purge_hidden_containing=('.svg',))
    matches = [_match(10, 'panel_a.svg', [1]), _match(11, 'panel_a.svg', [1]), _match(12, 'panel_a.svg_PROGRAMMATIC', [1]), _match(13, 'inner.svg', [1, 12]),
               _match(20, 'panel_b.svg', [1]), _match(30, 'keep_me.svg', [2]), _match(31, 'panel_b.svg', [2])]
    inspected = [_node(1, 'Layer 2', kind='Layer'), _node(2, 'Templates', kind='Layer', visible=False),
                 _node(10, 'panel_a.svg', bounds=(1.0, 2.0, 100.0, 50.0)), _node(11, 'panel_a.svg', visible=False, locked=True), _node(12, 'panel_a.svg_PROGRAMMATIC', visible=False),
                 _node(13, 'inner.svg', visible=False), _node(20, 'panel_b.svg', bounds=(0.0, 60.0, 100.0, 50.0)), _node(30, 'keep_me.svg'), _node(31, 'panel_b.svg')]
    box = PanelBox(100.0, 50.0, 0.0, 0.0, 100.0, 50.0)
    plan = plan_migration(fig, _query(matches, inspected), {'panel_a': box, 'panel_b': box}, {'panel_a': Path('a.pdf'), 'panel_b': Path('b.pdf')})
    assert [(p.slot, p.source_id) for p in plan.placements] == [('A', 10), ('B', 20)]
    assert plan.placements[0].rect == pytest.approx([1.0, 2.0, 100.0, 50.0])
    ## 13 sits inside 12, so only 12 is deleted; 30/31 are under a hidden layer but not hidden themselves: kept
    assert sorted(plan.delete_ids) == [10, 11, 12, 20]


def test_plan_migration_refuses_ambiguous_panels(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    matches = [_match(10, 'panel_a.svg', [1]), _match(11, 'panel_a.svg', [1]), _match(20, 'panel_b.svg', [1])]
    inspected = [_node(1, 'L', kind='Layer'), _node(10, 'panel_a.svg'), _node(11, 'panel_a.svg'), _node(20, 'panel_b.svg')]
    box = PanelBox(100.0, 50.0, 0.0, 0.0, 100.0, 50.0)
    with pytest.raises(ValueError, match='expected exactly 1 visible object, found 2'):
        plan_migration(fig, _query(matches, inspected), {'panel_a': box, 'panel_b': box}, {'panel_a': Path('a.pdf'), 'panel_b': Path('b.pdf')})


def test_plan_migration_skips_slots_already_migrated(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    matches = [_match(5, 'slot:A', [1]), _match(5, 'slot:A', [1]), _match(6, 'slot:B', [1])]
    inspected = [_node(1, 'L', kind='Layer'), _node(5, 'slot:A', kind='Placed Document'), _node(6, 'slot:B', kind='Placed Document')]
    plan = plan_migration(fig, _query(matches, inspected), {}, {})
    assert plan.already_migrated == ['A', 'B'] and not plan.placements and not plan.delete_ids


@pytest.mark.parametrize('field,value', [('master', 'C:/real/Figures/Artboard 4.pdf'), ('master', 'figures/../Artboard 4.pdf'), ('inputs', '../Figures/UneditedSources/X/Inputs')])
def test_manifest_refuses_paths_outside_sandbox(tmp_path: Path, field: str, value: str) -> None:
    fig = {'key': 'f', 'master': 'figures/m.pdf', 'inputs': 'figures/I', 'slot': [{'name': 'A', 'file': 'a'}]}
    fig[field] = value
    with pytest.raises(SandboxError, match='outside the sandbox'):
        parse_manifest({'figure': [fig]}, path=tmp_path / 'figure_manifest.toml')


def test_manifest_refuses_reports_outside_root(tmp_path: Path) -> None:
    fig = {'key': 'f', 'master': 'figures/m.pdf', 'inputs': 'figures/I', 'slot': [{'name': 'A', 'file': 'a'}]}
    with pytest.raises(SandboxError):
        parse_manifest({'reports_dir': '../elsewhere', 'figure': [fig]}, path=tmp_path / 'figure_manifest.toml')


def test_resolve_inputs_folder_checks_sandbox(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    _touch(fig.inputs / '2026-12-08', 'panel_a.svg', 'panel_b.svg')
    assert resolve_inputs_folder(fig, sandbox=tmp_path).name == '2026-12-08'
    with pytest.raises(SandboxError):
        resolve_inputs_folder(fig, sandbox=tmp_path / 'figures')


def test_placement_options_top_left_only_at_100pct() -> None:
    link = {'pageWidth': 224.74, 'pageHeight': 136.69}
    assert placement_options_for({'x': 357.8, 'y': 162.4, 'width': 224.74, 'height': 136.69}, link) == TOP_LEFT_100
    assert placement_options_for({'x': 0.0, 'y': 0.0, 'width': 112.37, 'height': 68.3}, link) == {'preserve': 'transforms'}
    assert placement_options_for(None, link) == {'preserve': 'transforms'}
