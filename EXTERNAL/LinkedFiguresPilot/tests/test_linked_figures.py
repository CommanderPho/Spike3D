"""Offline unit tests for the linked-panel figure pipeline (manifest, dated inputs, migration planning, verification)."""

from __future__ import annotations

import copy
import os
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

import linked_figures as lf
from linked_figures import (TOP_LEFT_100, DocQuery, FigureSpec, PanelBox, SandboxError, SlotSpec, build_nodes, check_folder, check_published, conflicted_copies,
                            date_warnings, effective_visible, missing_slot_files, on_artboard, parse_manifest, place_rect_for, placement_options_for, plan_migration,
                            resolve_inputs_folder, select_inputs, swap_into_place, unslotted_files, validate_panel, verify_master)

SVG = '<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect width="5" height="5"/></svg>'
PDF = b'%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n'


def _fig(tmp_path: Path, **kw: Any) -> FigureSpec:
    slots = (SlotSpec('A', 'panel_a', 'panel_a.svg'), SlotSpec('B', 'panel_b', 'panel_b.svg'))
    return FigureSpec(key='figX', master=tmp_path / 'master.pdf', inputs=tmp_path / 'Inputs', slots=slots, **kw)


def _touch(folder: Path, *names: str, age_s: float = 3600.0) -> None:
    """Write valid panel files (``age_s`` seconds old) into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    t = time.time() - age_s
    for n in names:
        p = folder.joinpath(n)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == '.pdf':
            p.write_bytes(PDF)
        else:
            p.write_text(SVG if p.suffix == '.svg' else 'x', encoding='utf-8')
        os.utime(p, (t, t))
    ## END for n in names...


# ----------------------------------------------------------------------------------------------------------------------
# Manifest
# ----------------------------------------------------------------------------------------------------------------------

def _one_fig(**over: Any) -> Dict[str, Any]:
    fig = {'key': 'f', 'master': 'm.pdf', 'inputs': 'I', 'slot': [{'name': 'A', 'file': 'a'}]}
    fig.update(over)
    return fig


def test_parse_manifest_resolves_paths_in_the_tree(tmp_path: Path) -> None:
    data = {'reports_dir': 'reports', 'figure': [{'key': 'figS8', 'master': 'Sources/figS8.pdf', 'inputs': 'Sources/Inputs', 'published': 'figS8.pdf', 'ignore_files': ['c'],
                                                  'slot': [{'name': 'S8a', 'file': 'a', 'legacy_name': 'a', 'legacy_kind': 'Group'}]}]}
    m = parse_manifest(data, path=tmp_path / 'figure_manifest.toml')
    fig = m.select(['figS8'])[0]
    assert m.tree == 'testing' and m.sandbox == tmp_path / 'figures'
    assert fig.master == tmp_path / 'figures' / 'Sources' / 'figS8.pdf'
    assert fig.inputs == tmp_path / 'figures' / 'Sources' / 'Inputs'
    assert fig.published_name == 'figS8.pdf'
    assert fig.slots[0].object_name == 'slot:S8a' and fig.slots[0].legacy_kind == 'Group'
    assert m.reports_dir == tmp_path / 'reports'
    assert m.final_dir == tmp_path / 'figures' / '_final'
    with pytest.raises(KeyError):
        m.select(['nope'])


def test_parse_manifest_selects_tree(tmp_path: Path) -> None:
    real = tmp_path / 'RealFigures'
    data = {'default_tree': 'testing', 'trees': {'testing': 'figures', 'deploy': str(real)}, 'figure': [_one_fig()]}
    assert parse_manifest(data, path=tmp_path / 'm.toml').select()[0].master == tmp_path / 'figures' / 'm.pdf'
    m = parse_manifest(data, path=tmp_path / 'm.toml', tree='deploy')
    assert m.tree == 'deploy' and m.select()[0].master == real / 'm.pdf' and m.final_dir == real / '_final'
    with pytest.raises(KeyError):
        parse_manifest(data, path=tmp_path / 'm.toml', tree='nope')


def test_parse_manifest_static_figures(tmp_path: Path) -> None:
    m = parse_manifest({'figure': [{'key': 's', 'master': 's.pdf', 'static': True}]}, path=tmp_path / 'm.toml')
    fig = m.select()[0]
    assert fig.static and fig.inputs is None and fig.slots == ()
    with pytest.raises(AssertionError, match='no \\[\\[figure.slot\\]\\]'):
        parse_manifest({'figure': [{'key': 's', 'master': 's.pdf'}]}, path=tmp_path / 'm.toml')
    with pytest.raises(AssertionError, match='static but lists slots'):
        parse_manifest({'figure': [_one_fig(static=True)]}, path=tmp_path / 'm.toml')


def test_parse_manifest_hold(tmp_path: Path) -> None:
    m = parse_manifest({'figure': [_one_fig(hold='layout changed'), _one_fig(key='g')]}, path=tmp_path / 'm.toml')
    held, live = m.select()
    assert held.hold == 'layout changed' and not held.relinked and held.slots
    assert live.relinked
    with pytest.raises(AssertionError, match='on hold'):
        lf.update(None, m, held)  # never reaches the CLI


def test_parse_manifest_rejects_duplicate_slots(tmp_path: Path) -> None:
    data = {'figure': [_one_fig(slot=[{'name': 'A', 'file': 'a'}, {'name': 'A', 'file': 'b'}])]}
    with pytest.raises(AssertionError):
        parse_manifest(data, path=tmp_path / 'm.toml')


@pytest.mark.parametrize('field,value', [('master', 'C:/real/Figures/Artboard 4.pdf'), ('master', '../Artboard 4.pdf'), ('inputs', '../../Figures/UneditedSources/X/Inputs'),
                                         ('published', '../figS8.pdf')])
def test_manifest_refuses_paths_outside_sandbox(tmp_path: Path, field: str, value: str) -> None:
    with pytest.raises(SandboxError, match='outside the sandbox'):
        parse_manifest({'figure': [_one_fig(**{field: value})]}, path=tmp_path / 'figure_manifest.toml')


def test_manifest_refuses_reports_outside_root(tmp_path: Path) -> None:
    with pytest.raises(SandboxError):
        parse_manifest({'reports_dir': '../elsewhere', 'figure': [_one_fig()]}, path=tmp_path / 'figure_manifest.toml')


def test_shipped_manifest_parses_in_both_trees() -> None:
    for tree in ('testing', 'deploy'):
        m = lf.load_manifest(tree=tree)
        keys = [f.key for f in m.figures]
        assert keys == ['fig1', 'fig2', 'fig3', 'fig4', 'fig5', 'figS1', 'figS2', 'figS3', 'figS4', 'figS6', 'figS7', 'figS8']


# ----------------------------------------------------------------------------------------------------------------------
# Dated inputs: complete, valid, settled
# ----------------------------------------------------------------------------------------------------------------------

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


def test_resolve_inputs_folder_checks_sandbox(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    _touch(fig.inputs / '2026-12-08', 'panel_a.svg', 'panel_b.svg')
    assert resolve_inputs_folder(fig, sandbox=tmp_path).name == '2026-12-08'
    with pytest.raises(SandboxError):
        resolve_inputs_folder(fig, sandbox=tmp_path / 'figures')


def test_unsettled_folder_is_skipped_with_a_warning(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    _touch(fig.inputs / '2026-12-08', 'panel_a.svg', 'panel_b.svg', age_s=3600)
    _touch(fig.inputs / '2026-12-09', 'panel_a.svg', 'panel_b.svg', age_s=10)  # the notebook is still writing
    choice = select_inputs(fig, settle_seconds=300)
    assert choice.folder.name == '2026-12-08'
    assert choice.skipped and choice.skipped[0][0] == '2026-12-09' and 'still changing' in choice.skipped[0][1]
    assert any('2026-12-09' in w for w in choice.warnings)
    assert select_inputs(fig, settle_seconds=0).folder.name == '2026-12-09'
    with pytest.raises(FileNotFoundError, match='still changing'):
        select_inputs(fig, '2026-12-09', settle_seconds=300)


def test_pipeline_pdfs_do_not_unsettle_a_folder(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    folder = fig.inputs / '2026-12-09'
    _touch(folder, 'panel_a.svg', 'panel_b.svg', age_s=3600)
    _touch(folder, 'panel_a.pdf', '.panel_b.converting.pdf', age_s=1)  # written by this pipeline just now
    assert check_folder(folder, fig, settle_seconds=300).settled


def test_empty_newer_folder_is_skipped_quietly(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    _touch(fig.inputs / '2026-12-08', 'panel_a.svg', 'panel_b.svg')
    (fig.inputs / '2026-12-09').mkdir(parents=True)
    choice = select_inputs(fig)
    assert choice.folder.name == '2026-12-08' and choice.skipped == [('2026-12-09', 'empty')]
    assert not [w for w in choice.warnings if 'not used' in w]


def test_truncated_panel_makes_a_folder_unusable(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    _touch(fig.inputs / '2026-12-08', 'panel_a.svg', 'panel_b.svg')
    _touch(fig.inputs / '2026-12-09', 'panel_a.svg', 'panel_b.svg')
    (fig.inputs / '2026-12-09' / 'panel_b.svg').write_text(SVG[:60], encoding='utf-8')
    choice = select_inputs(fig)
    assert choice.folder.name == '2026-12-08' and 'unreadable' in choice.skipped[0][1]


def test_validate_panel(tmp_path: Path) -> None:
    _touch(tmp_path, 'ok.svg', 'ok.pdf')
    assert validate_panel(tmp_path / 'ok.svg') is None and validate_panel(tmp_path / 'ok.pdf') is None
    (tmp_path / 'empty.svg').write_text('')
    (tmp_path / 'html.svg').write_text('<html></html>')
    (tmp_path / 'cut.pdf').write_bytes(PDF[:20])
    (tmp_path / 'nohead.pdf').write_bytes(b'garbage %%EOF')
    assert validate_panel(tmp_path / 'empty.svg') == 'empty file'
    assert 'not <svg>' in validate_panel(tmp_path / 'html.svg')
    assert 'truncated' in validate_panel(tmp_path / 'cut.pdf')
    assert 'header' in validate_panel(tmp_path / 'nohead.pdf')


def test_date_warnings(tmp_path: Path) -> None:
    folder = tmp_path / '2026-12-04'
    written_dec7 = time.mktime((2026, 12, 7, 12, 0, 0, 0, 0, -1))
    assert any('last written on 2026-12-07' in w for w in date_warnings(folder, written_dec7, today=date(2026, 12, 9)))
    assert date_warnings(folder, time.mktime((2026, 12, 4, 23, 0, 0, 0, 0, -1)), today=date(2026, 12, 9)) == []
    assert any('after today' in w for w in date_warnings(tmp_path / '2026-12-10', None, today=date(2026, 12, 9)))


def test_unslotted_files_skips_ignored_and_hidden(tmp_path: Path) -> None:
    fig = _fig(tmp_path, ignore_files=('panel_c',))
    folder = fig.inputs / '2026-12-09'
    _touch(folder, 'panel_a.svg', 'panel_a.pdf', 'panel_b.svg', 'panel_c.svg', 'panel_d.svg', '.panel_e.converting.pdf', 'notes.txt')
    assert unslotted_files(folder, fig) == ['panel_d']


def test_slot_files_may_sit_in_subfolders(tmp_path: Path) -> None:
    fig = FigureSpec(key='f5', master=tmp_path / 'm.pdf', inputs=tmp_path / 'Inputs', slots=(SlotSpec('G', 'by_animal/gor01'),))
    _touch(fig.inputs / '2026-12-09', 'by_animal/gor01.svg')
    assert select_inputs(fig).folder.name == '2026-12-09'


# ----------------------------------------------------------------------------------------------------------------------
# Reading a master / migration planning
# ----------------------------------------------------------------------------------------------------------------------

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


def test_on_artboard() -> None:
    boards = [{'x': 0.0, 'y': 0.0, 'width': 468.0, 'height': 576.0}]
    assert on_artboard({'x': 87.1, 'y': 1.9, 'width': 207.0, 'height': 13.9}, boards)
    assert not on_artboard({'x': 484.2, 'y': 32.1, 'width': 54.4, 'height': 48.3}, boards)
    assert on_artboard({'x': -22.5, 'y': -46.6, 'width': 522.8, 'height': 211.2}, boards)  # spills over the edge: still on it
    assert on_artboard({'x': 999.0, 'y': 0.0, 'width': 1.0, 'height': 1.0}, [])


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


def _query(matches: List[Dict[str, Any]], inspected: List[Dict[str, Any]], artboards: Optional[List[Dict[str, float]]] = None) -> DocQuery:
    return DocQuery(path=Path('master.pdf'), nodes=build_nodes(matches, inspected), links=[], check={}, artboards=artboards or [])


BOX = PanelBox(100.0, 50.0, 0.0, 0.0, 100.0, 50.0)
PDFS = {'panel_a': Path('a.pdf'), 'panel_b': Path('b.pdf')}


def test_plan_migration_picks_visible_panel_and_purges_hidden_copies(tmp_path: Path) -> None:
    fig = _fig(tmp_path, purge_hidden_containing=('.svg',))
    matches = [_match(10, 'panel_a.svg', [1]), _match(11, 'panel_a.svg', [1]), _match(12, 'panel_a.svg_PROGRAMMATIC', [1]), _match(13, 'inner.svg', [1, 12]),
               _match(20, 'panel_b.svg', [1]), _match(30, 'keep_me.svg', [2]), _match(31, 'panel_b.svg', [2])]
    inspected = [_node(1, 'Layer 2', kind='Layer'), _node(2, 'Templates', kind='Layer', visible=False),
                 _node(10, 'panel_a.svg', bounds=(1.0, 2.0, 100.0, 50.0)), _node(11, 'panel_a.svg', visible=False, locked=True), _node(12, 'panel_a.svg_PROGRAMMATIC', visible=False),
                 _node(13, 'inner.svg', visible=False), _node(20, 'panel_b.svg', bounds=(0.0, 60.0, 100.0, 50.0)), _node(30, 'keep_me.svg'), _node(31, 'panel_b.svg')]
    plan = plan_migration(fig, _query(matches, inspected), {'panel_a': BOX, 'panel_b': BOX}, PDFS)
    assert [(p.slot, p.source_id) for p in plan.placements] == [('A', 10), ('B', 20)]
    assert plan.placements[0].rect == pytest.approx([1.0, 2.0, 100.0, 50.0])
    ## 13 sits inside 12, so only 12 is deleted; 30/31 are under a hidden layer but not hidden themselves: kept
    assert sorted(plan.delete_ids) == [10, 11, 12, 20]


def test_plan_migration_refuses_ambiguous_panels(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    matches = [_match(10, 'panel_a.svg', [1]), _match(11, 'panel_a.svg', [1]), _match(20, 'panel_b.svg', [1])]
    inspected = [_node(1, 'L', kind='Layer'), _node(10, 'panel_a.svg'), _node(11, 'panel_a.svg'), _node(20, 'panel_b.svg')]
    with pytest.raises(ValueError, match='expected exactly 1 visible object, found 2'):
        plan_migration(fig, _query(matches, inspected), {'panel_a': BOX, 'panel_b': BOX}, PDFS)


def test_plan_migration_prefers_the_copy_on_the_artboard(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    boards = [{'x': 0.0, 'y': 0.0, 'width': 468.0, 'height': 576.0}]
    matches = [_match(10, 'panel_a.svg', [1]), _match(11, 'panel_a.svg', [1]), _match(20, 'panel_b.svg', [1])]
    inspected = [_node(1, 'L', kind='Layer'), _node(10, 'panel_a.svg', bounds=(87.0, 2.0, 100.0, 50.0)), _node(11, 'panel_a.svg', bounds=(484.0, 32.0, 100.0, 50.0)),
                 _node(20, 'panel_b.svg', bounds=(0.0, 60.0, 100.0, 50.0))]
    plan = plan_migration(fig, _query(matches, inspected, boards), {'panel_a': BOX, 'panel_b': BOX}, PDFS)
    assert [(p.slot, p.source_id) for p in plan.placements] == [('A', 10), ('B', 20)]
    assert any('off the artboard' in w for w in plan.warnings) and 11 not in plan.delete_ids


def test_plan_migration_warns_when_the_only_panel_is_off_the_artboard(tmp_path: Path) -> None:
    fig = FigureSpec(key='figS2', master=tmp_path / 'm.pdf', inputs=tmp_path / 'I', slots=(SlotSpec('W', 'panel_a', 'panel_a.svg'),))
    boards = [{'x': 0.0, 'y': 0.0, 'width': 468.0, 'height': 576.0}]
    q = _query([_match(10, 'panel_a.svg', [1])], [_node(1, 'L', kind='Layer'), _node(10, 'panel_a.svg', bounds=(499.6, 34.7, 100.0, 50.0))], boards)
    plan = plan_migration(fig, q, {'panel_a': BOX}, {'panel_a': Path('a.pdf')})
    assert [p.source_id for p in plan.placements] == [10]
    assert any('does not print' in w for w in plan.warnings)


def test_plan_migration_legacy_kind_separates_same_named_objects(tmp_path: Path) -> None:
    fig = FigureSpec(key='figS4', master=tmp_path / 'm.pdf', inputs=tmp_path / 'I', slots=(SlotSpec('A', 'panel_a', 'a', 'Group'),))
    matches = [_match(13, 'a', [327]), _match(1521, 'a', [1520])]
    inspected = [_node(327, 'SubfigureLetters', kind='Layer'), _node(1520, '2026-10-19', kind='Layer'), _node(13, 'a', kind='Type', bounds=(9.1, 4.0, 6.7, 13.4)),
                 _node(1521, 'a', kind='Group', bounds=(-22.5, -46.6, 100.0, 50.0))]
    plan = plan_migration(fig, _query(matches, inspected), {'panel_a': BOX}, {'panel_a': Path('a.pdf')})
    assert [p.source_id for p in plan.placements] == [1521]
    fig_no_kind = FigureSpec(key='figS4', master=tmp_path / 'm.pdf', inputs=tmp_path / 'I', slots=(SlotSpec('A', 'panel_a', 'a'),))
    with pytest.raises(ValueError, match='found 2'):
        plan_migration(fig_no_kind, _query(matches, inspected), {'panel_a': BOX}, {'panel_a': Path('a.pdf')})


def test_plan_migration_skips_slots_already_migrated(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    matches = [_match(5, 'slot:A', [1]), _match(5, 'slot:A', [1]), _match(6, 'slot:B', [1])]
    inspected = [_node(1, 'L', kind='Layer'), _node(5, 'slot:A', kind='Placed Document'), _node(6, 'slot:B', kind='Placed Document')]
    plan = plan_migration(fig, _query(matches, inspected), {}, {})
    assert plan.already_migrated == ['A', 'B'] and not plan.placements and not plan.delete_ids


def test_placement_options_top_left_only_at_100pct() -> None:
    link = {'pageWidth': 224.74, 'pageHeight': 136.69}
    assert placement_options_for({'x': 357.8, 'y': 162.4, 'width': 224.74, 'height': 136.69}, link) == TOP_LEFT_100
    assert placement_options_for({'x': 0.0, 'y': 0.0, 'width': 112.37, 'height': 68.3}, link) == {'preserve': 'transforms'}
    assert placement_options_for(None, link) == {'preserve': 'transforms'}


# ----------------------------------------------------------------------------------------------------------------------
# Verification with a fake vectorcraft-cli
# ----------------------------------------------------------------------------------------------------------------------

class FakeClient:
    """Answers the read-only commands ``query_document`` sends, from a list of objects with optional links."""

    def __init__(self, objects: List[Dict[str, Any]], artboards: Optional[List[Dict[str, float]]] = None) -> None:
        self.objects = objects  ## {id, name, kind, visible, bounds, path(ancestors), link: {path, status, pageWidth}}
        self.artboards = artboards or [{'x': 0.0, 'y': 0.0, 'width': 468.0, 'height': 576.0}]
        self.calls: List[Any] = []

    def run(self, *, input: Any = None, commands=(), exports=(), scale: float = 1.0, ppi=None) -> List[Dict[str, Any]]:
        self.calls.append((input, list(commands), list(exports)))
        steps = []
        for cmd, params in commands:
            if cmd == 'document.find':
                ms = [{'id': o['id'], 'name': o['name'], 'kind': o['kind'], 'path': o.get('path', [])} for o in self.objects if params['name'] in o['name']]
                res: Any = {'matches': ms, 'total': len(ms)}
            elif cmd == 'links.list':
                res = {'links': [{'id': o['id'], 'name': o['name'], 'linked': True, 'document': True, **o['link']} for o in self.objects if o.get('link')]}
            elif cmd == 'links.check':
                rows = [{'name': o['name'], 'path': o['link']['path'], 'status': o['link'].get('status', 'ok'), 'ids': [o['id']]} for o in self.objects if o.get('link')]
                res = {'links': rows, 'missing': sum(r['status'] == 'missing' for r in rows), 'modified': sum(r['status'] == 'modified' for r in rows)}
            elif cmd == 'document.inspect':
                ids = params.get('ids') or []
                res = {'artboards': self.artboards, 'nodes': [{k: o[k] for k in ('id', 'name', 'kind', 'visible', 'bounds')} for o in self.objects if o['id'] in ids]}
            else:
                raise AssertionError(f'unexpected command {cmd} (a read-only path must not write)')
            steps.append({'step': 'cmd', 'result': res})
        ## END for cmd, params in commands...
        return steps


def _slot_obj(nid: int, name: str, path: Path, *, status: str = 'ok', visible: bool = True) -> Dict[str, Any]:
    return {'id': nid, 'name': name, 'kind': 'Placed Document', 'visible': visible, 'path': [1], 'bounds': {'x': 0.0, 'y': 0.0, 'width': 100.0, 'height': 50.0},
            'link': {'path': str(path), 'status': status, 'pageWidth': 100.0}}


LAYER = {'id': 1, 'name': 'L', 'kind': 'Layer', 'visible': True, 'bounds': {'x': 0.0, 'y': 0.0, 'width': 468.0, 'height': 576.0}}


def test_verify_master_flags_links_outside_the_tree_and_stale_links(tmp_path: Path) -> None:
    tree = tmp_path / 'figures'
    fig = _fig(tree)
    inside, outside = tree / 'Inputs' / '2026-12-09' / 'panel_a.pdf', tmp_path / 'elsewhere' / 'panel_b.pdf'
    client = FakeClient([LAYER, _slot_obj(5, 'slot:A', inside), _slot_obj(6, 'slot:B', outside, status='modified')])
    result = verify_master(client, tree / 'master.pdf', fig, sandbox=tree)
    assert not result['ok']
    assert any('outside the sandbox' in p for p in result['problems'])
    assert any("'slot:B' link is modified" in p for p in result['problems'])
    assert not any("'slot:A'" in p for p in result['problems'])


def test_verify_master_other_links_missing_is_a_problem_modified_a_warning(tmp_path: Path) -> None:
    fig = _fig(tmp_path)
    img = lambda nid, status: {'id': nid, 'name': f'img{nid}', 'kind': 'Image', 'visible': True, 'path': [1], 'bounds': LAYER['bounds'], 'link': {'path': f'C:/x/img{nid}.png', 'status': status}}
    client = FakeClient([LAYER, _slot_obj(5, 'slot:A', tmp_path / 'a.pdf'), _slot_obj(6, 'slot:B', tmp_path / 'b.pdf'), img(7, 'modified'), img(8, 'missing')])
    result = verify_master(client, tmp_path / 'master.pdf', fig)
    assert result['problems'] == ["link 'img8' is missing: 'C:/x/img8.png'"]
    assert len(result['warnings']) == 1 and 'img7' in result['warnings'][0]


def test_update_leaves_a_current_figure_alone(tmp_path: Path) -> None:
    tree = tmp_path / 'figures'
    data = {'figure': [{'key': 'figX', 'master': 'master.pdf', 'inputs': 'Inputs', 'slot': [{'name': 'A', 'file': 'panel_a'}, {'name': 'B', 'file': 'panel_b'}]}]}
    manifest = parse_manifest(data, path=tmp_path / 'figure_manifest.toml')
    fig = manifest.select()[0]
    folder = tree / 'Inputs' / '2026-12-09'
    _touch(folder, 'panel_a.pdf', 'panel_b.pdf')  # notebook-written PDFs: used as is
    (tree / 'master.pdf').write_bytes(PDF)
    client = FakeClient([LAYER, _slot_obj(5, 'slot:A', folder / 'panel_a.pdf'), _slot_obj(6, 'slot:B', folder / 'panel_b.pdf')])
    result = lf.update(client, manifest, fig)
    assert result['result'] == 'up-to-date' and 'backup' not in result
    assert not (tree / '_BAK').exists()
    assert set(result['panels']) == {'A', 'B'} and len(result['panels']['A']['sha256']) == 64


def test_update_never_steps_back_to_an_older_folder(tmp_path: Path) -> None:
    tree = tmp_path / 'figures'
    data = {'figure': [{'key': 'figX', 'master': 'master.pdf', 'inputs': 'Inputs', 'slot': [{'name': 'A', 'file': 'panel_a'}, {'name': 'B', 'file': 'panel_b'}]}]}
    manifest = parse_manifest(data, path=tmp_path / 'figure_manifest.toml')
    fig = manifest.select()[0]
    old, new = tree / 'Inputs' / '2026-12-08', tree / 'Inputs' / '2026-12-09'
    _touch(old, 'panel_a.pdf', 'panel_b.pdf', age_s=3600)
    _touch(new, 'panel_a.pdf', 'panel_b.pdf', age_s=10)  # the notebook is rewriting today's folder right now
    (tree / 'master.pdf').write_bytes(PDF)
    client = FakeClient([LAYER, _slot_obj(5, 'slot:A', new / 'panel_a.pdf'), _slot_obj(6, 'slot:B', new / 'panel_b.pdf')])
    result = lf.update(client, manifest, fig, settle_seconds=300)
    assert result['result'] == 'kept' and result['inputs'].endswith('2026-12-08')
    assert any('newer than the newest usable folder' in w for w in result['input_warnings'])
    assert lf.linked_input_date(fig, str(new / 'panel_a.pdf')) == '2026-12-09'
    assert lf.linked_input_date(fig, str(tmp_path / 'elsewhere' / 'x.pdf')) is None


# ----------------------------------------------------------------------------------------------------------------------
# Writing into the real tree safely
# ----------------------------------------------------------------------------------------------------------------------

def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f'cannot create symlinks here: {e}')


def test_swap_into_place_keeps_a_symlinked_master_a_symlink(tmp_path: Path) -> None:
    real = tmp_path / 'UneditedSources' / 'figS8.pdf'
    real.parent.mkdir()
    real.write_bytes(b'old')
    published = tmp_path / 'figS8.pdf'
    _symlink_or_skip(published, real)
    fig = FigureSpec(key='figS8', master=published, inputs=None, slots=(), static=True, published=published)
    assert fig.master_file == real.resolve()
    tmp = real.parent / '.figS8.updating.pdf'
    tmp.write_bytes(b'new')
    out = swap_into_place(tmp, fig)
    assert out == real.resolve() and real.read_bytes() == b'new'
    assert published.is_symlink() and published.read_bytes() == b'new'
    assert check_published(fig) == []


def test_check_published_flags_a_link_to_the_wrong_file(tmp_path: Path) -> None:
    master, other = tmp_path / 'm.pdf', tmp_path / 'other.pdf'
    master.write_bytes(b'm')
    other.write_bytes(b'o')
    published = tmp_path / 'pub.pdf'
    _symlink_or_skip(published, other)
    fig = FigureSpec(key='f', master=master, inputs=None, slots=(), static=True, published=published)
    assert check_published(fig) and 'not the master' in check_published(fig)[0]
    absent = FigureSpec(key='f', master=master, inputs=None, slots=(), static=True, published=tmp_path / 'absent.pdf')
    assert check_published(absent) == []


def test_conflicted_copies(tmp_path: Path) -> None:
    master = tmp_path / 'Artboard 4.pdf'
    master.write_bytes(b'x')
    (tmp_path / "Artboard 4 (Pho's conflicted copy 2026-12-09).pdf").write_bytes(b'y')
    (tmp_path / 'Artboard 40.pdf').write_bytes(b'z')
    assert conflicted_copies(master) == ["Artboard 4 (Pho's conflicted copy 2026-12-09).pdf"]


def test_gui_guard_refuses_unless_forced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lf, 'gui_running', lambda: True)
    with pytest.raises(lf.GuiOpenError):
        lf.ensure_gui_closed(force=False)
    with pytest.warns(UserWarning):
        lf.ensure_gui_closed(force=True)
    monkeypatch.setattr(lf, 'gui_running', lambda: False)
    lf.ensure_gui_closed(force=False)


# ----------------------------------------------------------------------------------------------------------------------
# Labels: panel letters and axis labels kept around a slot
# ----------------------------------------------------------------------------------------------------------------------

class LabelDoc:
    """A tiny editable document behind the vectorcraft-cli commands the label code sends. ``file.saveCopy`` stores its state under the file name."""

    def __init__(self, objects: List[Dict[str, Any]], height: float = 100.0) -> None:
        self.files: Dict[str, Any] = {'master.pdf': (objects, height)}

    def run(self, *, input: Any = None, commands=(), exports=(), scale: float = 1.0, ppi=None) -> List[Dict[str, Any]]:
        objs, height = copy.deepcopy(self.files[Path(input).name])
        selected: List[Any] = []
        steps = []
        for cmd, params in commands:
            by_id = {o['id']: o for o in objs}
            res: Any = {}
            if cmd == 'document.find':
                res = {'matches': [{'id': o['id'], 'name': o['name'], 'kind': o['kind'], 'path': o['path']} for o in objs if params['name'] in o['name']]}
            elif cmd == 'links.list':
                res = {'links': [{'id': o['id'], 'name': o['name'], 'linked': True, **o['link']} for o in objs if o.get('link')]}
            elif cmd == 'links.check':
                res = {'links': [{'name': o['name'], 'path': o['link']['path'], 'status': 'ok', 'ids': [o['id']]} for o in objs if o.get('link')]}
            elif cmd == 'document.inspect':
                res = {'artboards': [{'x': 0.0, 'y': 0.0, 'width': 468.0, 'height': height}],
                       'nodes': [{**by_id[i], 'children': [o for o in objs if o['path'][-1:] == [i]]} for i in params.get('ids') or []]}
            elif cmd == 'object.setProps':
                for i in params['ids']:
                    by_id[i].update({k: v for k, v in params.items() if k != 'ids'})
            elif cmd == 'text.setText':
                by_id[params['id']]['text'] = params['text']
            elif cmd == 'object.move':
                for i in params['ids']:
                    by_id[i]['bounds']['x'] += params['dx']
                    by_id[i]['bounds']['y'] += params['dy']
            elif cmd == 'layer.move':
                assert params['copy']
                new = {**copy.deepcopy(by_id[params['ids'][0]]), 'id': max(by_id) + 1, 'path': [params['target']]}
                objs.append(new)
                res = {'ids': [new['id']]}
            elif cmd == 'select.set':
                selected = params['ids']
            elif cmd == 'object.setBounds':
                for i in selected:
                    by_id[i]['bounds'] = {k: params[k] for k in ('x', 'y', 'width', 'height')}
            elif cmd == 'artboard.setProps':
                height = params['height']
            elif cmd == 'file.saveCopy':
                self.files[Path(params['path']).name] = copy.deepcopy((objs, height))
            elif cmd != 'links.placementOptions':
                raise AssertionError(f'unexpected command {cmd}')
            steps.append({'step': 'cmd', 'result': res})
        ## END for cmd, params in commands...
        return steps


SUM_STEM = 'Figure5_sum_across_animals_soft_Pr_LongShort'
PLACED = (('a', 2, 5.0, 28.0, 13.4), ('b', 2, 70.0, 28.0, 13.4), ('xlabel', 3, 30.0, 71.0, 9.0))


def _label_fig(tmp_path: Path) -> FigureSpec:
    def label(name: str, text: str, layer: str, dx: float, dy: float, anchor: str = 'top') -> lf.LabelSpec:
        return lf.LabelSpec(name=name, text=text, layer=layer, slot='A', dx=dx, dy=dy, anchor=anchor, when_files=(SUM_STEM,))
    return FigureSpec(key='figX', master=tmp_path / 'master.pdf', inputs=tmp_path / 'Inputs', slots=(SlotSpec('A', SUM_STEM),),
                      labels=(label('a', 'a', 'Letters', -5.0, 8.0), label('b', 'b', 'Letters', 60.0, 8.0), label('xlabel', 'Track Position', 'Axis', 20.0, 1.0, 'bottom')))


def _label_objects(stem: str = SUM_STEM, labels: Any = PLACED) -> List[Dict[str, Any]]:
    layers = [{'id': nid, 'name': name, 'kind': 'Layer', 'visible': True, 'path': [], 'bounds': {'x': 0.0, 'y': 0.0, 'width': 1.0, 'height': 1.0}}
              for nid, name in ((1, 'Layer 2'), (2, 'Letters'), (3, 'Axis'))]
    slot = {'id': 5, 'name': 'slot:A', 'kind': 'Placed Document', 'visible': True, 'path': [1], 'bounds': {'x': 10.0, 'y': 20.0, 'width': 100.0, 'height': 50.0},
            'link': {'path': f'E:\\Figures\\Inputs\\2026-12-25\\{stem}.pdf', 'status': 'ok', 'pageWidth': 100.0}}
    texts = [{'id': 20 + i, 'name': n, 'kind': 'Type', 'visible': True, 'path': [p], 'bounds': {'x': x, 'y': y, 'width': 6.0, 'height': h}} for i, (n, p, x, y, h) in enumerate(labels)]
    return layers + [slot] + texts


def test_labels_in_place_verify_clean(tmp_path: Path) -> None:
    result = lf.verify_labels(LabelDoc(_label_objects()), Path('master.pdf'), _label_fig(tmp_path))
    assert result['ok'] and set(result['labels']) == {'a', 'b', 'xlabel'}


def test_labels_missing_or_cropped_are_problems(tmp_path: Path) -> None:
    doc = LabelDoc(_label_objects(labels=PLACED[1:]), height=75.0)
    problems = lf.verify_labels(doc, Path('master.pdf'), _label_fig(tmp_path))['problems']
    assert any("missing label 'a'" in p for p in problems)
    assert any("'xlabel' runs 5.0 pt past the bottom" in p for p in problems)


def test_apply_labels_recreates_and_repositions(tmp_path: Path) -> None:
    fig = _label_fig(tmp_path)
    doc = LabelDoc(_label_objects(labels=(('a', 2, 50.0, 90.0, 13.4), PLACED[2])))  # "a" was dragged away, "b" deleted
    summary = lf.apply_labels(doc, Path('master.pdf'), Path('out.pdf'), fig)
    assert summary['created'] == ['b'] and summary['bottom'] == pytest.approx(80.0)
    assert lf.verify_labels(doc, Path('out.pdf'), fig)['ok']
    assert next(o for o in doc.files['out.pdf'][0] if o['name'] == 'b')['text'] == 'b'
    assert not lf.verify_labels(doc, Path('master.pdf'), fig)['ok']  # the input itself is not rewritten


def test_labels_are_hidden_for_another_mosaic_and_come_back(tmp_path: Path) -> None:
    fig = _label_fig(tmp_path)
    doc = LabelDoc(_label_objects('Figure5_by_animal_soft_Pr_LongShort'))
    assert len(lf.verify_labels(doc, Path('master.pdf'), fig)['problems']) == 3
    lf.apply_labels(doc, Path('master.pdf'), Path('out.pdf'), fig)
    assert lf.verify_labels(doc, Path('out.pdf'), fig)['ok']
    next(o for o in doc.files['out.pdf'][0] if o['id'] == 5)['link']['path'] = f'E:\\x\\{SUM_STEM}.pdf'
    lf.apply_labels(doc, Path('out.pdf'), Path('back.pdf'), fig)
    assert lf.verify_labels(doc, Path('back.pdf'), fig)['ok'] and all(o['visible'] for o in doc.files['back.pdf'][0])


def test_losing_every_label_of_a_layer_fails_verify_master(tmp_path: Path) -> None:
    fig = _label_fig(tmp_path)
    doc = LabelDoc(_label_objects(labels=PLACED[2:]))  # no letter left to copy the style from
    lf.apply_labels(doc, Path('master.pdf'), Path('out.pdf'), fig)
    problems = verify_master(doc, Path('out.pdf'), fig)['problems']
    assert [p for p in problems if 'missing label' in p] == ["[figX] missing label 'a' on layer 'Letters'", "[figX] missing label 'b' on layer 'Letters'"]


def test_manifest_labels_parse_and_reject_bad_ones(tmp_path: Path) -> None:
    label = {'name': 'a', 'text': 'a', 'layer': 'L', 'slot': 'A', 'dx': 1, 'dy': 2, 'when_files': ['x']}
    fig = parse_manifest({'figure': [_one_fig(label=[label])]}, path=tmp_path / 'm.toml').select()[0]
    assert fig.labels == (lf.LabelSpec(name='a', text='a', layer='L', slot='A', dx=1.0, dy=2.0, when_files=('x',)),)
    for bad, why in (({'slot': 'nope'}, 'unknown slots'), ({'anchor': 'left'}, 'anchor')):
        with pytest.raises(AssertionError, match=why):
            parse_manifest({'figure': [_one_fig(label=[{**label, **bad}])]}, path=tmp_path / 'm.toml')


def test_fig5_layout_keeps_shipped_labels_and_makes_room_for_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fig = lf.layout_figure(lf.load_manifest().select(['fig5'])[0], figures_config_dict={'Figure 5': {'export_type': 'across_all_animals'}})
    assert [l.name for l in fig.labels] == ['a', 'b', 'c', 'd', 'xlabel_pre', 'xlabel_post']
    sizes = {'F5_by_animal': (450.054, 316.8), 'F5_legend': (93.459, 16.823), 'F5_endcap_legend': (159.016, 16.921)}
    objects = [{'id': i, 'name': n, 'kind': 'Layer', 'visible': True, 'path': [], 'bounds': {'x': 0.0, 'y': 0.0, 'width': 1.0, 'height': 1.0}} for i, n in ((2, 'SubfigureLetters'), (3, 'AxisLabels'))]
    for i, slot in enumerate(fig.slots):
        pdf = tmp_path / f'{slot.file}.pdf'
        pdf.write_bytes(PDF)
        objects.append({'id': 10 + i, 'name': slot.object_name, 'kind': 'Placed Document', 'visible': True, 'path': [], 'bounds': {'x': 0.0, 'y': 0.0, 'width': 9.0, 'height': 9.0},
                        'link': {'path': str(pdf), 'status': 'ok'}})
    ## END for i, slot in enumerate(fig.slots)...
    for i, l in enumerate(fig.labels):
        objects.append({'id': 20 + i, 'name': l.name, 'kind': 'Type', 'visible': True, 'path': [2 if l.layer == 'SubfigureLetters' else 3], 'bounds': {'x': 0.0, 'y': 0.0, 'width': 6.0, 'height': 9.024}})
    page_of = {s.file: sizes[s.name] for s in fig.slots}
    monkeypatch.setattr(lf, 'panel_box', lambda client, pdf: PanelBox(*page_of[pdf.stem], 0.0, 0.0, *page_of[pdf.stem]))
    doc = LabelDoc(objects)
    summary = lf.apply_fig5_layout(doc, Path('master.pdf'), Path('out.pdf'), fig)
    assert lf.verify_labels(doc, Path('out.pdf'), fig)['ok']
    assert summary['artboard'][1] == pytest.approx(355.34, abs=0.05) == doc.files['out.pdf'][1]
