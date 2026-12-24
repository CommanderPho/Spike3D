"""Offline tests for copy_dropbox_figures.py: working masters are copied or kept, Inputs are not mirrored."""

from __future__ import annotations

import os
import time
from pathlib import Path

from copy_dropbox_figures import sync


def _write(p: Path, text: str, mtime: float) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8')
    os.utime(p, (mtime, mtime))


def test_sync_copies_masters_and_does_not_mirror_inputs(tmp_path: Path) -> None:
    src, dst = tmp_path / 'Figures', tmp_path / 'pilot'
    t_old, t_new = time.time() - 7200, time.time() - 600
    inputs = Path('UneditedSources/Figure 4/Inputs/2026-12-09')
    _write(src / 'Artboard 4.pdf', 'real master', t_old)
    _write(src / inputs / 'panel.svg', 'new svg (notebook re-ran)', t_new)
    _write(dst / 'Artboard 4.pdf', 'migrated pilot master', time.time())

    log = sync(src, dst)

    assert (dst / 'Artboard 4.pdf').read_text() == 'migrated pilot master' and log['kept'] == ['Artboard 4.pdf']
    assert not (dst / inputs / 'panel.svg').exists()

    log = sync(src, dst, refresh=True)
    assert (dst / 'Artboard 4.pdf').read_text() == 'real master' and log['replaced'] == ['Artboard 4.pdf']


def test_sync_allows_dest_inside_source(tmp_path: Path) -> None:
    src = tmp_path / 'Figures'
    dst = src / 'LinkedFiguresPilot'
    _write(src / 'Artboard 4.pdf', 'real master', time.time() - 60)
    log = sync(src, dst)
    assert (dst / 'Artboard 4.pdf').read_text() == 'real master' and log['copied'] == ['Artboard 4.pdf']


def test_sync_dry_run_writes_nothing(tmp_path: Path) -> None:
    src, dst = tmp_path / 'Figures', tmp_path / 'pilot'
    _write(src / 'Artboard 4.pdf', 'real master', time.time() - 60)
    log = sync(src, dst, dry_run=True)
    assert log['copied'] == ['Artboard 4.pdf']
    assert not dst.exists()
