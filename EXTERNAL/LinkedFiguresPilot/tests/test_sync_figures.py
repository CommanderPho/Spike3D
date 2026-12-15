"""Offline tests for copy_dropbox_figures.py: inputs mirror the source, migrated pilot masters survive, stale PDFs are set aside."""

from __future__ import annotations

import os
import time
from pathlib import Path

from copy_dropbox_figures import sync


def _write(p: Path, text: str, mtime: float) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8')
    os.utime(p, (mtime, mtime))


def test_sync_mirrors_inputs_keeps_masters_and_parks_stale_pdfs(tmp_path: Path) -> None:
    src, dst = tmp_path / 'Figures', tmp_path / 'pilot'
    t_old, t_new = time.time() - 7200, time.time() - 600
    inputs = Path('UneditedSources/Figure 4/Inputs/2026-12-09')
    _write(src / 'Artboard 4.pdf', 'real master', t_old)
    _write(src / inputs / 'panel.svg', 'new svg (notebook re-ran)', t_new)
    _write(src / inputs / 'notebook.pdf', 'pdf written by the notebook', t_new)
    ## the pilot: a migrated master, the old panel SVG, and the PDF the pipeline built from it (newer mtime than the new SVG)
    _write(dst / 'Artboard 4.pdf', 'migrated pilot master', time.time())
    _write(dst / inputs / 'panel.svg', 'old svg', t_old)
    _write(dst / inputs / 'panel.pdf', 'pdf built from the old svg', time.time())
    _write(dst / inputs / 'notebook.pdf', 'old notebook pdf', t_old)

    log = sync(src, dst, n_dates=2)

    assert (dst / 'Artboard 4.pdf').read_text() == 'migrated pilot master' and log['kept'] == ['Artboard 4.pdf']
    assert (dst / inputs / 'panel.svg').read_text() == 'new svg (notebook re-ran)'
    assert (dst / inputs / 'notebook.pdf').read_text() == 'pdf written by the notebook'
    assert not (dst / inputs / 'panel.pdf').exists() and log['stale_pdfs'] == [(inputs / 'panel.pdf').as_posix()]
    parked = list((dst / '_replaced').rglob('panel.pdf'))
    assert len(parked) == 1 and parked[0].read_text() == 'pdf built from the old svg'

    log = sync(src, dst, n_dates=2, refresh=True)
    assert (dst / 'Artboard 4.pdf').read_text() == 'real master' and log['replaced'] == ['Artboard 4.pdf']


def test_sync_dry_run_writes_nothing(tmp_path: Path) -> None:
    src, dst = tmp_path / 'Figures', tmp_path / 'pilot'
    inputs = Path('UneditedSources/F/Inputs/2026-12-09')
    _write(src / inputs / 'panel.svg', 'new', time.time() - 60)
    _write(dst / inputs / 'panel.svg', 'old', time.time() - 7200)
    _write(dst / inputs / 'panel.pdf', 'derived', time.time())
    log = sync(src, dst, n_dates=2, dry_run=True)
    assert log['replaced'] and log['stale_pdfs']
    assert (dst / inputs / 'panel.svg').read_text() == 'old' and (dst / inputs / 'panel.pdf').exists() and not (dst / '_replaced').exists()
