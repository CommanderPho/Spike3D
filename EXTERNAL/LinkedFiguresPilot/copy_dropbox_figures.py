"""Copy the real paper figures into this pilot's ``figures/`` folder, so the pilot never touches the originals.

Reads (never writes) the real ``Figures`` tree and mirrors, under ``figures/`` with the same relative paths:
  * every master: each ``*.pdf`` at the top of ``Figures`` (copied to that same top-level name), plus the
    notebook-written Figure S7 SVG when it is present at the top of ``Figures``;
  * the newest ``--dates`` dated folders (``YYYY-MM-DD``) of every ``UneditedSources/*/Inputs``.

Inputs always mirror the source: they are the notebook's output and the pilot never edits them, so a changed input
replaces its pilot copy (and the panel PDF the pipeline built from the old SVG is set aside, to be rebuilt). Masters
the pilot has rewritten (migrated / updated) are kept unless ``--refresh``. The notebook-written Figure S7 PDF/SVG
are refreshed on each sync. Replaced pilot files are moved to
``figures/_replaced/<timestamp>/`` rather than overwritten. A ``figures/_sync_log.json`` records what came from where.

    python copy_dropbox_figures.py [--dates 2|all] [--refresh] [--dry-run] [--source <Figures>]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

HERE: Path = Path(__file__).resolve().parent
DEFAULT_SOURCE: Path = Path('E:/Dropbox (Personal)/Active/Kamran Diba Lab/Pho-Kamran-Meetings/Pho Diba Paper 2023/Figures')
DEFAULT_DEST: Path = HERE.joinpath('figures')
DATE_DIR_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
SKIP_NAMES = {'desktop.ini', 'thumbs.db', '.ds_store'}
NOTEBOOK_WRITTEN_MASTERS = {
    'figS7_HeuristicSubsequencesAlgorithm.pdf',
    'figS7_HeuristicSubsequencesAlgorithm.svg',
}


def master_copies(source: Path) -> Iterator[Tuple[Path, Path, str]]:
    """``(real source file, path relative to source, kind)`` for each master.

    Top-level ``*.pdf`` files are copied to the same top-level name. A leftover symlink is followed for the
    file contents, but the destination stays the listed top-level name. Figure S7 PDF/SVG are marked
    ``generated_master`` so a later notebook rewrite replaces the pilot copy.
    """
    seen: set = set()
    source_real = source.resolve()
    for entry in sorted(source.glob('*.pdf')):
        real = entry.resolve() if entry.exists() or entry.is_symlink() else entry
        rel = Path(entry.name)
        if rel in seen:
            continue
        seen.add(rel)
        kind = 'generated_master' if entry.name in NOTEBOOK_WRITTEN_MASTERS else 'master'
        yield real, rel, kind
    ## END for entry in sorted(source.glob('*.pdf'))...

    svg_name = 'figS7_HeuristicSubsequencesAlgorithm.svg'
    svg_entry = source.joinpath(svg_name)
    if svg_entry.exists() or svg_entry.is_symlink():
        real = svg_entry.resolve()
        try:
            real.relative_to(source_real)
        except ValueError:
            real = svg_entry
        rel = Path(svg_name)
        if rel not in seen:
            seen.add(rel)
            yield real, rel, 'generated_master'
    ## END if svg_entry.exists() or svg_entry.is_symlink()...


def _has_files(folder: Path) -> bool:
    return any(name.lower() not in SKIP_NAMES for _dp, _dn, names in os.walk(folder, followlinks=True) for name in names)


def input_copies(source: Path, n_dates: Optional[int]) -> Iterator[Tuple[Path, Path]]:
    """``(source file, path relative to source)`` for the files in the newest ``n_dates`` dated folders of each Inputs folder."""
    for inputs in sorted(source.joinpath('UneditedSources').glob('*/Inputs')):
        ## empty dated folders (a run that made the folder but exported nothing) don't count towards n_dates
        dated = sorted((d for d in inputs.iterdir() if d.is_dir() and DATE_DIR_RE.match(d.name) and _has_files(d)), key=lambda d: d.name, reverse=True)
        for d in dated[:n_dates] if n_dates is not None else dated:
            for dirpath, _dirnames, filenames in os.walk(d, followlinks=True):
                for name in sorted(filenames):
                    if name.lower() in SKIP_NAMES:
                        continue
                    src = Path(dirpath, name)  ## os.walk builds paths under `d`, so this mirrors the listed (not link-target) layout
                    yield src, src.relative_to(source)
            ## END for dirpath, ... in os.walk(...)
    ## END for inputs in ...


def _same(a: Path, b: Path) -> bool:
    sa, sb = a.stat(), b.stat()
    return sa.st_size == sb.st_size and int(sa.st_mtime) == int(sb.st_mtime)


def sync(source: Path, dest: Path, *, n_dates: Optional[int] = 2, refresh: bool = False, dry_run: bool = False) -> Dict[str, List[str]]:
    source, dest = Path(source), Path(dest)
    src_real, dst_real = source.resolve(), dest.resolve()
    if dst_real == src_real or src_real in dst_real.parents or dst_real in src_real.parents:
        raise ValueError(f"source '{src_real}' and destination '{dst_real}' must not contain each other")
    stamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    log: Dict[str, List[str]] = {'copied': [], 'kept': [], 'unchanged': [], 'replaced': [], 'stale_pdfs': []}
    jobs = [(kind, s, r) for s, r, kind in master_copies(source)] + [('input', s, r) for s, r in input_copies(source, n_dates)]
    def park(rel: Path) -> None:
        if not dry_run:
            parked = dest.joinpath('_replaced', stamp, rel)
            parked.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dest.joinpath(rel)), str(parked))

    for kind, src, rel in jobs:
        dst = dest.joinpath(rel)
        if dst.exists():
            if _same(src, dst):
                log['unchanged'].append(rel.as_posix())
                continue
            if kind == 'master' and not refresh:
                log['kept'].append(rel.as_posix())
                continue
            log['replaced'].append(rel.as_posix())
            park(rel)
        else:
            log['copied'].append(rel.as_posix())
        derived = rel.with_suffix('.pdf')
        if kind == 'input' and rel.suffix.lower() == '.svg' and dest.joinpath(derived).is_file() and not source.joinpath(derived).exists():
            log['stale_pdfs'].append(derived.as_posix())  ## built by the pipeline from the old SVG; copy2 keeps the source's
            park(derived)                                  ## older mtime, so it could otherwise look newer than the new SVG
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)  ## reads src only
    ## END for _kind, src, rel in jobs...
    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        log_path = dest.joinpath('_sync_log.json')
        history = json.loads(log_path.read_text(encoding='utf-8')) if log_path.is_file() else []
        history.append({'time': stamp, 'source': src_real.as_posix(), 'dates': n_dates, 'refresh': refresh, **log})
        log_path.write_text(json.dumps(history, indent=2), encoding='utf-8')
    return log


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--dest', type=Path, default=DEFAULT_DEST)
    parser.add_argument('--dates', default='2', help="newest N dated Inputs folders per figure, or 'all' (default 2)")
    parser.add_argument('--refresh', action='store_true', help='also replace pilot masters that differ from the source, undoing pilot migrations (old ones go to figures/_replaced/)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    n_dates = None if str(args.dates).lower() == 'all' else int(args.dates)
    log = sync(args.source, args.dest, n_dates=n_dates, refresh=args.refresh, dry_run=args.dry_run)
    for k, v in log.items():
        print(f'{k}: {len(v)}')
        for item in v if k in ('kept', 'replaced') else []:
            print(f'    {item}')
    ## END for k, v in log.items()...
    return 0


if __name__ == '__main__':
    sys.exit(main())
