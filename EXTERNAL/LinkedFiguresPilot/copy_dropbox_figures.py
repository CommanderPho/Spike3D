"""Copy the paper masters into the Dropbox working-master folder, so the live Figures tree is not rewritten.

Reads (never writes) the real ``Figures`` tree and mirrors, under the working folder with the same top-level names:
  * every master: each ``*.pdf`` at the top of ``Figures``, plus the notebook-written Figure S7 SVG when present.

Panel Inputs stay in ``Figures/UneditedSources/*/Inputs`` and are not copied. Masters the working tree has rewritten
(migrated / updated) are kept unless ``--refresh``. The notebook-written Figure S7 PDF/SVG are refreshed on each sync.
Replaced working masters are moved to ``_replaced/<timestamp>/`` rather than overwritten.

    python copy_dropbox_figures.py [--refresh] [--dry-run] [--source <Figures>] [--dest <working folder>]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

HERE: Path = Path(__file__).resolve().parent
DEFAULT_SOURCE: Path = Path('E:/Dropbox (Personal)/Active/Kamran Diba Lab/Pho-Kamran-Meetings/Pho Diba Paper 2023/Figures')
DEFAULT_DEST: Path = Path('E:/Dropbox (Personal)/Active/Kamran Diba Lab/Pho-Kamran-Meetings/Pho Diba Paper 2023/Figures/LinkedFiguresPilot')
NOTEBOOK_WRITTEN_MASTERS = {
    'figS7_HeuristicSubsequencesAlgorithm.pdf',
    'figS7_HeuristicSubsequencesAlgorithm.svg',
}


def master_copies(source: Path) -> Iterator[Tuple[Path, Path, str]]:
    """``(real source file, path relative to source, kind)`` for each master.

    Top-level ``*.pdf`` files are copied to the same top-level name. A leftover symlink is followed for the
    file contents, but the destination stays the listed top-level name. Figure S7 PDF/SVG are marked
    ``generated_master`` so a later notebook rewrite replaces the working copy.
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


def _same(a: Path, b: Path) -> bool:
    sa, sb = a.stat(), b.stat()
    return sa.st_size == sb.st_size and int(sa.st_mtime) == int(sb.st_mtime)


def sync(source: Path, dest: Path, *, n_dates: Optional[int] = 2, refresh: bool = False, dry_run: bool = False) -> Dict[str, List[str]]:
    source, dest = Path(source), Path(dest)
    src_real, dst_real = source.resolve(), dest.resolve()
    if dst_real == src_real or dst_real in src_real.parents:
        raise ValueError(f"source '{src_real}' and destination '{dst_real}' must not be the same folder, and the destination must not contain the source")
    stamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    log: Dict[str, List[str]] = {'copied': [], 'kept': [], 'unchanged': [], 'replaced': [], 'stale_pdfs': []}
    jobs = [(kind, s, r) for s, r, kind in master_copies(source)]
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
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)  ## reads src only
    ## END for _kind, src, rel in jobs...
    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        log_path = HERE.joinpath('_sync_log.json')
        history = json.loads(log_path.read_text(encoding='utf-8')) if log_path.is_file() else []
        history.append({'time': stamp, 'source': src_real.as_posix(), 'dest': dst_real.as_posix(), 'refresh': refresh, **log})
        log_path.write_text(json.dumps(history, indent=2), encoding='utf-8')
    return log


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--dest', type=Path, default=DEFAULT_DEST)
    parser.add_argument('--refresh', action='store_true', help='also replace working masters that differ from the paper masters, undoing migrations (old ones go to _replaced/)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    log = sync(args.source, args.dest, refresh=args.refresh, dry_run=args.dry_run)
    for k, v in log.items():
        print(f'{k}: {len(v)}')
        for item in v if k in ('kept', 'replaced') else []:
            print(f'    {item}')
    ## END for k, v in log.items()...
    return 0


if __name__ == '__main__':
    sys.exit(main())
