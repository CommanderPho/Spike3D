#!/usr/bin/env python3
"""Cross-platform `git pull` for Spike3D sibling repos (NeuroPy, pyPhoCoreHelpers, pyPhoPlaceCellAnalysis, Spike3D).

Python equivalent of `scripts/unix/repos_pull_changes.sh`.

Usage:
    python scripts/repos_pull_changes.py
    python scripts/repos_pull_changes.py --workenv-root /path/to/Spike3DWorkEnv
    # or with SPIKE3D_REPO_ROOT exported (preferred on GL/Lab):
    #   export SPIKE3D_REPO_ROOT=...
    #   python scripts/repos_pull_changes.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_HELPERS_DIR = Path(__file__).resolve().parent.joinpath('helpers')
if str(_HELPERS_DIR) not in sys.path:
    sys.path.insert(0, str(_HELPERS_DIR))

from git_helpers import GitHelpers  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='git pull Spike3D sibling repos (cross-platform repos_pull_changes.sh).')
    parser.add_argument('--workenv-root', type=str, default=None, help='Parent of Spike3D/NeuroPy/... (default: SPIKE3D_REPO_ROOT or derived from this script path).')
    parser.add_argument('--check', action='store_true', help='Exit non-zero if any git pull fails.')
    args = parser.parse_args(argv)
    results = GitHelpers.pull_sibling_repos(workenv_root=args.workenv_root, check=bool(args.check))
    failed = [(name, code) for name, code in results if code != 0]
    if failed and args.check:
        return 1
    if failed:
        print(f'WARN: {len(failed)} repo(s) did not pull cleanly: {failed}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
