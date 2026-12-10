#!/usr/bin/env python3
"""Spike3D compatibility passthrough for PhoGlobusHelpers collected_outputs transfer.

Delegates to ``PhoGlobusHelpers/scripts/copy_collected_outputs.py`` (same CLI).

Examples:
    uv run python scripts/copy_collected_outputs.py
    uv run python scripts/copy_collected_outputs.py --filter "name:~*.csv,~*.h5,~*.png"
    uv run python scripts/copy_collected_outputs.py --export-csv EXTERNAL/outputs/files.csv
    uv run python scripts/copy_collected_outputs.py --login
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import List, Optional


def _load_upstream_main():
    import phoglobushelpers

    upstream = Path(phoglobushelpers.__file__).resolve().parents[2] / "scripts" / "copy_collected_outputs.py"
    if not upstream.is_file():
        raise FileNotFoundError(f"PhoGlobusHelpers upstream script not found: {upstream}")
    spec = importlib.util.spec_from_file_location("_phoglobushelpers_copy_collected_outputs", upstream)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load upstream script: {upstream}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def main(argv: Optional[List[str]] = None) -> int:
    return _load_upstream_main()(argv)


if __name__ == "__main__":
    raise SystemExit(main())
