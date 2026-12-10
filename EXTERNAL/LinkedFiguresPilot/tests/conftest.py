"""Make the pilot module (and the VectorCraft bridge it reuses) importable from tests."""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parents[1]
for _p in (_HERE, _HERE.parent.joinpath('VectorCraft_Scripting', 'src')):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
