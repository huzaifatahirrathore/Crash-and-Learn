"""Make the school simulator importable from training/.

The school files live in simulation/ and are never copied or edited. Importing this
module adds simulation/ and simulation/gym/ to Python's search path, so that
`import env_simulation` works from any folder (Windows venv or Docker).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = REPO_ROOT / "simulation"
GYM_DIR = SIM_DIR / "gym"
MAPS_DIR = SIM_DIR / "maps"

for _p in (GYM_DIR, SIM_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
