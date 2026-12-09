"""sim_path.py — make the school's simulator importable from training/.

The simulator lives in ../simulation/ (env_simulation.py + its gym/ engine).
Python only imports from folders listed in sys.path, so we add them here.

Usage (first line of any training script, before importing env_simulation):
    import sim_path  # noqa: F401
    import env_simulation
"""

import os
import sys

# Paths are computed from THIS file's location, not the current folder,
# so it works whether you run from /repo, /repo/training, or anywhere else.
TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TRAINING_DIR)
SIM_DIR = os.path.join(REPO_ROOT, "simulation")
GYM_DIR = os.path.join(SIM_DIR, "gym")      # F1TENTH engine (f110_gym)
MAPS_DIR = os.path.join(SIM_DIR, "maps")

for _p in (SIM_DIR, GYM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Side effect of having simulation/ on sys.path: its folder "simulation/gym/" (which
# only holds f110_gym) becomes importable as an empty namespace package named "gym".
# stable-baselines3 does `try: import gym` when saving a model, finds that empty
# folder, then crashes on gym.__version__. The real OpenAI gym is not installed and
# the simulator never imports it, so declare it absent: `import gym` then raises a
# clean ImportError, which SB3 handles.
if "gym" not in sys.modules:
    import importlib.util as _ilu
    _spec = _ilu.find_spec("gym")
    if _spec is not None and _spec.origin is None and all(
            os.path.abspath(p).startswith(SIM_DIR) for p in (_spec.submodule_search_locations or [])):
        sys.modules["gym"] = None
