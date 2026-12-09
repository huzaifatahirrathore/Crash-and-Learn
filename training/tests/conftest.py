"""Let tests import our training modules (weather, features, ...) and the simulator."""
import sys
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parent.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import sim_path  # noqa: E402,F401
