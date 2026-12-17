# ==================================================================================================
# Setup file that pytest loads automatically before any test. It adds the project folder and
# the scripts folder to Python's search path, so tests can import frontdoor.* and the scripts.
# ==================================================================================================
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
