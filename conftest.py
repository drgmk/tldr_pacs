"""Put the flat module folder (src/) on sys.path for the test suite.

The pipeline modules live in src/ and use flat imports (``import db_access``);
this makes them importable when pytest is run from the repo root.
"""

import os
import sys

_SRC = os.path.join(os.path.dirname(__file__), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
