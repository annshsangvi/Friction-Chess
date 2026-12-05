"""Makes the v2 modules importable (v3 reuses them unchanged).

Looks for ../v2 next to this folder, or the folder in $FRICTION_V2.
"""
import os
import sys
from pathlib import Path

_v2 = Path(os.environ.get("FRICTION_V2") or Path(__file__).resolve().parent.parent / "v2")
if not (_v2 / "friction_v2.py").is_file():
    raise ImportError(f"v2 folder not found at {_v2}; put v3 next to v2 or set FRICTION_V2")
if str(_v2) not in sys.path:
    sys.path.insert(0, str(_v2))
