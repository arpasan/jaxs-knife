"""Make the L2 directory importable as the grader package root."""

from __future__ import annotations

import sys
from pathlib import Path

L2 = Path(__file__).resolve().parent
if str(L2) not in sys.path:
    sys.path.insert(0, str(L2))
