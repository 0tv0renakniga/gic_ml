#!/usr/bin/env python3
from __future__ import annotations

import runpy
import sys
from pathlib import Path


if __name__ == "__main__":
    this_dir = str(Path(__file__).resolve().parent)
    if this_dir in sys.path:
        sys.path.remove(this_dir)
    target = Path(__file__).resolve().parents[2] / "features" / "engineering.py"
    runpy.run_path(str(target), run_name="__main__")
