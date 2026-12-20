#!/usr/bin/env python3
"""Export the canonical consolidated fixed-protocol results for all six methods."""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root=Path(__file__).resolve().parents[2]
    raise SystemExit(subprocess.call([sys.executable,str(root/"collect_fixed_results.py"),*sys.argv[1:]],cwd=root))
