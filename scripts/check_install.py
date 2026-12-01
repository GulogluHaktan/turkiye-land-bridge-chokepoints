#!/usr/bin/env python3
"""Check that the Python packages are installed and that the derived event library is present."""
import importlib
import sys
from pathlib import Path

ok = True
for m in ("numpy", "pandas", "scipy", "matplotlib", "gymnasium", "stable_baselines3", "torch"):
    try:
        mod = importlib.import_module(m)
        print(f"{m:18s} {getattr(mod, '__version__', '?')}")
    except ImportError:
        print(f"{m:18s} MISSING"); ok = False
root = Path(__file__).resolve().parents[1]
lib = root / "lb" / "event_library_v3.csv"
print(f"event library      {'found' if lib.exists() else 'MISSING'} ({lib.relative_to(root)})")
raw = root / "realdata" / "chokepoints_daily.csv"
print(f"raw PortWatch data {'found' if raw.exists() else 'not downloaded (run scripts/download_portwatch.py)'}")
print("install OK" if ok and lib.exists() else "install INCOMPLETE")
sys.exit(0 if ok and lib.exists() else 1)
