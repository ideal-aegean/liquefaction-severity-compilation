"""Run every analysis script in order, each in its own process.

    uv run python run_all.py            # all six (about 30 min)
    uv run python run_all.py 02 05      # only the scripts named
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = sorted(HERE.glob("0[0-9]_*.py"))

wanted = sys.argv[1:]
for script in SCRIPTS:
    if wanted and not any(script.name.startswith(w) for w in wanted):
        continue
    print(f"── {script.name}", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, script.name], cwd=HERE, check=True)
    print(f"   {time.time() - t0:.0f} s", flush=True)
