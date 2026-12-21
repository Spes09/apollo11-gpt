"""Rerun every configuration behind the results table, then rebuild the table and plot.

    python scripts/reproduce.py      # about 2 hours on a consumer GPU

Needs data/train.txt and data/val.txt (committed). Re-running a name overwrites its
logs/ files and the comparison uses the latest row per name in logs/results.csv.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RUNS = [
    ("l4_b32", []),
    ("l2_b32", ["--n_layer", "2"]),
    ("l6_b32", ["--n_layer", "6"]),
    ("l4_b64", ["--block_size", "64"]),
    ("l4_b128", ["--block_size", "128"]),
    ("l4_b64_bs8", ["--block_size", "64", "--batch_size", "8"]),
    ("l4_b128_bs4", ["--block_size", "128", "--batch_size", "4"]),
]

for name, flags in RUNS:
    print(f"== {name}", flush=True)
    subprocess.run(
        [sys.executable, str(ROOT / "makemore" / "tiny_gpt.py"), "--name", name, *flags],
        check=True,
    )

subprocess.run([sys.executable, str(ROOT / "makemore" / "compare.py")], check=True)
