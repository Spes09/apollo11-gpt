"""Build the ablation table (logs/results.md) and combined val-loss plot (logs/compare_val.png)
from logs/results.csv and the per-run logs/losses_<name>.csv files.

    python makemore/compare.py
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

LOGS = Path(__file__).resolve().parent.parent / "logs"
BIGRAM_VAL = 2.618

rows = {}
with open(LOGS / "results.csv", newline="") as f:
    for r in csv.DictReader(f):
        rows[r["name"]] = r  # a re-run of the same name replaces the earlier row

cols = ["name", "n_layer", "block_size", "dropout", "params_M", "final_train", "final_val", "best_val", "minutes"]
lines = ["| " + " | ".join(cols + ["gap"]) + " |", "|" + "---|" * (len(cols) + 1)]
for name in sorted(rows):
    r = rows[name]
    gap = float(r["final_val"]) - float(r["final_train"])
    lines.append("| " + " | ".join(r[c] for c in cols) + f" | {gap:.3f} |")
table = "\n".join(lines)
(LOGS / "results.md").write_text(table + f"\n\nBigram baseline val loss: {BIGRAM_VAL}\n", encoding="utf-8")
print(table)

for name in sorted(rows):
    path = LOGS / f"losses_{name}.csv"
    if not path.exists():
        continue
    with open(path, newline="") as f:
        data = list(csv.DictReader(f))
    plt.plot([int(d["step"]) for d in data], [float(d["val"]) for d in data], label=name)
plt.axhline(BIGRAM_VAL, ls="--", color="gray", label="bigram val")
plt.ylim(1.4, 2.8)
plt.legend()
plt.title("Validation loss by run")
plt.xlabel("Step")
plt.ylabel("Val loss")
plt.savefig(LOGS / "compare_val.png", dpi=150)
print("saved logs/results.md and logs/compare_val.png")
