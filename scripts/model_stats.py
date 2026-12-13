#!/usr/bin/env python3
import csv, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/private/tmp/claude-501/s/137882505877/scratchpad"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans",
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 300})

rows = []
for p in ["bench-models-single.csv", "bench-models-llama32.csv"]:
    with open(f"{OUT}/{p}") as f:
        rows += list(csv.DictReader(f))

# params (approx, for table): model -> (params_B, size_GB)
PARAMS = {"gemma2:2b": (2.6, 1.6), "qwen2.5:3b": (3.1, 1.9),
          "llama3.2:latest": (3.2, 2.0), "phi4-mini": (3.8, 2.5),
          "llama3.1:8b": (8.0, 4.9)}
LABEL = {"llama3.2:latest": "llama3.2:3b"}

d = defaultdict(list)
for r in rows:
    if int(r["ok"]) >= 1 and float(r["per_req_tok_s"]) > 0:
        d[r["model"]].append(float(r["per_req_tok_s"]))

stats = {}
for m, v in d.items():
    stats[m] = (st.mean(v), st.pstdev(v) if len(v) > 1 else 0.0, st.median(v), len(v))

# order by mean decode asc
order = sorted(stats, key=lambda m: stats[m][0])
print(f"{'model':16} {'params_B':>8} {'size_GB':>7} {'mean':>6} {'std':>5} {'median':>6} {'n':>2}")
for m in order:
    mu, sd, md, n = stats[m]
    pb, sg = PARAMS.get(m, (0, 0))
    print(f"{LABEL.get(m,m):16} {pb:8.1f} {sg:7.1f} {mu:6.2f} {sd:5.2f} {md:6.2f} {n:2d}")

# ---- FIG 5: decode tok/s per model (horizontal bars, error bars) ----
fig, ax = plt.subplots(figsize=(7, 3.8))
y = np.arange(len(order))
mus = [stats[m][0] for m in order]
sds = [stats[m][1] for m in order]
labels = [f"{LABEL.get(m,m)}\n({PARAMS[m][0]:.0f}B · {PARAMS[m][1]:.1f}GB)" for m in order]
cols = plt.cm.viridis(np.linspace(0.15, 0.85, len(order)))
ax.barh(y, mus, xerr=sds, capsize=3, color=cols)
for i, mu in enumerate(mus):
    ax.text(mu + 0.2, i, f"{mu:.1f}", va="center", fontsize=9)
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel("Kecepatan decode single-stream (token/d)")
ax.set_title("Perbandingan model pada CPU (Xeon Gold 5218, tanpa GPU)")
ax.set_xlim(0, max(mus) * 1.18)
fig.tight_layout()
fig.savefig(f"{OUT}/fig5_model_comparison.png", bbox_inches="tight")
print("\nSAVED", f"{OUT}/fig5_model_comparison.png")
