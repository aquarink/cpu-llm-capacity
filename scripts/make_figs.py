#!/usr/bin/env python3
"""Generate publication-quality figures from LLM benchmark CSVs."""
import csv, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/private/tmp/claude-501/s/137882505877/scratchpad"

# colorblind-safe (Okabe-Ito)
C = {"llama3.1:8b": "#D55E00", "qwen2.5:3b": "#0072B2",
     "before": "#999999", "after": "#009E73"}
plt.rcParams.update({
    "font.size": 11, "font.family": "DejaVu Sans",
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300,
})

def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def agg(rows, model, field):
    """return dict concurrency -> (mean, std) over reps"""
    d = defaultdict(list)
    for r in rows:
        if r["model"] == model:
            d[int(r["concurrency"])].append(float(r[field]))
    out = {}
    for c, vals in d.items():
        out[c] = (st.mean(vals), st.pstdev(vals) if len(vals) > 1 else 0.0)
    return dict(sorted(out.items()))

before = load(f"{OUT}/bench-before-np1.csv")
after  = load(f"{OUT}/bench-after-np4.csv")
sat    = load(f"{OUT}/bench-saturation-np4.csv")

# ---------- FIG 1: before/after aggregate throughput (grouped bars) ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
for ax, model in zip(axes, ["llama3.1:8b", "qwen2.5:3b"]):
    b = agg(before, model, "agg_tok_s")
    a = agg(after,  model, "agg_tok_s")
    cs = sorted(set(b) & set(a))
    x = np.arange(len(cs)); w = 0.38
    ax.bar(x - w/2, [b[c][0] for c in cs], w, label="Sebelum (NP=1)", color=C["before"])
    ax.bar(x + w/2, [a[c][0] for c in cs], w, label="Sesudah (NP=4)", color=C["after"])
    for i, c in enumerate(cs):
        ax.text(i + w/2, a[c][0] + 0.6, f"{a[c][0]:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{c}" for c in cs])
    ax.set_xlabel("Jumlah permintaan serentak")
    ax.set_ylabel("Throughput agregat (token/d)")
    ax.set_title(model)
    ax.legend(frameon=False, fontsize=9)
fig.suptitle("Dampak tuning NUM_PARALLEL terhadap throughput agregat", y=1.02, fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_throughput_beforeafter.png", bbox_inches="tight")
plt.close(fig)

# ---------- FIG 2: before/after TTFT (lines) ----------
fig, ax = plt.subplots(figsize=(7, 4.3))
for model, ls in [("llama3.1:8b", "-"), ("qwen2.5:3b", "--")]:
    b = agg(before, model, "ttft_s"); a = agg(after, model, "ttft_s")
    cs = sorted(set(b) & set(a))
    ax.plot(cs, [b[c][0] for c in cs], ls, marker="o", color=C["before"],
            label=f"{model} — sebelum")
    ax.plot(cs, [a[c][0] for c in cs], ls, marker="s", color=C["after"],
            label=f"{model} — sesudah")
ax.axhline(5, color="red", lw=1, alpha=0.6)
ax.text(1, 5.4, "SLO TTFT = 5 d", color="red", fontsize=9)
ax.set_xlabel("Jumlah permintaan serentak")
ax.set_ylabel("Time-to-first-token / TTFT (detik)")
ax.set_title("TTFT sebelum vs sesudah tuning")
ax.set_xticks([1, 2, 4, 8])
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_ttft_beforeafter.png", bbox_inches="tight")
plt.close(fig)

# ---------- FIG 3: saturation throughput with error bars ----------
fig, ax = plt.subplots(figsize=(7, 4.3))
for model in ["llama3.1:8b", "qwen2.5:3b"]:
    a = agg(sat, model, "agg_tok_s")
    cs = list(a)
    ax.errorbar(cs, [a[c][0] for c in cs], yerr=[a[c][1] for c in cs],
                marker="o", capsize=3, color=C[model], label=model)
ax.axvline(4, color="black", lw=1, ls=":", alpha=0.6)
ax.text(4.2, 15, "NUM_PARALLEL = 4", rotation=90, fontsize=9, va="bottom")
ax.set_xscale("log", base=2); ax.set_xticks([1,2,4,8,16,32])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("Jumlah permintaan serentak (skala log2)")
ax.set_ylabel("Throughput agregat (token/d)")
ax.set_title("Kurva saturasi: throughput plateau di titik NUM_PARALLEL")
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_saturation_throughput.png", bbox_inches="tight")
plt.close(fig)

# ---------- FIG 4: saturation TTFT & p50 latency ----------
fig, ax = plt.subplots(figsize=(7, 4.3))
for model, ls in [("llama3.1:8b", "-"), ("qwen2.5:3b", "--")]:
    t = agg(sat, model, "ttft_s")
    cs = list(t)
    ax.plot(cs, [t[c][0] for c in cs], ls, marker="o", color=C[model],
            label=f"{model} — TTFT")
ax.axhline(5, color="red", lw=1, alpha=0.6)
ax.text(1, 6, "SLO TTFT = 5 d", color="red", fontsize=9)
ax.set_xscale("log", base=2); ax.set_xticks([1,2,4,8,16,32])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("Jumlah permintaan serentak (skala log2)")
ax.set_ylabel("TTFT (detik)")
ax.set_title("Degradasi latensi di luar titik saturasi")
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/fig4_saturation_ttft.png", bbox_inches="tight")
plt.close(fig)

print("OK figures written:")
for n in ["fig1_throughput_beforeafter", "fig2_ttft_beforeafter",
          "fig3_saturation_throughput", "fig4_saturation_ttft"]:
    print(" ", f"{OUT}/{n}.png")
