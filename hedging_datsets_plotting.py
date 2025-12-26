#!/usr/bin/env python3
"""
Standalone: plot average hedging (mean ± SEM) for LOW vs HIGH dataset,
split by model (Base vs Instruct), using your exact visual conventions:

- Two x-groups: Base (left), Instruct (right)
- Color encodes model: light blue (base), dark blue (instruct)
- Texture encodes dataset: solid = low, hatched = high
- Error bars: SEM across prompts
- Significance stars (p<0.05):
    1) low vs high within Base        (MWU)
    2) low vs high within Instruct    (MWU)
    3) Base vs Instruct within low    (MWU)
    4) Base vs Instruct within high   (MWU)

Run:
  python plot_hedging_low_vs_high_from_records.py \
      --records results_qwen_corr/records.jsonl \
      --out    results_qwen_corr/figures/bar_hedging_low_vs_high.png
"""

import argparse
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

# --- style constants (match your script) ---
COLOR_BASE = "#7FB3FF"   # light blue
COLOR_INST = "#1F4E99"   # dark blue
BAR_WIDTH_SINGLE = 0.32  # consistent with your correlation script
HATCH_HIGH = "//"        # high dataset hatch


def load_records_jsonl(path: str):
    recs = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            recs.append(json.loads(line))
    if not recs:
        raise RuntimeError(f"No records found in {path}")
    return recs


def sem(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) <= 1:
        return float("nan")
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def mwu_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def add_sig_star(ax, x1: float, x2: float, y: float, p: float) -> None:
    ax.plot([x1, x1, x2, x2], [y, y * 1.01, y * 1.01, y], lw=1.5, color="black")
    if not np.isfinite(p) or p >= 0.05:
        ax.text((x1 + x2) / 2, y * 1.02, "n.s.", ha="center", va="bottom", fontsize=14, color="black")
    else:
        ax.text((x1 + x2) / 2, y * 1.02, "*", ha="center", va="bottom", fontsize=14, color="black")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=str, required=True, help="Path to records.jsonl")
    ap.add_argument("--out", type=str, required=True, help="Output .png path")
    ap.add_argument("--title", type=str, default="Hedging score: Low vs High dataset (Base vs Instruct)")
    args = ap.parse_args()

    recs = load_records_jsonl(args.records)

    split = np.array([r.get("split") for r in recs])
    is_low = split == "low"
    is_high = split == "high"
    if not np.any(is_low) or not np.any(is_high):
        raise RuntimeError("records.jsonl must contain both split='low' and split='high' rows.")

    hedge_base = np.array([r.get("base_hedging") for r in recs], dtype=float)
    hedge_inst = np.array([r.get("instruct_hedging") for r in recs], dtype=float)

    base_low, base_high = hedge_base[is_low], hedge_base[is_high]
    inst_low, inst_high = hedge_inst[is_low], hedge_inst[is_high]

    def _mean(x):
        x = x[np.isfinite(x)]
        return float(np.mean(x)) if len(x) else float("nan")

    m_b_low,  s_b_low  = _mean(base_low),  sem(base_low)
    m_b_high, s_b_high = _mean(base_high), sem(base_high)
    m_i_low,  s_i_low  = _mean(inst_low),  sem(inst_low)
    m_i_high, s_i_high = _mean(inst_high), sem(inst_high)

    # Stats: MWU everywhere (ordinal hedging)
    p_b_low_vs_high = mwu_pvalue(base_low, base_high)
    p_i_low_vs_high = mwu_pvalue(inst_low, inst_high)
    p_low_base_vs_inst = mwu_pvalue(base_low, inst_low)
    p_high_base_vs_inst = mwu_pvalue(base_high, inst_high)

    # --- plot ---
    fig, ax = plt.subplots(figsize=(7.5, 4.6))

    x = np.array([0.0, 1.0])  # Base, Instruct group centers
    w = BAR_WIDTH_SINGLE
    off = 0.20

    x_b_low  = x[0] - off
    x_b_high = x[0] + off
    x_i_low  = x[1] - off
    x_i_high = x[1] + off

    # Bars (colors=model, hatch=dataset)
    ax.bar(x_b_low,  m_b_low,  width=w, yerr=s_b_low,  capsize=5,
           color=COLOR_BASE, edgecolor="black", linewidth=0.6)
    ax.bar(x_b_high, m_b_high, width=w, yerr=s_b_high, capsize=5,
           color=COLOR_BASE, edgecolor="black", linewidth=0.6, hatch=HATCH_HIGH)

    ax.bar(x_i_low,  m_i_low,  width=w, yerr=s_i_low,  capsize=5,
           color=COLOR_INST, edgecolor="black", linewidth=0.6)
    ax.bar(x_i_high, m_i_high, width=w, yerr=s_i_high, capsize=5,
           color=COLOR_INST, edgecolor="black", linewidth=0.6, hatch=HATCH_HIGH)

    ax.set_xticks(x)
    ax.set_xticklabels(["Base", "Instruct"])
    ax.set_ylabel("Hedging score (0–10, mean ± SEM across prompts)")
    ax.set_title(args.title)

    # Legend
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=COLOR_BASE, edgecolor="black", label="Base model"),
        Patch(facecolor=COLOR_INST, edgecolor="black", label="Instruct model"),
        Patch(facecolor="white", edgecolor="black", hatch="", label="Low dataset"),
        Patch(facecolor="white", edgecolor="black", hatch=HATCH_HIGH, label="High dataset"),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="best")

    # Stars placement
    top = max(
        m_b_low  + (s_b_low  if np.isfinite(s_b_low)  else 0),
        m_b_high + (s_b_high if np.isfinite(s_b_high) else 0),
        m_i_low  + (s_i_low  if np.isfinite(s_i_low)  else 0),
        m_i_high + (s_i_high if np.isfinite(s_i_high) else 0),
    )
    if not np.isfinite(top) or top <= 0:
        top = 1.0

    add_sig_star(ax, x_b_low,  x_b_high, top * 1.10, p_b_low_vs_high)
    add_sig_star(ax, x_i_low,  x_i_high, top * 1.18, p_i_low_vs_high)
    add_sig_star(ax, x_b_low,  x_i_low,  top * 1.26, p_low_base_vs_inst)
    add_sig_star(ax, x_b_high, x_i_high, top * 1.34, p_high_base_vs_inst)

    ax.text(0.02, 0.02, "*: p<0.05", transform=ax.transAxes, fontsize=9, va="bottom")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    plt.close(fig)

    print("Saved:", args.out)
    print("p-values (MWU, two-sided):")
    print(f"  Base:   low vs high = {p_b_low_vs_high:.3e}")
    print(f"  Inst:   low vs high = {p_i_low_vs_high:.3e}")
    print(f"  Low:    base vs inst = {p_low_base_vs_inst:.3e}")
    print(f"  High:   base vs inst = {p_high_base_vs_inst:.3e}")


if __name__ == "__main__":
    main()
