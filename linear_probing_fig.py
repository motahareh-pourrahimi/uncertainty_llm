#!/usr/bin/env python3
"""
Plot probe performance across layers from probe_scores_by_layer.json.

Layer 0 is dropped (often degenerate / nan in TL probes).

You can choose:
  - --mode separate  : 4 figures (U-corr, U-r2, H-corr, H-r2)
  - --mode combined  : 2 figures (corr: U+H together, r2: U+H together)
  - --mode both      : save both sets (6 figures total)

Color encodes model:
  - Base:     light blue
  - Instruct: dark blue

Target encodes linestyle (combined mode only):
  - U (uncertainty): solid
  - H (hedging):     dashed

All plots: line + filled circle markers + legend.

Usage:
  python plot_probe_scores.py --json /path/to/probe_scores_by_layer.json --outdir /path/to/figs --mode separate
"""

import argparse
import json
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


BASE_COLOR = "#7DB7FF"      # light blue
INSTRUCT_COLOR = "#1F4E99"  # dark blue


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def load_scores(path: str) -> Dict:
    with open(path, "r") as f:
        return json.load(f)


def sorted_layers(d: Dict[str, Dict[str, float]]) -> List[int]:
    return sorted([int(k) for k in d.keys()])


def extract(scores: Dict, layer_list: List[int], key: str) -> Tuple[List[float], List[float]]:
    """Return (base_vals, instruct_vals) for the given metric key at each layer."""
    base_vals = [float(scores["base"][str(l)][key]) for l in layer_list]
    inst_vals = [float(scores["instruct"][str(l)][key]) for l in layer_list]
    return base_vals, inst_vals


def plot_two_models(
    layers: List[int],
    base_y: List[float],
    inst_y: List[float],
    title: str,
    ylabel: str,
    outpng: str,
) -> None:
    plt.figure(figsize=(8.5, 4.8))

    plt.plot(layers, base_y, marker="o", linestyle="-", label="Base", color=BASE_COLOR)
    plt.plot(layers, inst_y, marker="o", linestyle="-", label="Instruct", color=INSTRUCT_COLOR)

    plt.title(title)
    plt.xlabel("Layer")
    plt.ylabel(ylabel)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(outpng, dpi=200)
    plt.close()


def plot_two_models_two_targets(
    layers: List[int],
    base_u: List[float],
    inst_u: List[float],
    base_h: List[float],
    inst_h: List[float],
    title: str,
    ylabel: str,
    outpng: str,
) -> None:
    plt.figure(figsize=(8.5, 4.8))

    # U (solid)
    plt.plot(layers, base_u, marker="o", linestyle="-",  label="Base (U)",     color=BASE_COLOR)
    plt.plot(layers, inst_u, marker="o", linestyle="-",  label="Instruct (U)", color=INSTRUCT_COLOR)

    # H (dashed)
    plt.plot(layers, base_h, marker="o", linestyle="--", label="Base (H)",     color=BASE_COLOR)
    plt.plot(layers, inst_h, marker="o", linestyle="--", label="Instruct (H)", color=INSTRUCT_COLOR)

    plt.title(title)
    plt.xlabel("Layer")
    plt.ylabel(ylabel)
    plt.legend(frameon=False, ncols=2)
    plt.tight_layout()
    plt.savefig(outpng, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=str, required=True, help="Path to probe_scores_by_layer.json")
    ap.add_argument("--outdir", type=str, required=True, help="Directory to save figures")
    ap.add_argument(
        "--mode",
        type=str,
        default="separate",
        choices=["separate", "combined", "both"],
        help="separate=4 figs, combined=2 figs, both=all figs",
    )
    args = ap.parse_args()

    ensure_dir(args.outdir)
    scores = load_scores(args.json)

    # ---- layers (DROP layer 0) ----
    layers = sorted_layers(scores["base"])
    layers = [l for l in layers if l != 0]

    # Pull all series once
    base_u_corr, inst_u_corr = extract(scores, layers, "U_cv_corr")
    base_u_r2,   inst_u_r2   = extract(scores, layers, "U_cv_r2")
    base_h_corr, inst_h_corr = extract(scores, layers, "H_cv_corr")
    base_h_r2,   inst_h_r2   = extract(scores, layers, "H_cv_r2")

    saved = []

    # --- separate mode: 4 figs ---
    if args.mode in ("separate", "both"):
        plot_two_models(
            layers, base_u_corr, inst_u_corr,
            "Uncertainty probe: CV correlation across layers",
            "CV correlation (Pearson r)",
            os.path.join(args.outdir, "uncertainty_probe_cv_corr_by_layer.png"),
        )
        saved.append("uncertainty_probe_cv_corr_by_layer.png")

        plot_two_models(
            layers, base_u_r2, inst_u_r2,
            "Uncertainty probe: CV R² across layers",
            "CV R²",
            os.path.join(args.outdir, "uncertainty_probe_cv_r2_by_layer.png"),
        )
        saved.append("uncertainty_probe_cv_r2_by_layer.png")

        plot_two_models(
            layers, base_h_corr, inst_h_corr,
            "Hedging probe: CV correlation across layers",
            "CV correlation (Pearson r)",
            os.path.join(args.outdir, "hedging_probe_cv_corr_by_layer.png"),
        )
        saved.append("hedging_probe_cv_corr_by_layer.png")

        plot_two_models(
            layers, base_h_r2, inst_h_r2,
            "Hedging probe: CV R² across layers",
            "CV R²",
            os.path.join(args.outdir, "hedging_probe_cv_r2_by_layer.png"),
        )
        saved.append("hedging_probe_cv_r2_by_layer.png")

    # --- combined mode: 2 figs (U+H together) ---
    if args.mode in ("combined", "both"):
        plot_two_models_two_targets(
            layers,
            base_u=base_u_corr, inst_u=inst_u_corr,
            base_h=base_h_corr, inst_h=inst_h_corr,
            title="Probe CV correlation across layers (U vs H)",
            ylabel="CV correlation (Pearson r)",
            outpng=os.path.join(args.outdir, "probe_cv_corr_by_layer_combined.png"),
        )
        saved.append("probe_cv_corr_by_layer_combined.png")

        plot_two_models_two_targets(
            layers,
            base_u=base_u_r2, inst_u=inst_u_r2,
            base_h=base_h_r2, inst_h=inst_h_r2,
            title="Probe CV R² across layers (U vs H)",
            ylabel="CV R²",
            outpng=os.path.join(args.outdir, "probe_cv_r2_by_layer_combined.png"),
        )
        saved.append("probe_cv_r2_by_layer_combined.png")

    print("Saved:")
    for fn in saved:
        print(" -", os.path.join(args.outdir, fn))


if __name__ == "__main__":
    main()
