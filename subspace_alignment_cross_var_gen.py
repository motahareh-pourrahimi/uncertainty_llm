#!/usr/bin/env python3
"""
Plot cross-variable generalization across layers, with reference overlays for BOTH:
  - target decodability (green)
  - source decodability (orange)

NO normalization (all y-values remain Pearson r).

Inputs:
  1) cross_generalization_by_layer.json
  2) probe_scores_by_layer.json

Crossgen key styles supported:
  - Old keys:
      "corr(U_hat, hedging)"
      "corr(H_hat, uncertainty)"
  - New (CV) keys:
      "corr(U_yhat_cv, hedging)"
      "corr(H_yhat_cv, uncertainty)"

Outputs (2 figures):
  - crossgen_U_to_H_with_refs.png
  - crossgen_H_to_U_with_refs.png

Style:
  - Cross-gen curves: Base (light blue), Instruct (dark blue), circle markers
  - Target reference (decodability of target): Base (light green), Instruct (dark green), square markers
  - Source reference (decodability of source): Base (light orange), Instruct (dark orange), triangle markers
  - Drop layer 0
"""

import argparse
import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt


# Match your existing scheme (blue)
BASE_BLUE = "#7DB7FF"
INSTRUCT_BLUE = "#1F4E99"

# Target reference colors (green)
BASE_GREEN = "#9BE7A2"      # light green
INSTRUCT_GREEN = "#1B7F3A"  # dark green

# Source reference colors (orange)
BASE_ORANGE = "#FFD08A"     # light orange
INSTRUCT_ORANGE = "#D97A00" # dark orange


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def load_json(path: str) -> Dict:
    with open(path, "r") as f:
        return json.load(f)


def sorted_layers(keys_dict: Dict[str, object]) -> List[int]:
    return sorted(int(k) for k in keys_dict.keys())


def drop_layer0(layers: List[int]) -> List[int]:
    return [l for l in layers if l != 0]


def get_crossgen_value(d: Dict, model: str, layer: int, prefer_key: str, fallback_key: str) -> float:
    entry = d[model][str(layer)]
    if prefer_key in entry:
        return float(entry[prefer_key])
    if fallback_key in entry:
        return float(entry[fallback_key])
    raise KeyError(
        f"Missing both keys for {model} layer {layer}: '{prefer_key}' and '{fallback_key}'. "
        f"Available keys: {list(entry.keys())}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crossgen_json", type=str, required=True, help="cross_generalization_by_layer.json")
    ap.add_argument("--probe_json", type=str, required=True, help="probe_scores_by_layer.json")
    ap.add_argument("--outdir", type=str, required=True)
    args = ap.parse_args()

    ensure_dir(args.outdir)

    crossgen = load_json(args.crossgen_json)
    probe = load_json(args.probe_json)

    layers = drop_layer0(sorted_layers(crossgen["base"]))

    # Prefer the NEW CV keys, but fall back to the old ones if needed.
    U_TO_H_NEW = "corr(U_yhat_cv, hedging)"
    U_TO_H_OLD = "corr(U_hat, hedging)"

    H_TO_U_NEW = "corr(H_yhat_cv, uncertainty)"
    H_TO_U_OLD = "corr(H_hat, uncertainty)"

    # Raw cross-gen correlations
    base_u_to_h = [get_crossgen_value(crossgen, "base", l, U_TO_H_NEW, U_TO_H_OLD) for l in layers]
    inst_u_to_h = [get_crossgen_value(crossgen, "instruct", l, U_TO_H_NEW, U_TO_H_OLD) for l in layers]

    base_h_to_u = [get_crossgen_value(crossgen, "base", l, H_TO_U_NEW, H_TO_U_OLD) for l in layers]
    inst_h_to_u = [get_crossgen_value(crossgen, "instruct", l, H_TO_U_NEW, H_TO_U_OLD) for l in layers]

    # Probe decodability (CV corr)
    base_U_dec = [float(probe["base"][str(l)]["U_cv_corr"]) for l in layers]
    inst_U_dec = [float(probe["instruct"][str(l)]["U_cv_corr"]) for l in layers]
    base_H_dec = [float(probe["base"][str(l)]["H_cv_corr"]) for l in layers]
    inst_H_dec = [float(probe["instruct"][str(l)]["H_cv_corr"]) for l in layers]

    # -----------------------------
    # Figure 1: U -> H
    #   - cross-gen: U -> H (blue)
    #   - target reference: H decodability (green)
    #   - source reference: U decodability (orange)
    # -----------------------------
    plt.figure(figsize=(8.5, 4.8))

    # cross-gen (blue, circles)
    plt.plot(layers, base_u_to_h, marker="o", linestyle="-", color=BASE_BLUE, label="Base: U→H (cross-gen)")
    plt.plot(layers, inst_u_to_h, marker="o", linestyle="-", color=INSTRUCT_BLUE, label="Instruct: U→H (cross-gen)")

    # target reference (green, squares)
    plt.plot(layers, base_H_dec, marker="s", linestyle="-", color=BASE_GREEN, label="Base: H decodability (target ref)")
    plt.plot(layers, inst_H_dec, marker="s", linestyle="-", color=INSTRUCT_GREEN, label="Instruct: H decodability (target ref)")

    # source reference (orange, triangles)
    plt.plot(layers, base_U_dec, marker="^", linestyle="-", color=BASE_ORANGE, label="Base: U decodability (source ref)")
    plt.plot(layers, inst_U_dec, marker="^", linestyle="-", color=INSTRUCT_ORANGE, label="Instruct: U decodability (source ref)")

    plt.title("Cross-variable generalization: uncertainty → hedging")
    plt.xlabel("Layer")
    plt.ylabel("Correlation (Pearson r)")
    plt.legend(frameon=False, ncols=2)
    plt.tight_layout()

    out1 = os.path.join(args.outdir, "crossgen_U_to_H_with_refs.png")
    plt.savefig(out1, dpi=200)
    plt.close()

    # -----------------------------
    # Figure 2: H -> U
    #   - cross-gen: H -> U (blue)
    #   - target reference: U decodability (green)
    #   - source reference: H decodability (orange)
    # -----------------------------
    plt.figure(figsize=(8.5, 4.8))

    # cross-gen (blue, circles)
    plt.plot(layers, base_h_to_u, marker="o", linestyle="-", color=BASE_BLUE, label="Base: H→U (cross-gen)")
    plt.plot(layers, inst_h_to_u, marker="o", linestyle="-", color=INSTRUCT_BLUE, label="Instruct: H→U (cross-gen)")

    # target reference (green, squares)
    plt.plot(layers, base_U_dec, marker="s", linestyle="-", color=BASE_GREEN, label="Base: U decodability (target ref)")
    plt.plot(layers, inst_U_dec, marker="s", linestyle="-", color=INSTRUCT_GREEN, label="Instruct: U decodability (target ref)")

    # source reference (orange, triangles)
    plt.plot(layers, base_H_dec, marker="^", linestyle="-", color=BASE_ORANGE, label="Base: H decodability (source ref)")
    plt.plot(layers, inst_H_dec, marker="^", linestyle="-", color=INSTRUCT_ORANGE, label="Instruct: H decodability (source ref)")

    plt.title("Cross-variable generalization: hedging → uncertainty")
    plt.xlabel("Layer")
    plt.ylabel("Correlation (Pearson r)")
    plt.legend(frameon=False, ncols=2)
    plt.tight_layout()

    out2 = os.path.join(args.outdir, "crossgen_H_to_U_with_refs.png")
    plt.savefig(out2, dpi=200)
    plt.close()

    print("Saved:")
    print(" -", out1)
    print(" -", out2)


if __name__ == "__main__":
    main()
