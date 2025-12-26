#!/usr/bin/env python3
"""
Plot angle between uncertainty (U) and hedging (H) encoding axes across layers.

- Drops layer 0 (often degenerate)
- Line plot with circle markers
- Same colors as probe plots:
    Base     = light blue
    Instruct = dark blue
"""

import argparse
import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt


BASE_COLOR = "#7DB7FF"      # light blue
INSTRUCT_COLOR = "#1F4E99"  # dark blue


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def load_angles(path: str) -> Dict:
    with open(path, "r") as f:
        return json.load(f)


def sorted_layers(d: Dict[str, float]) -> List[int]:
    return sorted(int(k) for k in d.keys())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=str, required=True, help="Path to angles_by_layer.json")
    ap.add_argument("--outdir", type=str, required=True, help="Directory to save figure")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    angles = load_angles(args.json)

    # ---- layers (drop layer 0) ----
    layers = sorted_layers(angles["base"])
    layers = [l for l in layers if l != 0]

    base_angles = [float(angles["base"][str(l)]) for l in layers]
    inst_angles = [float(angles["instruct"][str(l)]) for l in layers]

    plt.figure(figsize=(8.5, 4.8))

    plt.plot(
        layers,
        base_angles,
        marker="o",
        linestyle="-",
        color=BASE_COLOR,
        label="Base",
    )
    plt.plot(
        layers,
        inst_angles,
        marker="o",
        linestyle="-",
        color=INSTRUCT_COLOR,
        label="Instruct",
    )

    plt.xlabel("Layer")
    plt.ylabel("Angle between U and H (degrees)")
    plt.title("Angle between uncertainty and hedging encoding axes across layers")
    plt.legend(frameon=False)

    plt.tight_layout()
    outpng = os.path.join(args.outdir, "angle_U_vs_H_by_layer.png")
    plt.savefig(outpng, dpi=200)
    plt.close()

    print("Saved:", outpng)


if __name__ == "__main__":
    main()
