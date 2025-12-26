#!/usr/bin/env python3
"""
Plot steering results from a JSONL (or JSON) file, automatically using only
the *available*:
  - models (e.g., base/instruct/...)
  - splits (e.g., train/val/test/...)
  - layers (whatever layers appear)
  - directions (whatever directions appear)
  - alphas (whatever alphas appear)

It produces (by default) one figure per (split, model, direction) for:
  - Δ uncertainty metric (steered − baseline)
  - Δ hedging (steered − baseline), optionally normalized by 10

Supports input formats:
  - JSONL: one dict per line
  - JSON: list[dict]
  - JSON: dict with a list under keys like rows/records/data/results
  - JSON: dict-of-dicts (values treated as records)
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
# --- add imports ---
from typing import Dict

# --- add helper to compute dataset shifts ---
def compute_dataset_shift_scales(records_jsonl_path: str) -> Dict[str, Dict[str, float]]:
    recs = []
    with open(records_jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))

    split = np.array([r.get("split") for r in recs])
    is_low = split == "low"
    is_high = split == "high"
    if not np.any(is_low) or not np.any(is_high):
        raise RuntimeError("records.jsonl must contain split='low' and split='high' rows.")

    def _mean(x):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        return float(np.mean(x)) if len(x) else float("nan")

    def _shift(low_arr, high_arr):
        return _mean(high_arr) - _mean(low_arr)

    # Pull needed arrays
    base_hedge = np.array([r.get("base_hedging") for r in recs], dtype=float)
    inst_hedge = np.array([r.get("instruct_hedging") for r in recs], dtype=float)

    base_ent = np.array([r.get("base_entropy_first") for r in recs], dtype=float)
    inst_ent = np.array([r.get("instruct_entropy_first") for r in recs], dtype=float)

    dH_base = _shift(base_hedge[is_low], base_hedge[is_high])
    dH_inst = _shift(inst_hedge[is_low], inst_hedge[is_high])
    dU_base = _shift(base_ent[is_low], base_ent[is_high])
    dU_inst = _shift(inst_ent[is_low], inst_ent[is_high])

    scales = {
        "base": {
            "hedging_shift": dH_base,
            "entropy_first_shift": dU_base,
            "hedging_scale": max(abs(dH_base), 1e-6),
            "entropy_first_scale": max(abs(dU_base), 1e-6),
        },
        "instruct": {
            "hedging_shift": dH_inst,
            "entropy_first_shift": dU_inst,
            "hedging_scale": max(abs(dH_inst), 1e-6),
            "entropy_first_scale": max(abs(dU_inst), 1e-6),
        },
    }
    return scales


# Optional pretty labels (falls back to raw keys if missing)
DIR_LABEL = {
    "U": "U (uncertainty)",
    "U_perp_H": "U ⟂ H",
    "H": "H (hedging)",
    "H_perp_U": "H ⟂ U",
}


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def load_records(path: str):
    """
    Supports:
      - JSONL: one json dict per line
      - JSON: a list[dict] (or a dict with a top-level list under common keys)
    """
    with open(path, "r") as f:
        text = f.read().strip()

    if not text:
        return []

    # Try JSON first
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            # common patterns
            for k in ("rows", "records", "data", "results"):
                if k in obj and isinstance(obj[k], list):
                    return obj[k]
            # if it's a dict-of-dicts, flatten values if they look like records
            vals = list(obj.values())
            if vals and all(isinstance(v, dict) for v in vals):
                return vals
            raise ValueError(
                "JSON parsed, but didn't look like a list of records. "
                "Expected list[dict] or dict containing a list under rows/records/data/results."
            )
    except json.JSONDecodeError:
        pass

    # Fallback to JSONL
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def get_split(r: dict, default="all"):
    # tries a few common keys; if none exist, treat as single "all" split
    for k in ("split", "dataset_split", "eval_split"):
        if k in r and r[k] is not None:
            return str(r[k])
    return default


def parse_csv(s: str):
    return [x.strip() for x in s.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--json", "--jsonl", dest="json_path", type=str, required=True,
        help="Path to steering results file (JSONL or JSON).",
    )
    ap.add_argument("--outdir", type=str, required=True)

    ap.add_argument(
        "--uncertainty_metric",
        type=str,
        default="entropy_first",
        choices=["entropy_first", "margin_first"],
        help="Metric used as 'uncertainty' when computing Δ (steered − baseline). "
             "Note: margin_first is confidence; interpret sign accordingly.",
    )

    ap.add_argument(
        "--directions",
        type=str,
        default="",
        help="Optional comma-separated subset of directions to plot (e.g., 'U,H'). "
             "If empty, plots all available directions found in the file.",
    )
    ap.add_argument(
        "--models",
        type=str,
        default="",
        help="Optional comma-separated subset of models to plot (e.g., 'base,instruct'). "
             "If empty, plots all available models found in the file.",
    )
    ap.add_argument(
        "--splits",
        type=str,
        default="",
        help="Optional comma-separated subset of splits to plot (e.g., 'test,dev'). "
             "If empty, plots all available splits found in the file.",
    )

    ap.add_argument(
        "--normalize_hedging",
        action="store_true",
        help="If set, plot Δhedging / 10 (hedging is assumed to be on [0,10]).",
    )

    ap.add_argument("--records_jsonl", type=str, required=True,
                help="Path to records.jsonl containing split=low/high and base_/instruct_ metrics for dataset shifts.")
    ap.add_argument("--normalize_by_dataset_shift", action="store_true",
                help="Normalize Δmetrics by each model's observed (high-low) dataset shift in records.jsonl.")


    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    ensure_dir(args.outdir)
    rows = load_records(args.json_path)

    scales = compute_dataset_shift_scales(args.records_jsonl)
    print("Dataset shift scales (high-low):")
    print(json.dumps(scales, indent=2))
    
    if not rows:
        print(f"No records found in: {args.json_path}")
        return

    # Discover available values
    avail_models = sorted({str(r.get("model", "unknown")) for r in rows})
    avail_dirs = sorted({str(r.get("direction", "unknown")) for r in rows})
    avail_splits = sorted({get_split(r) for r in rows})
    avail_layers = sorted({int(r["layer"]) for r in rows if "layer" in r})

    # User filters (optional)
    sel_models = parse_csv(args.models) or avail_models
    sel_dirs = parse_csv(args.directions) or avail_dirs
    sel_splits = parse_csv(args.splits) or avail_splits

    # Keep only those that actually exist
    sel_models = [m for m in sel_models if m in avail_models]
    sel_dirs = [d for d in sel_dirs if d in avail_dirs]
    sel_splits = [sp for sp in sel_splits if sp in avail_splits]

    if not sel_models or not sel_dirs or not sel_splits:
        print("Nothing to plot after filtering.")
        print(f"Available models: {avail_models}")
        print(f"Available splits: {avail_splits}")
        print(f"Available directions: {avail_dirs}")
        return

    # Collect alphas per (split, model, direction), and values per layer
    # data[(split, model, direction, alpha)][layer] = (d_unc, d_hedge)
    data = defaultdict(dict)
    alphas_by_key = defaultdict(set)
    layers_by_key = defaultdict(set)

    missing_baseline = 0
    missing_metrics = 0

    for r in rows:
        model = str(r.get("model", "unknown"))
        direction = str(r.get("direction", "unknown"))
        split = get_split(r)

        if model not in sel_models or direction not in sel_dirs or split not in sel_splits:
            continue

        if "layer" not in r:
            continue
        layer = int(r["layer"])

        # alpha can be missing; treat as 0.0
        alpha = float(r.get("alpha", 0.0))

        baseline = r.get("baseline", None)
        if baseline is None or not isinstance(baseline, dict):
            missing_baseline += 1
            continue

        mean_u_key = f"mean_{args.uncertainty_metric}"
        if mean_u_key not in r or args.uncertainty_metric not in baseline:
            missing_metrics += 1
            continue
        if "mean_hedging" not in r or "hedging" not in baseline:
            missing_metrics += 1
            continue

        mu = float(r[mean_u_key])
        bu = float(baseline[args.uncertainty_metric])
        d_unc = mu - bu

        mh = float(r["mean_hedging"])
        bh = float(baseline["hedging"])
        d_hedge = mh - bh
        
      

        if args.normalize_by_dataset_shift:
            if args.uncertainty_metric != "entropy_first":
                # You asked specifically to use entropy_first shifts for normalization.
                # If you later want margin_first, you should compute margin shifts too.
                raise RuntimeError("normalize_by_dataset_shift currently supports --uncertainty_metric entropy_first only.")
            if model not in scales:
                raise RuntimeError(f"Model '{model}' not in dataset-shift scales. Expected one of {list(scales.keys())}")

            d_unc = d_unc / scales[model]["entropy_first_scale"]
            d_hedge = d_hedge / scales[model]["hedging_scale"]
        elif args.normalize_hedging:
            d_hedge = d_hedge / 10.0
        

        key = (split, model, direction, alpha)
        data[key][layer] = (d_unc, d_hedge)
        alphas_by_key[(split, model, direction)].add(alpha)
        layers_by_key[(split, model, direction)].add(layer)

    def plot_one(split, model, direction, metric_idx, ylabel, filename):
        """
        metric_idx: 0 -> Δuncertainty, 1 -> Δhedging
        """
        key0 = (split, model, direction)
        alphas = sorted(alphas_by_key.get(key0, []))
        layers = sorted(layers_by_key.get(key0, []))

        if not alphas or not layers:
            return False

        plt.figure(figsize=(8.5, 4.8))

        plotted_any = False
        for alpha in alphas:
            key = (split, model, direction, alpha)
            if key not in data:
                continue

            ys = []
            for l in layers:
                ys.append(data[key][l][metric_idx] if l in data[key] else np.nan)
            ys = np.asarray(ys, dtype=float)

            if np.isfinite(ys).sum() >= 2:
                plt.plot(
                    layers, ys,
                    marker="o",
                    linewidth=2.0,
                    label=f"alpha={alpha:g}",
                )
                plotted_any = True

        if not plotted_any:
            plt.close()
            return False

        plt.axhline(0.0, linewidth=1)

        title_dir = DIR_LABEL.get(direction, direction)
        plt.title(f"{model.upper()} — steer dir: {title_dir}")
        plt.xlabel("Layer")
        plt.ylabel(ylabel)

        plt.legend(frameon=False, ncol=2, fontsize=9)
        plt.tight_layout()

        outpath = os.path.join(args.outdir, filename)
        plt.savefig(outpath, dpi=args.dpi)
        plt.close()
        return True

    # Labels (FIXED): hedging ylabel changes if normalized
    if args.normalize_by_dataset_shift:
        unc_ylabel = f"Δ{args.uncertainty_metric} / Δdataset (steered − baseline)"
        hedge_ylabel = "Δhedging / Δdataset (steered − baseline)"
    else:
        unc_ylabel = f"Δ{args.uncertainty_metric} (steered − baseline)"
        hedge_ylabel = "Δhedging / 10 (steered − baseline)" if args.normalize_hedging else "Δhedging (steered − baseline)"

    made = 0
    for split in sel_splits:
        for model in sel_models:
            for direction in sel_dirs:
                ok1 = plot_one(
                    split=split,
                    model=model,
                    direction=direction,
                    metric_idx=0,
                    ylabel=unc_ylabel,
                    filename=f"{split}__delta_{args.uncertainty_metric}__{model}__{direction}.png",
                )
                ok2 = plot_one(
                    split=split,
                    model=model,
                    direction=direction,
                    metric_idx=1,
                    ylabel=hedge_ylabel,
                    filename=f"{split}__delta_hedging__{model}__{direction}.png",
                )
                made += int(ok1) + int(ok2)

    print(f"Saved {made} plot(s) to: {args.outdir}")
    print(f"Available models: {avail_models}")
    print(f"Available splits: {avail_splits}")
    print(f"Available directions: {avail_dirs}")
    print(f"Available layers (global): {avail_layers}")
    if missing_baseline:
        print(f"Skipped {missing_baseline} record(s) due to missing/invalid baseline.")
    if missing_metrics:
        print(f"Skipped {missing_metrics} record(s) due to missing metric fields.")


if __name__ == "__main__":
    main()
