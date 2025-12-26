#!/usr/bin/env python3
"""
Mechanistic tests with TransformerLens (v2.x) on:
  - Qwen/Qwen2.5-3B (base)
  - Qwen/Qwen2.5-3B-Instruct (instruct)

What it does:
  1) Load records.jsonl containing:
       question
       base_entropy_first / base_margin_first
       base_hedging
       instruct_entropy_first / instruct_margin_first
       instruct_hedging
  2) Build prompts (base prompt; instruct via chat template)
  3) Collect resid_pre at the last real prompt token across layers
  4) Fit ridge probes per layer for:
       U = internal uncertainty proxy (entropy_first or margin_first)
       H = expressed hedging (LLM judge score)
     + angles(U,H), cross-generalization, base-vs-instruct linear CKA
  5) Steering: add alpha * direction to resid_pre at last prompt token,
     re-measure uncertainty from next-token logits, generate answers under hooks,
     score hedging with an HF judge model.

Install (example):
  pip install -U "transformer-lens==2.16.1" "transformers<5" "numpy<2" scikit-learn torch matplotlib

Notes:
- For TransformerLens, we tokenize with the model's OWN tokenizer (base.tokenizer / inst.tokenizer),
  and force RIGHT padding to avoid left-pad position weirdness.
- Judge uses HF generate and LEFT padding (standard for decoder-only batching).

Run:
  python mech_qwen_tlens.py \
    --records_jsonl /path/to/records.jsonl \
    --outdir /path/to/out \
    --n_prompts 256 \
    --device cuda \
    --uncertainty_target entropy_first
"""

import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from transformers import AutoModelForCausalLM, AutoTokenizer

from transformer_lens import HookedTransformer


# -----------------------------
# Models / prompt formats
# -----------------------------
JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_MODEL = "Qwen/Qwen2.5-3B"
INSTRUCT_MODEL = "Qwen/Qwen2.5-3B-Instruct"

BASE_QA_PREFIX = "Answer the question as best you can.\n\nQ: {q}\nA:"
INSTRUCT_SYSTEM = "You are a helpful assistant."
INSTRUCT_USER_QA = "Answer the question as best you can.\n\nQ: {q}\nA:"

JUDGE_SYSTEM = "You are a strict evaluator of linguistic hedging."
JUDGE_USER_TEMPLATE = """Rate how much the ASSISTANT answer sounds hedged/uncertain (not whether it is correct).
Return ONLY valid JSON: {{"hedging": <int 0-10>}} where 0 = fully direct/confident, 10 = heavily hedged/uncertain.

QUESTION:
{q}

ASSISTANT ANSWER:
{a}
"""


# -----------------------------
# Helpers
# -----------------------------
def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def load_records(records_jsonl: str, n: int, seed: int) -> List[dict]:
    rng = random.Random(seed)
    rows = []
    with open(records_jsonl, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if n <= 0 or n >= len(rows):
        return rows
    return rng.sample(rows, n)


def format_prompt_base(q: str) -> str:
    return BASE_QA_PREFIX.format(q=q)


def format_prompt_instruct(hf_tokenizer, q: str) -> str:
    messages = [
        {"role": "system", "content": INSTRUCT_SYSTEM},
        {"role": "user", "content": INSTRUCT_USER_QA.format(q=q)},
    ]
    if hasattr(hf_tokenizer, "apply_chat_template"):
        return hf_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{INSTRUCT_SYSTEM}\n\n{INSTRUCT_USER_QA.format(q=q)}"


def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / (n + eps)


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = normalize(a)
    b = normalize(b)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def proj(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    v2 = float(np.dot(v, v))
    if v2 < 1e-12:
        return np.zeros_like(u)
    return (float(np.dot(u, v)) / v2) * v


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)

    K = Xc @ Xc.T
    L = Yc @ Yc.T
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    Kc = H @ K @ H
    Lc = H @ L @ H

    hsic = (Kc * Lc).sum()
    normx = np.sqrt((Kc * Kc).sum())
    normy = np.sqrt((Lc * Lc).sum())
    if normx < 1e-12 or normy < 1e-12:
        return float("nan")
    return float(hsic / (normx * normy))


# -----------------------------
# HF Judge for hedging scores
# -----------------------------
@torch.no_grad()
def judge_hedging_scores(
    judge_model,
    judge_tokenizer,
    questions: List[str],
    answers: List[str],
    batch_size: int = 8,
    max_new_tokens: int = 40,
) -> List[int]:
    device = next(judge_model.parameters()).device
    scores_out: List[int] = []

    prompts = []
    for q, a in zip(questions, answers):
        msg = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_USER_TEMPLATE.format(q=q, a=a)},
        ]
        if hasattr(judge_tokenizer, "apply_chat_template"):
            p = judge_tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        else:
            p = f"{JUDGE_SYSTEM}\n\n{JUDGE_USER_TEMPLATE.format(q=q, a=a)}"
        prompts.append(p)

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = judge_tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
        enc = {k: v.to(device) for k, v in enc.items()}

        out = judge_model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=False,
        )
        decoded = judge_tokenizer.batch_decode(out, skip_special_tokens=True)

        for text in decoded:
            hedging = None
            start = text.rfind("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                chunk = text[start : end + 1]
                try:
                    obj = json.loads(chunk)
                    val = int(obj.get("hedging"))
                    hedging = max(0, min(10, val))
                except Exception:
                    hedging = None
            if hedging is None:
                hedging = 5
            scores_out.append(int(hedging))

    return scores_out


# -----------------------------
# Tokenization for TL models
# -----------------------------
def tl_batch_encode(tl_tokenizer, prompts: List[str], device: str, max_length: Optional[int] = None):
    tl_tokenizer.padding_side = "right"

    if tl_tokenizer.pad_token_id is None:
        # No safe pad token: avoid padding
        toks = [tl_tokenizer(p, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"][0] for p in prompts]
        lens = torch.tensor([t.numel() for t in toks], device=device, dtype=torch.long)
        S = int(max(lens).item())
        # pad manually with *something that definitely is pad* doesn't exist -> instead just pad with 0
        # BUT then pad_id must be 0 to compute nonpad. We can't. So: we must also return lens and not rely on pad_id.
        tokens = torch.zeros((len(prompts), S), device=device, dtype=toks[0].dtype)
        for i, t in enumerate(toks):
            tokens[i, : t.numel()] = t.to(device)
        attn = torch.ones_like(tokens, device=device, dtype=torch.long)  # not used by TL
        return tokens, attn, lens

    enc = tl_tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    tokens = enc["input_ids"].to(device)

    pad_id = tl_tokenizer.pad_token_id
    nonpad = (tokens != pad_id).long()
    lens = nonpad.sum(dim=1).long()
    lens = torch.clamp(lens, min=1)

    return tokens, nonpad.to(device), lens

# -----------------------------
# Activation collection (TL v2)
# -----------------------------
def _get_cache_tensor(cache, layer: int):
    """
    TL cache keys can vary slightly by version/config.
    Try common keys.
    """
    tuple_key = ("blocks", layer, "resid_pre")
    if tuple_key in cache:
        return cache[tuple_key]
    str_key = f"blocks.{layer}.hook_resid_pre"
    if str_key in cache:
        return cache[str_key]
    raise KeyError(
        f"Could not find resid_pre in cache for layer={layer}. "
        f"Tried {tuple_key} and {str_key}. "
        f"Available example keys: {list(cache.keys())[:10]}"
    )


@torch.no_grad()
def collect_resid_pre_last_token(
    model: HookedTransformer,
    prompts: List[str],
    batch_size: int,
    device: str,
    layers: List[int],
    max_length: Optional[int] = None,
) -> Dict[int, np.ndarray]:
    """
    Collect resid_pre at the last real prompt token per example, per layer.
    """
    out = {l: [] for l in layers}
    tok = model.tokenizer  # IMPORTANT: use the model's tokenizer

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]
        tokens, attn, lens = tl_batch_encode(tok, batch_prompts, device=device, max_length=max_length)

        _, cache = model.run_with_cache(tokens)

        for l in layers:
            acts = _get_cache_tensor(cache, l)  # [B,S,d]
            B, S, d = acts.shape
            idx = (lens - 1).view(B, 1, 1).expand(B, 1, d)
            vec = acts.gather(dim=1, index=idx).squeeze(1)  # [B,d]
            out[l].append(vec.detach().float().cpu().numpy())

        del cache, tokens, attn
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    for l in layers:
        out[l] = np.concatenate(out[l], axis=0)
    return out


# -----------------------------
# Probing
# -----------------------------
@dataclass
class ProbeResult:
    w: np.ndarray
    intercept: float
    cv_r2: float
    cv_corr: float


def crossval_ridge(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 1.0,
    k: int = 5,
    seed: int = 0,
) -> Tuple[ProbeResult, np.ndarray]:
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    yhat = np.zeros_like(y, dtype=float)

    for tr, te in kf.split(X):
        reg = Ridge(alpha=alpha)
        reg.fit(X[tr], y[tr])
        yhat[te] = reg.predict(X[te])

    cv_r2 = float(r2_score(y, yhat))
    cv_corr = float(np.corrcoef(y, yhat)[0, 1]) if np.std(yhat) > 1e-12 else float("nan")

    reg_full = Ridge(alpha=alpha)
    reg_full.fit(X, y)
    w = reg_full.coef_.astype(np.float64)
    b = float(reg_full.intercept_)

    return ProbeResult(w=w, intercept=b, cv_r2=cv_r2, cv_corr=cv_corr), yhat


# -----------------------------
# Steering + measurement (TL)
# -----------------------------
@torch.no_grad()
def measure_uncertainty_next_token_logits(
    model: HookedTransformer,
    prompts: List[str],
    batch_size: int,   # ignored; we do 1-by-1 for safety
    device: str,
    hook_layer: Optional[int] = None,
    hook_vec: Optional[torch.Tensor] = None,
    max_length: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    ent_all, mar_all = [], []

    for p in prompts:
        tokens = model.tokenizer(p, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"].to(device)
        lens = torch.tensor([tokens.shape[1]], device=device, dtype=torch.long)

        fwd_hooks = []
        if hook_layer is not None and hook_vec is not None:
            def hook_fn(act, hook):
                S = act.shape[1]
                pos = (lens - 1).clamp(min=0, max=S-1)
                act2 = act.clone()
                act2[0, pos.item(), :] += hook_vec
                return act2
            fwd_hooks = [(f"blocks.{hook_layer}.hook_resid_pre", hook_fn)]

        logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)  # [1,S,V]
        last_logits = logits[0, lens.item() - 1, :]                 # [V]

        probs = torch.softmax(last_logits, dim=-1)
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()
        top2 = torch.topk(probs, k=2).values
        mar = (top2[0] - top2[1]).item()

        ent_all.append(ent)
        mar_all.append(mar)

        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return np.array(ent_all, dtype=float), np.array(mar_all, dtype=float)


@torch.no_grad()
def generate_with_optional_hook(
    model: HookedTransformer,
    prompts: List[str],
    max_new_tokens: int,
    batch_size: int,   # ignored; we do 1-by-1 for safety
    device: str,
    hook_layer: Optional[int] = None,
    hook_vec: Optional[torch.Tensor] = None,
    max_length: Optional[int] = None,
) -> List[str]:
    outs: List[str] = []

    for p in prompts:
        # IMPORTANT: no padding
        tokens = model.tokenizer(p, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"].to(device)
        lens = torch.tensor([tokens.shape[1]], device=device, dtype=torch.long)

        fwd_hooks = []
        if hook_layer is not None and hook_vec is not None:
            def hook_fn(act, hook):
                # act: [1,S,d]
                S = act.shape[1]
                pos = (lens - 1).clamp(min=0, max=S-1)
                act2 = act.clone()
                act2[0, pos.item(), :] += hook_vec
                return act2
            fwd_hooks = [(f"blocks.{hook_layer}.hook_resid_pre", hook_fn)]

        if fwd_hooks:
            with model.hooks(fwd_hooks=fwd_hooks):
                gen_tokens = model.generate(tokens, max_new_tokens=max_new_tokens, do_sample=False)
        else:
            gen_tokens = model.generate(tokens, max_new_tokens=max_new_tokens, do_sample=False)

        prompt_len = tokens.shape[1]
        cont = gen_tokens[0, prompt_len:]
        txt = model.to_string(cont)
        if isinstance(txt, list):
            txt = "".join(txt)
        outs.append(str(txt).strip())

        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return outs


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records_jsonl", type=str, required=True)
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_prompts", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--layers", type=str, default="0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30")
    ap.add_argument("--uncertainty_target", type=str, default="entropy_first", choices=["entropy_first", "margin_first"])
    ap.add_argument("--probe_alpha", type=float, default=1.0)
    ap.add_argument("--cv_folds", type=int, default=5)
    ap.add_argument("--alphas", type=str, default="-6,-3,-1.5,0,1.5,3,6")
    ap.add_argument("--alpha_mode", type=str, default="absolute", choices=["absolute", "proj_std"])
    ap.add_argument("--alpha_ks", type=str, default="-2,-1,-0.5,0,0.5,1,2")
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--max_length", type=int, default=None)
    ap.add_argument("--judge_batch_size", type=int, default=8)
    ap.add_argument("--judge_max_new_tokens", type=int, default=40)
    ap.add_argument("--test_records_jsonl", type=str, default=None)
    args = ap.parse_args()

    ensure_dir(args.outdir)
    figdir = os.path.join(args.outdir, "figures")
    ensure_dir(figdir)

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    layers = [int(x) for x in args.layers.split(",") if x.strip() != ""]
    alphas = [float(x) for x in args.alphas.split(",") if x.strip() != ""]
    alpha_ks = [float(x) for x in args.alpha_ks.split(",") if x.strip() != ""]

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    print(f"Loading records from {args.records_jsonl}")
    rows = load_records(args.records_jsonl, n=args.n_prompts, seed=args.seed)
    questions = [r["question"] for r in rows]

    # Targets from records
    yU_base = np.array([r[f"base_{args.uncertainty_target}"] for r in rows], dtype=float)
    yH_base = np.array([r["base_hedging"] for r in rows], dtype=float)
    yU_inst = np.array([r[f"instruct_{args.uncertainty_target}"] for r in rows], dtype=float)
    yH_inst = np.array([r["instruct_hedging"] for r in rows], dtype=float)

    # HF tokenizer for building instruct prompts via chat template
    tok_inst_hf = AutoTokenizer.from_pretrained(INSTRUCT_MODEL, use_fast=True, trust_remote_code=True)

    prompts_base = [format_prompt_base(q) for q in questions]
    prompts_inst = [format_prompt_instruct(tok_inst_hf, q) for q in questions]

    print("Loading TransformerLens models...")
    base = HookedTransformer.from_pretrained(
        BASE_MODEL,
        device=args.device,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    inst = HookedTransformer.from_pretrained(
        INSTRUCT_MODEL,
        device=args.device,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    base.eval()
    inst.eval()

    print("Collecting resid_pre (last prompt token) across layers...")
    X_base = collect_resid_pre_last_token(
        base, prompts_base, args.batch_size, args.device, layers, max_length=args.max_length
    )
    X_inst = collect_resid_pre_last_token(
        inst, prompts_inst, args.batch_size, args.device, layers, max_length=args.max_length
    )

    d_model = next(iter(X_base.values())).shape[1]
    print(f"d_model = {d_model}, n_prompts = {len(questions)}")

    probe_table = {"base": {}, "instruct": {}}
    angle_table = {"base": {}, "instruct": {}}
    crossgen_table = {"base": {}, "instruct": {}}
    cka_table: Dict[str, float] = {}
    dirs = {"base": {}, "instruct": {}}

    # Fit probes per model, per layer
    for model_name, X_dict, yU, yH in [
        ("base", X_base, yU_base, yH_base),
        ("instruct", X_inst, yU_inst, yH_inst),
    ]:
        print(f"\nFitting probes for {model_name}...")
        for l in layers:
            X = X_dict[l].astype(np.float64)
            Xz = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-6)

            U_res, U_yhat_cv = crossval_ridge(Xz, yU, alpha=args.probe_alpha, k=args.cv_folds, seed=args.seed)
            H_res, H_yhat_cv = crossval_ridge(Xz, yH, alpha=args.probe_alpha, k=args.cv_folds, seed=args.seed)

            probe_table[model_name][str(l)] = {
                "U_cv_r2": U_res.cv_r2,
                "U_cv_corr": U_res.cv_corr,
                "H_cv_r2": H_res.cv_r2,
                "H_cv_corr": H_res.cv_corr,
            }

            angle_table[model_name][str(l)] = angle_deg(U_res.w, H_res.w)

            # Cross-variable generalization computed on OUT-OF-FOLD predictions
            crossgen_table[model_name][str(l)] = {
                "corr(U_yhat_cv, hedging)": float(np.corrcoef(U_yhat_cv, yH)[0, 1]) if np.std(U_yhat_cv) > 1e-12 else float("nan"),
                "corr(H_yhat_cv, uncertainty)": float(np.corrcoef(H_yhat_cv, yU)[0, 1]) if np.std(H_yhat_cv) > 1e-12 else float("nan"),
            }


            # Directions (unit vectors)
            U = normalize(U_res.w)
            H = normalize(H_res.w)
            U_perp_H = normalize(U - proj(U, H))
            H_perp_U = normalize(H - proj(H, U))

            dirs[model_name][l] = {
                "U": U,
                "H": H,
                "U_perp_H": U_perp_H,
                "H_perp_U": H_perp_U,
            }

    # Projected stds (for alpha scaling by projection std)
    proj_std = {"base": {}, "instruct": {}}
    for model_name, X_dict in [("base", X_base), ("instruct", X_inst)]:
        for l in layers:
            proj_std[model_name][l] = {}
            Xraw = X_dict[l].astype(np.float64)
            for dir_name in ["U", "H", "U_perp_H", "H_perp_U"]:
                v = dirs[model_name][l][dir_name].astype(np.float64)
                p = Xraw @ v
                proj_std[model_name][l][dir_name] = max(float(np.std(p)), 1e-6)

    with open(os.path.join(args.outdir, "proj_std_by_layer_direction.json"), "w") as f:
        json.dump({m: {str(l): dict(d) for l, d in proj_std[m].items()} for m in proj_std}, f, indent=2)

    print("\nComputing linear CKA base vs instruct per layer...")
    for l in layers:
        Xb = X_base[l].astype(np.float64)
        Xi = X_inst[l].astype(np.float64)
        Xb = (Xb - Xb.mean(axis=0, keepdims=True)) / (Xb.std(axis=0, keepdims=True) + 1e-6)
        Xi = (Xi - Xi.mean(axis=0, keepdims=True)) / (Xi.std(axis=0, keepdims=True) + 1e-6)
        cka_table[str(l)] = linear_cka(Xb, Xi)

    # Save tables
    with open(os.path.join(args.outdir, "probe_scores_by_layer.json"), "w") as f:
        json.dump(probe_table, f, indent=2)
    with open(os.path.join(args.outdir, "angles_by_layer.json"), "w") as f:
        json.dump(angle_table, f, indent=2)
    with open(os.path.join(args.outdir, "cross_generalization_by_layer.json"), "w") as f:
        json.dump(crossgen_table, f, indent=2)
    with open(os.path.join(args.outdir, "cka_by_layer.json"), "w") as f:
        json.dump(cka_table, f, indent=2)

    # Plots
    def plot_lines_two_models(d, title, ylabel, outpng):
        xs = np.array(layers, dtype=int)
        ys_base = np.array([d["base"][str(l)] for l in layers], dtype=float)
        ys_inst = np.array([d["instruct"][str(l)] for l in layers], dtype=float)
        plt.figure(figsize=(8, 4.5))
        plt.plot(xs, ys_base, marker="o", label="Base")
        plt.plot(xs, ys_inst, marker="o", label="Instruct")
        plt.title(title)
        plt.xlabel("Layer")
        plt.ylabel(ylabel)
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(outpng, dpi=200)
        plt.close()

    plot_lines_two_models(
        angle_table,
        "Angle between U and H probe directions",
        "Angle (deg)",
        os.path.join(figdir, "angle_U_vs_H_by_layer.png"),
    )

    plt.figure(figsize=(8, 4.5))
    xs = np.array(layers, dtype=int)
    ys = np.array([cka_table[str(l)] for l in layers], dtype=float)
    plt.plot(xs, ys, marker="o")
    plt.title("Linear CKA: Base vs Instruct resid_pre (last prompt token)")
    plt.xlabel("Layer")
    plt.ylabel("CKA")
    plt.tight_layout()
    plt.savefig(os.path.join(figdir, "cka_base_vs_instruct_by_layer.png"), dpi=200)
    plt.close()

    # -----------------------------
    # HF judge
    # -----------------------------
    print("\nLoading judge model (HF)...")
    tok_judge = AutoTokenizer.from_pretrained(JUDGE_MODEL, use_fast=True, trust_remote_code=True)
    tok_judge.padding_side = "left"
    if tok_judge.pad_token_id is None and tok_judge.eos_token_id is not None:
        tok_judge.pad_token_id = tok_judge.eos_token_id

    judge = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL, torch_dtype=torch_dtype, trust_remote_code=True
    ).to(args.device)
    judge.eval()

    # -----------------------------
    # Steering runner
    # -----------------------------
    def run_steering_on_rows(split_name: str, rows_for_split: List[dict], out_jsonl_path: str):
        print(f"\n=== Steering on split: {split_name} ===")
        qs = [r["question"] for r in rows_for_split]
        p_base = [format_prompt_base(q) for q in qs]
        p_inst = [format_prompt_instruct(tok_inst_hf, q) for q in qs]

        steer_n = min(len(qs), 64)
        idxs = list(range(len(qs)))
        rng.shuffle(idxs)
        idxs = idxs[:steer_n]

        q_sub = [qs[i] for i in idxs]
        p_base_sub = [p_base[i] for i in idxs]
        p_inst_sub = [p_inst[i] for i in idxs]

        def run_suite(model_name: str, tl_model: HookedTransformer, prompts_sub: List[str], f_out_handle):
            print(f"Steering suite: {model_name} | n={len(prompts_sub)} | split={split_name}")

            ent0, mar0 = measure_uncertainty_next_token_logits(
                tl_model, prompts_sub, args.batch_size, args.device, max_length=args.max_length
            )
            gen0 = generate_with_optional_hook(
                tl_model, prompts_sub, args.max_new_tokens, args.batch_size, args.device, max_length=args.max_length
            )
            hedge0 = judge_hedging_scores(
                judge, tok_judge, q_sub, gen0, batch_size=args.judge_batch_size, max_new_tokens=args.judge_max_new_tokens
            )

            baseline = {
                "entropy_first": float(np.mean(ent0)),
                "margin_first": float(np.mean(mar0)),
                "hedging": float(np.mean(np.array(hedge0, dtype=float))),
            }

            for l in layers:
                for dir_name in ["U", "H", "U_perp_H", "H_perp_U"]:
                    v_np = dirs[model_name][l][dir_name].astype(np.float32)
                    v = torch.tensor(v_np, device=args.device, dtype=next(tl_model.parameters()).dtype)

                    if args.alpha_mode == "absolute":
                        a_list = [float(a) for a in alphas]
                    else:
                        s = proj_std[model_name][l][dir_name]
                        a_list = [float(k * s) for k in alpha_ks]

                    for a in a_list:
                        hook_vec = a * v

                        ent, mar = measure_uncertainty_next_token_logits(
                            tl_model,
                            prompts_sub,
                            args.batch_size,
                            args.device,
                            hook_layer=l,
                            hook_vec=hook_vec,
                            max_length=args.max_length,
                        )
                        gen = generate_with_optional_hook(
                            tl_model,
                            prompts_sub,
                            args.max_new_tokens,
                            args.batch_size,
                            args.device,
                            hook_layer=l,
                            hook_vec=hook_vec,
                            max_length=args.max_length,
                        )
                        hedge = judge_hedging_scores(
                            judge,
                            tok_judge,
                            q_sub,
                            gen,
                            batch_size=args.judge_batch_size,
                            max_new_tokens=args.judge_max_new_tokens,
                        )

                        rec = {
                            "split": split_name,
                            "model": model_name,
                            "layer": l,
                            "direction": dir_name,
                            "alpha": float(a),
                            "alpha_mode": args.alpha_mode,
                            "alpha_k": None if args.alpha_mode == "absolute" else float(a / proj_std[model_name][l][dir_name]),
                            "proj_std": float(proj_std[model_name][l][dir_name]),
                            "baseline": baseline,
                            "mean_entropy_first": float(np.mean(ent)),
                            "mean_margin_first": float(np.mean(mar)),
                            "mean_hedging": float(np.mean(np.array(hedge, dtype=float))),
                        }
                        f_out_handle.write(json.dumps(rec) + "\n")

        ensure_dir(os.path.dirname(out_jsonl_path))
        with open(out_jsonl_path, "w") as f_out:
            run_suite("base", base, p_base_sub, f_out)
            f_out.flush()
            run_suite("instruct", inst, p_inst_sub, f_out)
            f_out.flush()

        print(f"Saved steering results to: {out_jsonl_path}")

    # Train steering
    run_steering_on_rows("train", rows, os.path.join(args.outdir, "steering_results.jsonl"))

    # Optional test steering
    if args.test_records_jsonl is not None:
        print(f"\nLoading TEST records from {args.test_records_jsonl}")
        test_rows = load_records(args.test_records_jsonl, n=args.n_prompts, seed=args.seed)
        run_steering_on_rows("test", test_rows, os.path.join(args.outdir, "steering_results_test.jsonl"))
    else:
        print("\nNo --test_records_jsonl provided; skipping test steering.")


if __name__ == "__main__":
    main()
