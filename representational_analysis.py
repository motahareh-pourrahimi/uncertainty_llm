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
def tl_batch_encode(
    tl_tokenizer,
    prompts: List[str],
    device: str,
    max_length: Optional[int] = None,
):
    """
    Tokenize with the *model's* tokenizer.
    Force RIGHT padding (important for TL batching).
    Return (tokens, attention_mask, lengths).
    """
    # Force right padding to reduce left-pad position weirdness
    tl_tokenizer.padding_side = "right"

    if tl_tokenizer.pad_token_id is None:
        # Qwen tokenizers usually have a pad token; if not, fall back to EOS as pad.
        # (This still yields a correct attention_mask from HF tokenizers.)
        if tl_tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has no pad_token_id and no eos_token_id; cannot pad.")
        tl_tokenizer.pad_token_id = tl_tokenizer.eos_token_id

    enc = tl_tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    tokens = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    lens = attn.sum(dim=1).long()
    return tokens, attn, lens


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
    batch_size: int,
    device: str,
    hook_layer: Optional[int] = None,
    hook_vec: Optional[torch.Tensor] = None,
    max_length: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute (entropy_first, margin_first) from logits at the last prompt token.
    Optionally add hook_vec at resid_pre of hook_layer at that token.
    """
    ent_all, mar_all = [], []
    tok = model.tokenizer

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        tokens, attn, lens = tl_batch_encode(tok, batch, device=device, max_length=max_length)

        fwd_hooks = []
        if hook_layer is not None and hook_vec is not None:
            # closure captures lens (on device)
            def hook_fn(act, hook):
                # act: [B,S,d]
                B, S, d = act.shape
                idx = (lens - 1).view(B, 1, 1).expand(B, 1, d)
                act2 = act.clone()
                act2.scatter_add_(dim=1, index=idx, src=hook_vec.view(1, 1, d).expand(B, 1, d))
                return act2

            fwd_hooks = [(f"blocks.{hook_layer}.hook_resid_pre", hook_fn)]

        logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)  # [B,S,V]

        B, S, V = logits.shape
        idx_logits = (lens - 1).view(B, 1, 1).expand(B, 1, V)
        last_logits = logits.gather(dim=1, index=idx_logits).squeeze(1)  # [B,V]

        probs = torch.softmax(last_logits, dim=-1)
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
        top2 = torch.topk(probs, k=2, dim=-1).values
        mar = top2[:, 0] - top2[:, 1]

        ent_all.append(ent.float().cpu().numpy())
        mar_all.append(mar.float().cpu().numpy())

        del tokens, attn, logits
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return np.concatenate(ent_all), np.concatenate(mar_all)


@torch.no_grad()
def generate_with_optional_hook(
    model: HookedTransformer,
    prompts: List[str],
    max_new_tokens: int,
    batch_size: int,
    device: str,
    hook_layer: Optional[int] = None,
    hook_vec: Optional[torch.Tensor] = None,
    max_length: Optional[int] = None,
) -> List[str]:
    """
    Generate continuations under optional resid_pre hook at last prompt token.
    Returns only the continuation text (not the prompt).
    """
    outs: List[str] = []
    tok = model.tokenizer

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        tokens, attn, lens = tl_batch_encode(tok, batch, device=device, max_length=max_length)

        fwd_hooks = []
        if hook_layer is not None and hook_vec is not None:
            def hook_fn(act, hook):
                B, S, d = act.shape
                idx = (lens - 1).view(B, 1, 1).expand(B, 1, d)
                act2 = act.clone()
                act2.scatter_add_(dim=1, index=idx, src=hook_vec.view(1, 1, d).expand(B, 1, d))
                return act2

            fwd_hooks = [(f"blocks.{hook_layer}.hook_resid_pre", hook_fn)]

        if fwd_hooks:
            with model.hooks(fwd_hooks=fwd_hooks):
                gen_tokens = model.generate(tokens, max_new_tokens=max_new_tokens, do_sample=False)
        else:
            gen_tokens = model.generate(tokens, max_new_tokens=max_new_tokens, do_sample=False)

        # Slice continuation by each prompt's true length
        for b in range(gen_tokens.shape[0]):
            prompt_len = int(lens[b].item())
            cont = gen_tokens[b, prompt_len:]
            txt = model.to_string(cont)
            if isinstance(txt, list):
                txt = "".join(txt)
            outs.append(str(txt).strip())

        del tokens, attn, gen_tokens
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


if __name__ == "__main__":
    main()
