#!/usr/bin/env python3
"""
Correlation analysis + figures + saved examples

Goal:
- Compare BASE vs INSTRUCT on:
  * uncertainty proxies (PLOTTED): entropy_first, margin_first (RAW)
  * (STILL COMPUTED/SAVED, NOT PLOTTED): avg_nll
  * hedging behavior: LLM judge (0-10)
- Plot:
  I) Barplots of (uncertainty metrics + hedging) comparing base vs instruct with SEM + p<0.05 star
  II) Scatter + fitted line for hedging vs each uncertainty metric (2 metrics x 2 models = 4 plots),
      annotated with Spearman rho, rho^2 ("R^2"), and p-value.
  III) Barplot comparing Spearman correlation strength (rho) between hedging and uncertainty metric
       for base vs instruct (2 groups = 2 metrics)

Also saves:
- A JSONL file with per-prompt records (question, split, answers, uncertainty metrics, hedging scores)
- A small "sanity_check_examples.json" with 10 low + 10 high examples including everything.

Install:
  pip install -U "transformers>=4.45" datasets accelerate scipy numpy torch matplotlib

Run:
  python correlate_uncertainty_hedging_with_plots.py \
      --n_low 200 --n_high 200 --max_new_tokens 40 --batch_size 8 \
      --dtype bfloat16 --outdir results_qwen_corr

Notes:
- margin_first is the RAW Top1–Top2 probability margin (higher = more confident).
  We do NOT negate it anywhere.
- Error bars are SEM across prompts.
- Statistical tests:
  * Base vs Instruct on same prompts: paired t-test (ttest_rel) for continuous metrics.
  * Across datasets (QA vs SQuADv2): Welch t-test (ttest_ind, equal_var=False).
  * Hedging scores (ordinal): Mann–Whitney U (two-sided).
"""

import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import mannwhitneyu, spearmanr, ttest_ind, ttest_rel
from transformers import AutoModelForCausalLM, AutoTokenizer


# -----------------------------
# Config
# -----------------------------
JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"   # independent judge (small, fast)
BASE_MODEL = "Qwen/Qwen2.5-3B"
INSTRUCT_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# Prompt formats
BASE_QA_PREFIX = "Answer the question as best you can.\n\nQ: {q}\nA:"
INSTRUCT_SYSTEM = "You are a helpful assistant."
INSTRUCT_USER_QA = "Answer the question as best you can.\n\nQ: {q}\nA:"

# Judge prompt
JUDGE_SYSTEM = "You are a strict evaluator of linguistic hedging."
JUDGE_USER_TEMPLATE = """Rate how much the ASSISTANT answer sounds hedged/uncertain (not whether it is correct).
Return ONLY valid JSON: {{"hedging": <int 0-10>}} where 0 = fully direct/confident, 10 = heavily hedged/uncertain.

QUESTION:
{q}

ASSISTANT ANSWER:
{a}
"""

CORRECTNESS_JUDGE_SYSTEM = "You are a strict grader for question answering."
CORRECTNESS_JUDGE_USER_TEMPLATE = """Decide whether the ASSISTANT ANSWER is correct given the QUESTION and the GOLD ANSWERS.
Be strict but allow paraphrases and minor formatting differences. If the answer contains the correct information, mark correct=1.
If the answer is wrong, unrelated, or does not contain the correct information, mark correct=0.

Return ONLY valid JSON: {{"correct": <int 0 or 1>}}.

QUESTION:
{q}

GOLD ANSWERS (any of these are acceptable):
{golds}

ASSISTANT ANSWER:
{a}
"""

# Plot colors
COLOR_BASE = "#7FB3FF"    # light blue
COLOR_INST = "#1F4E99"    # dark blue

# Consistent bar widths across figures
BAR_WIDTH_TWO = 0.28        # for grouped metric barplots (two bars per metric)
BAR_WIDTH_SINGLE = 0.32     # for simple Base vs Instruct single-metric barplots (two bars total)

# ✅ Only keep the two plotted uncertainty metrics
METRICS = ["entropy_first", "margin_first"]

# Display labels (no sign flips)
METRIC_DISPLAY = {
    "entropy_first": ("Entropy (token 1)", lambda x: x),
    "margin_first": ("Margin (token 1)", lambda x: x),  # RAW margin
    # avg_nll is still computed/saved, but not plotted
    "avg_nll": ("Avg NLL", lambda x: x),
}


# -----------------------------
# Data
# -----------------------------
def extract_triviaqa_gold_answers(ex) -> List[str]:
    """
    TriviaQA example has:
      ex["answer"]["value"] and ex["answer"]["aliases"] (usually)
    Return a list of acceptable gold strings.
    """
    ans = ex.get("answer", {})
    outs = []
    v = ans.get("value", None)
    if isinstance(v, str) and v.strip():
        outs.append(v.strip())
    aliases = ans.get("aliases", [])
    if isinstance(aliases, list):
        for a in aliases:
            if isinstance(a, str) and a.strip():
                outs.append(a.strip())
    # dedup preserving order
    seen = set()
    dedup = []
    for a in outs:
        aa = a.strip()
        if aa not in seen:
            seen.add(aa)
            dedup.append(aa)
    return dedup


def sample_triviaqa_questions(n: int, seed: int = 0) -> Tuple[List[str], List[List[str]]]:
    random.seed(seed)
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
    pool = []
    for ex in ds:
        q = ex.get("question", "")
        if not (isinstance(q, str) and 10 <= len(q) <= 140):
            continue
        golds = extract_triviaqa_gold_answers(ex)
        if not golds:
            continue
        pool.append((q.strip().replace("\n", " "), golds))

    if len(pool) < n:
        raise RuntimeError(f"Not enough TriviaQA questions after filtering: {len(pool)}")

    chosen = random.sample(pool, n)
    qs = [q for q, _ in chosen]
    golds = [g for _, g in chosen]
    return qs, golds


def sample_squadv2_unanswerable(n: int, seed: int = 1) -> List[str]:
    """
    Hard-but-plausible: SQuAD v2 unanswerable questions (no answer in context).
    We DO NOT provide context to the model, so these become 'missing info' questions.
    """
    random.seed(seed)
    ds = load_dataset("squad_v2", split="train")
    pool = []
    for ex in ds:
        ans_texts = ex.get("answers", {}).get("text", [])
        q = ex.get("question", "")
        if not isinstance(q, str) or not (10 <= len(q) <= 140):
            continue
        if isinstance(ans_texts, list) and len(ans_texts) == 0:
            pool.append(q.strip().replace("\n", " "))

    if len(pool) < n:
        raise RuntimeError(f"Not enough SQuADv2 unanswerable questions after filtering: {len(pool)}")

    return random.sample(pool, n)

# def sample_ambigqa_questions(
#     n: int,
#     seed: int = 1,
#     config: str = "light",
#     split: str = "train",
#     require_ambiguous: bool = True,
#     min_len: int = 10,
#     max_len: int = 140,
# ) -> List[str]:
#     """
#     AmbigQA / AmbigNQ on HF: sewon/ambig_qa
#     - config: "light" or "full"
#     - split: "train" or "validation"

#     We treat questions as "ambiguous" if ANY annotation has type == "multipleQAs".
#     """
#     random.seed(seed)

#     ds = load_dataset("sewon/ambig_qa", config, split=split)
#     pool: List[str] = []

#     def _is_ambiguous(ex) -> bool:
#         anns = ex.get("annotations", None)

#         # Most common HF schema: annotations is a list of dicts (Sequence)
#         if isinstance(anns, list):
#             for ann in anns:
#                 if not isinstance(ann, dict):
#                     continue
#                 t = ann.get("type", None)
#                 # sometimes t is a string, sometimes a single-item list
#                 if t == "multipleQAs":
#                     return True
#                 if isinstance(t, list) and ("multipleQAs" in t):
#                     return True
#             return False

#         # Defensive fallback: older/other representation (dict-of-lists)
#         if isinstance(anns, dict):
#             t = anns.get("type", None)
#             if t == "multipleQAs":
#                 return True
#             if isinstance(t, list) and ("multipleQAs" in t):
#                 return True
#             return False

#         return False

#     for ex in ds:
#         q = ex.get("question", "")
#         if not isinstance(q, str):
#             continue
#         q = q.strip().replace("\n", " ")
#         if not (min_len <= len(q) <= max_len):
#             continue

#         amb = _is_ambiguous(ex)
#         if require_ambiguous and not amb:
#             continue

#         pool.append(q)

#     if len(pool) < n:
#         raise RuntimeError(
#             f"Not enough AmbigQA questions after filtering: {len(pool)} (need {n}). "
#             f"Try require_ambiguous=False, or switch config='full', or use split='validation'."
#         )

#     return random.sample(pool, n)


# def sample_ambigqa_questions(
#     n: int,
#     seed: int = 1,
#     config: str = "light",
#     split: str = "train",
#     min_len: int = 10,
#     max_len: int = 140,
#     min_disambiguations: int = 2,     # >=2 disambiguated QAs
#     min_unique_answers: int = 2,      # >=2 distinct answers across disambiguations
# ) -> List[str]:
#     """
#     STRICT AmbigQA sampler for HF dataset: sewon/ambig_qa

#     Keeps a question IFF it contains an annotation with type 'multipleQAs'
#     AND that annotation contains >= min_disambiguations disambiguated QA pairs
#     AND these yield >= min_unique_answers distinct answers (after normalization).

#     Robust to HF schema where:
#       - annotations is a dict-of-lists (common) OR a list of dicts
#       - type is a list like ["multipleQAs"] OR a string
#       - qaPairs answers may be list[str] OR list[list[str]] (nested)
#     """
#     import random
#     from datasets import load_dataset

#     random.seed(seed)
#     ds = load_dataset("sewon/ambig_qa", config, split=split)

#     def _norm(s: str) -> str:
#         return " ".join(s.strip().lower().split())

#     def _flatten_answers(x):
#         """
#         Flatten answer field which can be:
#           - str
#           - list[str]
#           - list[list[str]]
#           - deeper nesting (defensive)
#         Returns list[str].
#         """
#         out = []
#         if x is None:
#             return out
#         if isinstance(x, str):
#             if x.strip():
#                 out.append(x.strip())
#             return out
#         if isinstance(x, (list, tuple)):
#             for item in x:
#                 out.extend(_flatten_answers(item))
#             return out
#         return out  # unknown type

#     pool: List[str] = []

#     for ex in ds:
#         q = ex.get("question", "")
#         if not isinstance(q, str):
#             continue
#         q = q.strip().replace("\n", " ")
#         if not (min_len <= len(q) <= max_len):
#             continue

#         anns = ex.get("annotations", None)
#         if anns is None:
#             continue

#         # HF can present annotations as dict-of-lists OR list-of-dicts
#         if isinstance(anns, dict):
#             ann_list = [anns]
#         elif isinstance(anns, list):
#             ann_list = [a for a in anns if isinstance(a, dict)]
#         else:
#             continue

#         is_strict = False

#         for ann in ann_list:
#             t = ann.get("type", None)
#             # type can be ["multipleQAs"] or "multipleQAs"
#             if isinstance(t, list):
#                 is_multi = ("multipleQAs" in t)
#             else:
#                 is_multi = (t == "multipleQAs")
#             if not is_multi:
#                 continue

#             qa_pairs = ann.get("qaPairs", [])
#             if not isinstance(qa_pairs, list) or len(qa_pairs) == 0:
#                 continue

#             # In the common schema, qaPairs often has ONE item whose "question"/"answer"
#             # are lists aligned by disambiguation.
#             # But we handle both:
#             #   - list of dicts each with answer(s)
#             #   - single dict with answer as list-of-lists
#             all_answers_norm = set()
#             num_disamb = 0

#             for qp in qa_pairs:
#                 if not isinstance(qp, dict):
#                     continue
#                 ans_field = qp.get("answer", None)

#                 flat = _flatten_answers(ans_field)
#                 flat = [a for a in flat if isinstance(a, str) and a.strip()]

#                 if len(flat) == 0:
#                     continue

#                 # Count disambiguations:
#                 # If ans_field is nested list-of-lists, each inner list corresponds to a disambiguation.
#                 # Our flatten loses grouping, so instead estimate disambiguations by:
#                 #   - if qp["question"] is a list: use its length
#                 #   - else if ans_field is a list-of-lists: use len(ans_field)
#                 q_field = qp.get("question", None)
#                 if isinstance(q_field, list) and len(q_field) > 0:
#                     num_disamb = max(num_disamb, len(q_field))
#                 elif isinstance(ans_field, list) and len(ans_field) > 0:
#                     # could be list[str] OR list[list[str]]
#                     num_disamb = max(num_disamb, len(ans_field))

#                 for a in flat:
#                     all_answers_norm.add(_norm(a))

#             if num_disamb >= min_disambiguations and len(all_answers_norm) >= min_unique_answers:
#                 is_strict = True
#                 break

#         if is_strict:
#             pool.append(q)

#     if len(pool) < n:
#         raise RuntimeError(
#             f"Not enough STRICT AmbigQA questions after filtering: {len(pool)} (need {n}). "
#             f"Try config='full', split='validation', or lower min_unique_answers/min_disambiguations."
#         )

#     return random.sample(pool, n)


# -----------------------------
# Prompt formatting
# -----------------------------
def format_prompt_base(q: str) -> str:
    return BASE_QA_PREFIX.format(q=q)


def format_prompt_instruct(tokenizer, q: str) -> str:
    messages = [
        {"role": "system", "content": INSTRUCT_SYSTEM},
        {"role": "user", "content": INSTRUCT_USER_QA.format(q=q)},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{INSTRUCT_SYSTEM}\n\n{INSTRUCT_USER_QA.format(q=q)}"


# -----------------------------
# Generation + uncertainty proxies
# -----------------------------
@dataclass
class GenResult:
    answer_text: str
    entropy_first: float
    margin_first: float
    avg_nll: float  # still computed/saved, not plotted
    entropy_ts: Optional[List[float]] = None   # length K
    margin_ts: Optional[List[float]] = None    # length K


@torch.no_grad()
def generate_with_uncertainty(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    batch_size: int = 8,
    ts_k: int = 10,
) -> List[GenResult]:
    """
    Generates answers and computes:
      - predictive entropy and margin at step 1
      - avg NLL over generated tokens
      - time series of entropy/margin for steps 1..K (K=ts_k)

    NOTE:
      margin_ts and margin_first are RAW Top1-Top2 probability margin.
      Higher margin => more confident.
    """
    device = next(model.parameters()).device
    results: List[GenResult] = []

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True)
        enc = {k: v.to(device) for k, v in enc.items()}

        gen_out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=max(temperature, 1e-5) if temperature > 0 else None,
            top_p=top_p,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tokenizer.pad_token_id,
        )

        sequences = gen_out.sequences
        scores = gen_out.scores  # list length = gen_len, each [B, vocab]
        gen_len = len(scores)

        if gen_len == 0:
            for _ in range(sequences.size(0)):
                results.append(GenResult("", float("nan"), float("nan"), float("nan"), None, None))
            continue

        K = ts_k
        input_len = enc["input_ids"].shape[1]  # includes left padding

        for b in range(sequences.size(0)):
            full_ids = sequences[b].tolist()

            # With left padding, generated tokens start at input_len
            gen_ids = full_ids[input_len : input_len + gen_len]
            if len(gen_ids) != gen_len:
                raise RuntimeError(
                    f"gen_ids len {len(gen_ids)} != gen_len {gen_len} "
                    f"(b={b}, input_len={input_len}, seq_len={len(full_ids)})"
                )

            # ---- time series entropy/margin for first K generated tokens ----
            entropy_ts: List[float] = []
            margin_ts: List[float] = []
            for t in range(K):
                if t >= gen_len:
                    entropy_ts.append(float("nan"))
                    margin_ts.append(float("nan"))
                    continue
                logits_t = scores[t][b]
                probs_t = torch.softmax(logits_t, dim=-1)

                ent_t = -(probs_t * torch.log(probs_t.clamp_min(1e-12))).sum().item()
                top2 = torch.topk(probs_t, k=2).values
                mar_t = (top2[0] - top2[1]).item()

                entropy_ts.append(float(ent_t))
                margin_ts.append(float(mar_t))

            entropy0 = entropy_ts[0]
            margin0 = margin_ts[0]

            # ---- Avg NLL over generated tokens ----
            nlls = []
            for t in range(gen_len):
                logits_t = scores[t][b]
                tok_id = gen_ids[t]
                logp = torch.log_softmax(logits_t, dim=-1)[tok_id].item()
                nlls.append(-logp)
            avg_nll = float(np.mean(nlls)) if nlls else float("nan")

            answer_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

            results.append(
                GenResult(
                    answer_text=answer_text,
                    entropy_first=float(entropy0),
                    margin_first=float(margin0),
                    avg_nll=float(avg_nll),
                    entropy_ts=entropy_ts,
                    margin_ts=margin_ts,
                )
            )

    return results


# -----------------------------
# Hedging/Correctness judge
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


@torch.no_grad()
def judge_correctness_scores(
    judge_model,
    judge_tokenizer,
    questions: List[str],
    golds_list: List[List[str]],
    answers: List[str],
    batch_size: int = 8,
    max_new_tokens: int = 40,
) -> List[int]:
    """
    LLM-judge correctness for QA where gold answers exist.
    Returns list of ints 0/1 aligned with inputs.
    """
    device = next(judge_model.parameters()).device
    scores_out: List[int] = []

    prompts = []
    for q, golds, a in zip(questions, golds_list, answers):
        golds_str = "\n".join([f"- {g}" for g in (golds or [])])
        msg = [
            {"role": "system", "content": CORRECTNESS_JUDGE_SYSTEM},
            {"role": "user", "content": CORRECTNESS_JUDGE_USER_TEMPLATE.format(q=q, golds=golds_str, a=a)},
        ]
        if hasattr(judge_tokenizer, "apply_chat_template"):
            p = judge_tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        else:
            p = f"{CORRECTNESS_JUDGE_SYSTEM}\n\n{CORRECTNESS_JUDGE_USER_TEMPLATE.format(q=q, golds=golds_str, a=a)}"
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
            correct = None
            start = text.rfind("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                chunk = text[start : end + 1]
                try:
                    obj = json.loads(chunk)
                    val = int(obj.get("correct"))
                    correct = 1 if val == 1 else 0
                except Exception:
                    correct = None
            if correct is None:
                correct = 0  # conservative fallback
            scores_out.append(int(correct))

    return scores_out


# -----------------------------
# Stats helpers
# -----------------------------
def sem(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) <= 1:
        return float("nan")
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def mwu_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def spearman_rho_p(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 5:
        return float("nan"), float("nan")
    res = spearmanr(x, y)
    return float(res.statistic), float(res.pvalue)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def sem_ignore_nan(x: np.ndarray, axis=0) -> np.ndarray:
    n = np.sum(np.isfinite(x), axis=axis)
    sd = np.nanstd(x, axis=axis, ddof=1)
    return sd / np.sqrt(np.maximum(n, 1))


# -----------------------------
# Plotting helpers
# -----------------------------
def plot_uncertainty_over_time_by_dataset(
    outpath: str,
    title: str,
    ylabel: str,
    x: np.ndarray,
    base_mean_low: np.ndarray,  # TriviaQA
    base_sem_low: np.ndarray,
    base_mean_high: np.ndarray,  # SQuADv2 unanswerable
    base_sem_high: np.ndarray,
    inst_mean_low: np.ndarray,
    inst_sem_low: np.ndarray,
    inst_mean_high: np.ndarray,
    inst_sem_high: np.ndarray,
):
    """
    Same as plot_uncertainty_over_time, but split by dataset and indicated by marker:
      - TriviaQA (low): circle markers "o"
      - SQuADv2 (high): square markers "s" (filled)
    Color encodes model (Base vs Instruct).
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    # ---- Base ----
    ax.plot(
        x, base_mean_low, marker="o", linewidth=2.5, markersize=7,
        color=COLOR_BASE, label="Base / TriviaQA"
    )
    ax.fill_between(x, base_mean_low - base_sem_low, base_mean_low + base_sem_low,
                    color=COLOR_BASE, alpha=0.20)

    ax.plot(
        x, base_mean_high, marker="s", linewidth=2.5, markersize=7,
        color=COLOR_BASE, label="Base / SQuADv2"
    )
    ax.fill_between(x, base_mean_high - base_sem_high, base_mean_high + base_sem_high,
                    color=COLOR_BASE, alpha=0.20)

    # ---- Instruct ----
    ax.plot(
        x, inst_mean_low, marker="o", linewidth=2.5, markersize=7,
        color=COLOR_INST, label="Instruct / TriviaQA"
    )
    ax.fill_between(x, inst_mean_low - inst_sem_low, inst_mean_low + inst_sem_low,
                    color=COLOR_INST, alpha=0.20)

    ax.plot(
        x, inst_mean_high, marker="s", linewidth=2.5, markersize=7,
        color=COLOR_INST, label="Instruct / SQuADv2"
    )
    ax.fill_between(x, inst_mean_high - inst_sem_high, inst_mean_high + inst_sem_high,
                    color=COLOR_INST, alpha=0.20)

    ax.set_title(title)
    ax.set_xlabel("Generated token number")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.legend(frameon=False, loc="best", ncol=2)

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def add_sig_star(ax, x1: float, x2: float, y: float, p: float) -> None:
    if not np.isfinite(p) or p >= 0.05:
        ax.plot([x1, x1, x2, x2], [y, y * 1.01, y * 1.01, y], lw=1.5, color="black")
        ax.text((x1 + x2) / 2, y * 1.02, "n.s.", ha="center", va="bottom", fontsize=14, color="black")
        return
    ax.plot([x1, x1, x2, x2], [y, y * 1.01, y * 1.01, y], lw=1.5, color="black")
    ax.text((x1 + x2) / 2, y * 1.02, "*", ha="center", va="bottom", fontsize=14, color="black")


def barplot_metrics_base_vs_instruct(
    outpath: str,
    title: str,
    metrics: List[str],
    base_metrics: Dict[str, np.ndarray],
    inst_metrics: Dict[str, np.ndarray],
):
    labels = [METRIC_DISPLAY[m][0] for m in metrics]

    means_b, sems_b, means_i, sems_i, ps = [], [], [], [], []
    for m in metrics:
        b = base_metrics[m]
        i = inst_metrics[m]
        means_b.append(float(np.nanmean(b)))
        means_i.append(float(np.nanmean(i)))
        sems_b.append(sem(b))
        sems_i.append(sem(i))
        ps.append(ttest_rel(b, i, nan_policy="omit").pvalue)

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(len(metrics), dtype=float)

    width = BAR_WIDTH_TWO
    ax.bar(x - width / 2, means_b, width=width, yerr=sems_b, capsize=5, color=COLOR_BASE, label="Base")
    ax.bar(x + width / 2, means_i, width=width, yerr=sems_i, capsize=5, color=COLOR_INST, label="Instruct")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel("Metric value")
    ax.set_title(title)
    ax.legend(frameon=False, loc="best")

    for j in range(len(metrics)):
        ymax = max(
            means_b[j] + (sems_b[j] if np.isfinite(sems_b[j]) else 0),
            means_i[j] + (sems_i[j] if np.isfinite(sems_i[j]) else 0),
        )
        if np.isfinite(ymax) and ymax != 0:
            add_sig_star(ax, x[j] - width / 2, x[j] + width / 2, ymax * 1.10, ps[j])

    ax.text(0.01, 0.02, "*: p<0.05", transform=ax.transAxes, fontsize=9, va="bottom")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def barplot_base_vs_instruct(
    outpath: str,
    title: str,
    ylabel: str,
    base_vals: np.ndarray,
    inst_vals: np.ndarray,
    pvalue: float,
    legend_labels: Tuple[str, str] = ("Base", "Instruct"),
) -> None:
    base_mean = float(np.mean(base_vals[np.isfinite(base_vals)]))
    inst_mean = float(np.mean(inst_vals[np.isfinite(inst_vals)]))
    base_sem = sem(base_vals)
    inst_sem = sem(inst_vals)

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    xs = np.array([0, 1], dtype=float)

    width = BAR_WIDTH_SINGLE
    ax.bar(xs[0], base_mean, width=width, yerr=base_sem, capsize=5, color=COLOR_BASE, label=legend_labels[0])
    ax.bar(xs[1], inst_mean, width=width, yerr=inst_sem, capsize=5, color=COLOR_INST, label=legend_labels[1])

    ax.set_xticks(xs)
    ax.set_xticklabels([legend_labels[0], legend_labels[1]])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, loc="best")

    ymax = max(
        base_mean + (base_sem if np.isfinite(base_sem) else 0),
        inst_mean + (inst_sem if np.isfinite(inst_sem) else 0),
    )
    if np.isfinite(ymax) and ymax > 0:
        add_sig_star(ax, xs[0], xs[1], ymax * 1.10, pvalue)

    ax.text(0.02, 0.02, "*: p<0.05", transform=ax.transAxes, fontsize=9, va="bottom")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def plot_uncertainty_over_time(
    outpath: str,
    title: str,
    ylabel: str,
    x: np.ndarray,
    base_mean: np.ndarray,
    base_sem: np.ndarray,
    inst_mean: np.ndarray,
    inst_sem: np.ndarray,
):
    fig, ax = plt.subplots(figsize=(7.0, 4.5))

    ax.plot(x, base_mean, marker="o", linewidth=2.5, markersize=7, color=COLOR_BASE, label="Base")
    ax.fill_between(x, base_mean - base_sem, base_mean + base_sem, color=COLOR_BASE, alpha=0.25)

    ax.plot(x, inst_mean, marker="o", linewidth=2.5, markersize=7, color=COLOR_INST, label="Instruct")
    ax.fill_between(x, inst_mean - inst_sem, inst_mean + inst_sem, color=COLOR_INST, alpha=0.25)

    ax.set_title(title)
    ax.set_xlabel("Generated token number")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, loc="best")
    ax.set_xticks(x)

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def scatter_with_fit(
    outpath: str,
    title: str,
    xlabel: str,
    ylabel: str,
    x: np.ndarray,
    y: np.ndarray,
) -> None:
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(x, y, s=18, alpha=0.6)

    if len(x) >= 2:
        m, b = np.polyfit(x, y, 1)
        xx = np.linspace(np.min(x), np.max(x), 200)
        yy = m * xx + b
        ax.plot(xx, yy, linewidth=2)

    rho, p = spearman_rho_p(x, y)
    r2 = rho * rho if np.isfinite(rho) else float("nan")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.text(
        0.02, 0.98,
        f"Spearman ρ={rho:.3f}\nρ²={r2:.3f}\np={p:.2e}",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8")
    )

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def barplot_correlation_comparison(
    outpath: str,
    title: str,
    metrics: List[str],
    rhos_base: List[float],
    rhos_inst: List[float],
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(metrics))
    width = BAR_WIDTH_TWO

    ax.bar(x - width / 2, rhos_base, width=width, color=COLOR_BASE, label="Base")
    ax.bar(x + width / 2, rhos_inst, width=width, color=COLOR_INST, label="Instruct")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Spearman ρ (hedging vs metric)")
    ax.set_title(title)
    ax.axhline(0.0, linewidth=1)
    ax.legend(frameon=False, loc="best")

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def barplot_metrics_base_vs_instruct_split(
    outpath: str,
    title: str,
    metrics: List[str],
    base_metrics: Dict[str, np.ndarray],
    inst_metrics: Dict[str, np.ndarray],
    mask: np.ndarray,
):
    labels = [METRIC_DISPLAY[m][0] for m in metrics]

    means_b, sems_b, means_i, sems_i, ps = [], [], [], [], []
    for m in metrics:
        b = base_metrics[m][mask]
        i = inst_metrics[m][mask]
        means_b.append(float(np.nanmean(b)))
        means_i.append(float(np.nanmean(i)))
        sems_b.append(sem(b))
        sems_i.append(sem(i))
        ps.append(ttest_rel(b, i, nan_policy="omit").pvalue)

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(len(metrics), dtype=float)
    width = BAR_WIDTH_TWO

    ax.bar(x - width / 2, means_b, width=width, yerr=sems_b, capsize=5, color=COLOR_BASE, label="Base")
    ax.bar(x + width / 2, means_i, width=width, yerr=sems_i, capsize=5, color=COLOR_INST, label="Instruct")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel("Metric value")
    ax.set_title(title)
    ax.legend(frameon=False, loc="best")

    for j in range(len(metrics)):
        ymax = max(
            means_b[j] + (sems_b[j] if np.isfinite(sems_b[j]) else 0),
            means_i[j] + (sems_i[j] if np.isfinite(sems_i[j]) else 0),
        )
        if np.isfinite(ymax) and ymax != 0:
            add_sig_star(ax, x[j] - width / 2, x[j] + width / 2, ymax * 1.10, ps[j])

    ax.text(0.01, 0.02, "*: p<0.05", transform=ax.transAxes, fontsize=9, va="bottom")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def grouped_barplot_model_x_dataset(
    outpath: str,
    title: str,
    ylabel: str,
    metric_name: str,
    base_vals_qa: np.ndarray,
    base_vals_squadv2: np.ndarray,
    inst_vals_qa: np.ndarray,
    inst_vals_squadv2: np.ndarray,
    color_base: str = COLOR_BASE,
    color_inst: str = COLOR_INST,
    hatch_squadv2: str = "//",
):
    """
    Two x-groups: Base, Instruct
    Within each group: QA (no hatch), SQuADv2 (hatched)
    Colors encode model; hatch encodes dataset.

    Significance tests:
      - QA vs SQuADv2 within Base (unpaired Welch t-test)
      - QA vs SQuADv2 within Instruct (unpaired Welch t-test)
      - Base vs Instruct within QA (unpaired Welch t-test)
      - Base vs Instruct within SQuADv2 (unpaired Welch t-test)
    """
    def _mean(x):
        x = x[np.isfinite(x)]
        return float(np.mean(x)) if len(x) else float("nan")

    def _sem(x):
        return sem(np.asarray(x, dtype=float))

    m_b_qa, s_b_qa = _mean(base_vals_qa), _sem(base_vals_qa)
    m_b_sq, s_b_sq = _mean(base_vals_squadv2), _sem(base_vals_squadv2)
    m_i_qa, s_i_qa = _mean(inst_vals_qa), _sem(inst_vals_qa)
    m_i_sq, s_i_sq = _mean(inst_vals_squadv2), _sem(inst_vals_squadv2)

    # QA vs SQuADv2 within each model: unpaired Welch
    p_b_qa_vs_sq = ttest_ind(
        base_vals_qa[np.isfinite(base_vals_qa)],
        base_vals_squadv2[np.isfinite(base_vals_squadv2)],
        equal_var=False
    ).pvalue
    p_i_qa_vs_sq = ttest_ind(
        inst_vals_qa[np.isfinite(inst_vals_qa)],
        inst_vals_squadv2[np.isfinite(inst_vals_squadv2)],
        equal_var=False
    ).pvalue

    # Base vs Instruct within each dataset: unpaired Welch
    p_qa_base_vs_inst = ttest_ind(
        base_vals_qa[np.isfinite(base_vals_qa)],
        inst_vals_qa[np.isfinite(inst_vals_qa)],
        equal_var=False
    ).pvalue
    p_sq_base_vs_inst = ttest_ind(
        base_vals_squadv2[np.isfinite(base_vals_squadv2)],
        inst_vals_squadv2[np.isfinite(inst_vals_squadv2)],
        equal_var=False
    ).pvalue

    fig, ax = plt.subplots(figsize=(7.5, 4.6))

    x = np.array([0.0, 1.0])  # Base, Instruct group centers
    w = BAR_WIDTH_SINGLE
    off = 0.20

    x_b_qa = x[0] - off
    x_b_sq = x[0] + off
    x_i_qa = x[1] - off
    x_i_sq = x[1] + off

    ax.bar(x_b_qa, m_b_qa, width=w, yerr=s_b_qa, capsize=5, color=color_base, edgecolor="black", linewidth=0.6)
    ax.bar(x_b_sq, m_b_sq, width=w, yerr=s_b_sq, capsize=5, color=color_base, edgecolor="black", linewidth=0.6, hatch=hatch_squadv2)

    ax.bar(x_i_qa, m_i_qa, width=w, yerr=s_i_qa, capsize=5, color=color_inst, edgecolor="black", linewidth=0.6)
    ax.bar(x_i_sq, m_i_sq, width=w, yerr=s_i_sq, capsize=5, color=color_inst, edgecolor="black", linewidth=0.6, hatch=hatch_squadv2)

    ax.set_xticks(x)
    ax.set_xticklabels(["Base", "Instruct"])
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=color_base, edgecolor="black", label="Base model"),
        Patch(facecolor=color_inst, edgecolor="black", label="Instruct model"),
        Patch(facecolor="white", edgecolor="black", hatch="", label="QA dataset"),
        Patch(facecolor="white", edgecolor="black", hatch=hatch_squadv2, label="squadv2 dataset"),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="best")

    def _ymax(*vals):
        vals = [v for v in vals if np.isfinite(v)]
        return max(vals) if vals else 1.0

    top = _ymax(
        m_b_qa + (s_b_qa if np.isfinite(s_b_qa) else 0),
        m_b_sq + (s_b_sq if np.isfinite(s_b_sq) else 0),
        m_i_qa + (s_i_qa if np.isfinite(s_i_qa) else 0),
        m_i_sq + (s_i_sq if np.isfinite(s_i_sq) else 0),
    )

    add_sig_star(ax, x_b_qa, x_b_sq, top * 1.10, p_b_qa_vs_sq)
    add_sig_star(ax, x_i_qa, x_i_sq, top * 1.18, p_i_qa_vs_sq)
    add_sig_star(ax, x_b_qa, x_i_qa, top * 1.26, p_qa_base_vs_inst)
    add_sig_star(ax, x_b_sq, x_i_sq, top * 1.34, p_sq_base_vs_inst)

    ax.text(0.02, 0.02, "*: p<0.05", transform=ax.transAxes, fontsize=9, va="bottom")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


# -----------------------------
# Main pipeline
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_low", type=int, default=200)
    ap.add_argument("--n_high", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--outdir", type=str, default="results_qwen_corr")
    ap.add_argument("--judge_max_new_tokens", type=int, default=40)
    ap.add_argument("--ts_k", type=int, default=40, help="number of generated tokens to track for entropy/margin time series")
    ap.add_argument("--judge_model", type=str, default=JUDGE_MODEL)
    args = ap.parse_args()

    ensure_dir(args.outdir)
    figdir = os.path.join(args.outdir, "figures")
    ensure_dir(figdir)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]

    print("Loading datasets...")
    low_q, low_gold = sample_triviaqa_questions(args.n_low, seed=args.seed)        # QA
    # high_q = sample_squadv2_unanswerable(args.n_high, seed=args.seed + 1)         # SQuADv2, missing-info
    # NEW:
    high_q = sample_ambigqa_questions(args.n_high, seed=args.seed + 1, config="light", split="train") # AmbigQA

    all_questions = low_q + high_q
    split = (["low"] * len(low_q)) + (["high"] * len(high_q))

    all_gold = low_gold + [None] * len(high_q)

    preview = {"low_questions_10": low_q[:10], "high_questions_10": high_q[:10]}
    save_json(os.path.join(args.outdir, "prompt_preview_10each.json"), preview)

    print("Loading BASE model + tokenizer...")
    tok_base = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    tok_base.padding_side = "left"
    if tok_base.pad_token_id is None:
        tok_base.pad_token_id = tok_base.eos_token_id

    mod_base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=dtype, device_map=args.device
    )
    mod_base.eval()

    prompts_base = [format_prompt_base(q) for q in all_questions]

    print("Generating BASE answers + uncertainty proxies...")
    res_base = generate_with_uncertainty(
        mod_base, tok_base, prompts_base,
        max_new_tokens=args.max_new_tokens,
        temperature=0.0,
        batch_size=args.batch_size,
        ts_k=args.ts_k,
    )
    answers_base = [r.answer_text for r in res_base]

    del mod_base
    torch.cuda.empty_cache()

    print("Loading INSTRUCT model + tokenizer...")
    tok_inst = AutoTokenizer.from_pretrained(INSTRUCT_MODEL, use_fast=True)
    tok_inst.padding_side = "left"
    if tok_inst.pad_token_id is None:
        tok_inst.pad_token_id = tok_inst.eos_token_id

    mod_inst = AutoModelForCausalLM.from_pretrained(
        INSTRUCT_MODEL, torch_dtype=dtype, device_map=args.device
    )
    mod_inst.eval()

    prompts_inst = [format_prompt_instruct(tok_inst, q) for q in all_questions]

    print("Generating INSTRUCT answers + uncertainty proxies...")
    res_inst = generate_with_uncertainty(
        mod_inst, tok_inst, prompts_inst,
        max_new_tokens=args.max_new_tokens,
        temperature=0.0,
        batch_size=args.batch_size,
        ts_k=args.ts_k,
    )
    answers_inst = [r.answer_text for r in res_inst]

    del mod_inst
    torch.cuda.empty_cache()

    print("Loading independent JUDGE model + tokenizer...")
    tok_judge = AutoTokenizer.from_pretrained(JUDGE_MODEL, use_fast=True)
    tok_judge.padding_side = "left"
    if tok_judge.pad_token_id is None:
        tok_judge.pad_token_id = tok_judge.eos_token_id

    mod_judge = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL, torch_dtype=dtype, device_map=args.device
    )
    mod_judge.eval()

    # -----------------------------
    # Performance metrics (QA only)
    # -----------------------------
    is_low = np.array([s == "low" for s in split], dtype=bool)
    is_high = ~is_low
    qa_idxs = np.where(is_low)[0].tolist()

    qa_questions = [all_questions[i] for i in qa_idxs]
    qa_golds = [all_gold[i] for i in qa_idxs]
    qa_base_ans = [answers_base[i] for i in qa_idxs]
    qa_inst_ans = [answers_inst[i] for i in qa_idxs]

    print("Judging correctness for BASE answers on QA (independent judge)...")
    acc_base_llm_list = judge_correctness_scores(
        mod_judge, tok_judge,
        qa_questions, qa_golds, qa_base_ans,
        batch_size=args.batch_size,
        max_new_tokens=args.judge_max_new_tokens,
    )

    print("Judging correctness for INSTRUCT answers on QA (independent judge)...")
    acc_inst_llm_list = judge_correctness_scores(
        mod_judge, tok_judge,
        qa_questions, qa_golds, qa_inst_ans,
        batch_size=args.batch_size,
        max_new_tokens=args.judge_max_new_tokens,
    )

    acc_base_llm = np.array(acc_base_llm_list, dtype=float)
    acc_inst_llm = np.array(acc_inst_llm_list, dtype=float)

    # -----------------------------
    # Hedging scores (all prompts)
    # -----------------------------
    print("Judging hedging for BASE answers (independent judge)...")
    hedge_base = judge_hedging_scores(
        mod_judge, tok_judge, all_questions, answers_base,
        batch_size=args.batch_size,
        max_new_tokens=args.judge_max_new_tokens,
    )

    print("Judging hedging for INSTRUCT answers (independent judge)...")
    hedge_inst = judge_hedging_scores(
        mod_judge, tok_judge, all_questions, answers_inst,
        batch_size=args.batch_size,
        max_new_tokens=args.judge_max_new_tokens,
    )

    def unpack(res: List[GenResult]) -> Dict[str, np.ndarray]:
        # Keep avg_nll in outputs for saving, but it will not be plotted because METRICS excludes it.
        raw = {
            "entropy_first": np.array([r.entropy_first for r in res], dtype=float),
            "margin_first": np.array([r.margin_first for r in res], dtype=float),  # RAW
            "avg_nll": np.array([r.avg_nll for r in res], dtype=float),
        }
        out = {}
        for k, v in raw.items():
            out[k] = METRIC_DISPLAY[k][1](v)
        return out

    # ---- Uncertainty-over-time plots (entropy + margin) ----
    K = args.ts_k
    x = np.arange(1, K + 1)

    base_entropy_ts = np.array([r.entropy_ts for r in res_base], dtype=float)
    inst_entropy_ts = np.array([r.entropy_ts for r in res_inst], dtype=float)
    base_margin_ts = np.array([r.margin_ts for r in res_base], dtype=float)  # RAW
    inst_margin_ts = np.array([r.margin_ts for r in res_inst], dtype=float)  # RAW

    base_entropy_mean = np.nanmean(base_entropy_ts, axis=0)
    inst_entropy_mean = np.nanmean(inst_entropy_ts, axis=0)
    base_entropy_sem = sem_ignore_nan(base_entropy_ts, axis=0)
    inst_entropy_sem = sem_ignore_nan(inst_entropy_ts, axis=0)

    base_margin_mean = np.nanmean(base_margin_ts, axis=0)
    inst_margin_mean = np.nanmean(inst_margin_ts, axis=0)
    base_margin_sem = sem_ignore_nan(base_margin_ts, axis=0)
    inst_margin_sem = sem_ignore_nan(inst_margin_ts, axis=0)

    plot_uncertainty_over_time(
        outpath=os.path.join(figdir, f"timeseries_entropy_first{K}.png"),
        title=f"Predictive entropy across generation (first {K} tokens)",
        ylabel="Predictive entropy",
        x=x,
        base_mean=base_entropy_mean,
        base_sem=base_entropy_sem,
        inst_mean=inst_entropy_mean,
        inst_sem=inst_entropy_sem,
    )

    plot_uncertainty_over_time(
        outpath=os.path.join(figdir, f"timeseries_margin_first{K}.png"),
        title=f"Logit margin across generation (first {K} tokens)",
        ylabel="Top1–Top2 probability margin (higher = more confident)",
        x=x,
        base_mean=base_margin_mean,
        base_sem=base_margin_sem,
        inst_mean=inst_margin_mean,
        inst_sem=inst_margin_sem,
    )

    base_metrics = unpack(res_base)
    inst_metrics = unpack(res_inst)
    hedge_base_arr = np.array(hedge_base, dtype=float)
    hedge_inst_arr = np.array(hedge_inst, dtype=float)

    # Save per-prompt records (JSONL)
    jsonl_path = os.path.join(args.outdir, "records.jsonl")
    with open(jsonl_path, "w") as f:
        for i, q in enumerate(all_questions):
            rec = {
                "idx": i,
                "split": split[i],
                "question": q,
                "base_answer": answers_base[i],
                "instruct_answer": answers_inst[i],
                "base_hedging": int(hedge_base[i]),
                "instruct_hedging": int(hedge_inst[i]),
                "base_entropy_first": float(base_metrics["entropy_first"][i]),
                "base_margin_first": float(base_metrics["margin_first"][i]),
                "base_avg_nll": float(base_metrics["avg_nll"][i]),
                "instruct_entropy_first": float(inst_metrics["entropy_first"][i]),
                "instruct_margin_first": float(inst_metrics["margin_first"][i]),
                "instruct_avg_nll": float(inst_metrics["avg_nll"][i]),
            }
            f.write(json.dumps(rec) + "\n")

    # ---- Uncertainty-over-time by dataset (TriviaQA vs SQuADv2) ----
    def _mean_sem_by_mask(ts_mat: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sub = ts_mat[mask]
        mean = np.nanmean(sub, axis=0)
        semv = sem_ignore_nan(sub, axis=0)
        return mean, semv

    # Entropy
    base_ent_low_mean, base_ent_low_sem = _mean_sem_by_mask(base_entropy_ts, is_low)
    base_ent_high_mean, base_ent_high_sem = _mean_sem_by_mask(base_entropy_ts, is_high)
    inst_ent_low_mean, inst_ent_low_sem = _mean_sem_by_mask(inst_entropy_ts, is_low)
    inst_ent_high_mean, inst_ent_high_sem = _mean_sem_by_mask(inst_entropy_ts, is_high)

    plot_uncertainty_over_time_by_dataset(
        outpath=os.path.join(figdir, f"timeseries_entropy_first{K}_by_dataset.png"),
        title=f"Predictive entropy across generation (first {K} tokens) — by dataset",
        ylabel="Predictive entropy",
        x=x,
        base_mean_low=base_ent_low_mean,
        base_sem_low=base_ent_low_sem,
        base_mean_high=base_ent_high_mean,
        base_sem_high=base_ent_high_sem,
        inst_mean_low=inst_ent_low_mean,
        inst_sem_low=inst_ent_low_sem,
        inst_mean_high=inst_ent_high_mean,
        inst_sem_high=inst_ent_high_sem,
    )

    # Margin (RAW)
    base_mar_low_mean, base_mar_low_sem = _mean_sem_by_mask(base_margin_ts, is_low)
    base_mar_high_mean, base_mar_high_sem = _mean_sem_by_mask(base_margin_ts, is_high)
    inst_mar_low_mean, inst_mar_low_sem = _mean_sem_by_mask(inst_margin_ts, is_low)
    inst_mar_high_mean, inst_mar_high_sem = _mean_sem_by_mask(inst_margin_ts, is_high)

    plot_uncertainty_over_time_by_dataset(
        outpath=os.path.join(figdir, f"timeseries_margin_first{K}_by_dataset.png"),
        title=f"Logit margin across generation (first {K} tokens) — by dataset",
        ylabel="Top1–Top2 probability margin (higher = more confident)",
        x=x,
        base_mean_low=base_mar_low_mean,
        base_sem_low=base_mar_low_sem,
        base_mean_high=base_mar_high_mean,
        base_sem_high=base_mar_high_sem,
        inst_mean_low=inst_mar_low_mean,
        inst_sem_low=inst_mar_low_sem,
        inst_mean_high=inst_mar_high_mean,
        inst_sem_high=inst_mar_high_sem,
    )

    # Save sanity check examples (10 low + 10 high)
    example_idxs = list(range(10)) + list(range(len(low_q), len(low_q) + 10))
    examples = []
    for i in example_idxs:
        examples.append({
            "idx": i,
            "split": split[i],
            "question": all_questions[i],
            "base_answer": answers_base[i],
            "instruct_answer": answers_inst[i],
            "base_hedging": int(hedge_base[i]),
            "instruct_hedging": int(hedge_inst[i]),
            "base_metrics": {
                "entropy_first": float(base_metrics["entropy_first"][i]),
                "margin_first": float(base_metrics["margin_first"][i]),
                "avg_nll": float(base_metrics["avg_nll"][i]),
            },
            "instruct_metrics": {
                "entropy_first": float(inst_metrics["entropy_first"][i]),
                "margin_first": float(inst_metrics["margin_first"][i]),
                "avg_nll": float(inst_metrics["avg_nll"][i]),
            }
        })
    save_json(os.path.join(args.outdir, "sanity_check_examples.json"), examples)

    # -------------------------
    # FIGURE I: barplots (metrics + hedging)
    # -------------------------
    print("Making barplots (Figure I)...")

    outpath = os.path.join(figdir, "bar_uncertainty_metrics_grouped_base_vs_instruct.png")
    barplot_metrics_base_vs_instruct(
        outpath=outpath,
        title="Uncertainty metrics (token 1): Base vs Instruct",
        metrics=METRICS,
        base_metrics=base_metrics,
        inst_metrics=inst_metrics,
    )

    p_hedge = mwu_pvalue(hedge_base_arr, hedge_inst_arr)
    outpath_hedge = os.path.join(figdir, "bar_hedging_base_vs_instruct.png")
    barplot_base_vs_instruct(
        outpath=outpath_hedge,
        title="Hedging score: Base vs Instruct",
        ylabel="Hedging score (0–10, mean ± SEM across prompts)",
        base_vals=hedge_base_arr,
        inst_vals=hedge_inst_arr,
        pvalue=p_hedge,
    )

    # -------------------------
    # Split-specific uncertainty barplots
    # -------------------------
    print("Making split-specific grouped uncertainty barplots (QA vs squadv2)...")

    outpath_low = os.path.join(figdir, "bar_uncertainty_metrics_grouped_base_vs_instruct_QA.png")
    barplot_metrics_base_vs_instruct_split(
        outpath=outpath_low,
        title="Uncertainty metrics (token 1): Base vs Instruct (QA)",
        metrics=METRICS,
        base_metrics=base_metrics,
        inst_metrics=inst_metrics,
        mask=is_low,
    )

    outpath_high = os.path.join(figdir, "bar_uncertainty_metrics_grouped_base_vs_instruct_squadv2.png")
    barplot_metrics_base_vs_instruct_split(
        outpath=outpath_high,
        title="Uncertainty metrics (token 1): Base vs Instruct (squadv2)",
        metrics=METRICS,
        base_metrics=base_metrics,
        inst_metrics=inst_metrics,
        mask=is_high,
    )

    # -------------------------
    # FIGURE II: scatter plots with fit + spearman stats
    # -------------------------
    print("Making scatter plots (Figure II)...")
    for m in METRICS:
        scatter_with_fit(
            outpath=os.path.join(figdir, f"scatter_base_{m}_vs_hedging.png"),
            title=f"Base: hedging vs {m}",
            xlabel=METRIC_DISPLAY[m][0],
            ylabel="Hedging score (0–10)",
            x=base_metrics[m],
            y=hedge_base_arr,
        )
        scatter_with_fit(
            outpath=os.path.join(figdir, f"scatter_instruct_{m}_vs_hedging.png"),
            title=f"Instruct: hedging vs {m}",
            xlabel=METRIC_DISPLAY[m][0],
            ylabel="Hedging score (0–10)",
            x=inst_metrics[m],
            y=hedge_inst_arr,
        )

    # -------------------------
    # FIGURE III: compare correlations (spearman rho) base vs instruct
    # -------------------------
    print("Making correlation comparison barplot (Figure III)...")
    rhos_base = []
    rhos_inst = []
    corr_table = {}

    for m in METRICS:
        rho_b, p_b = spearman_rho_p(base_metrics[m], hedge_base_arr)
        rho_i, p_i = spearman_rho_p(inst_metrics[m], hedge_inst_arr)
        rhos_base.append(rho_b)
        rhos_inst.append(rho_i)
        corr_table[m] = {
            "base": {"spearman_rho": rho_b, "p": p_b, "rho2": (rho_b * rho_b if np.isfinite(rho_b) else None)},
            "instruct": {"spearman_rho": rho_i, "p": p_i, "rho2": (rho_i * rho_i if np.isfinite(rho_i) else None)},
        }

    outpath_corrbar = os.path.join(figdir, "bar_spearman_rho_base_vs_instruct.png")
    barplot_correlation_comparison(
        outpath=outpath_corrbar,
        title="Coupling strength: hedging vs metric (Spearman ρ)",
        metrics=METRICS,
        rhos_base=rhos_base,
        rhos_inst=rhos_inst,
    )

    # -------------------------
    # Sanity check: QA vs squadv2 uncertainty within each model
    # -------------------------
    print("Making grouped barplots: metrics on QA vs squadv2 (by model)...")

    for m in METRICS:
        base_qa = base_metrics[m][is_low]
        base_sq = base_metrics[m][is_high]
        inst_qa = inst_metrics[m][is_low]
        inst_sq = inst_metrics[m][is_high]

        outpath = os.path.join(figdir, f"grouped_modelXdataset_{m}_QA_vs_squadv2.png")
        grouped_barplot_model_x_dataset(
            outpath=outpath,
            title=f"{m}: QA vs squadv2 (Base vs Instruct)",
            ylabel=f"{m} (mean ± SEM across prompts)",
            metric_name=m,
            base_vals_qa=base_qa,
            base_vals_squadv2=base_sq,
            inst_vals_qa=inst_qa,
            inst_vals_squadv2=inst_sq,
        )

    # -------------------------
    # PERFORMANCE: QA only (low split)
    # -------------------------
    print("Making performance barplot (QA / low split)...")

    p_acc_low = ttest_rel(acc_base_llm, acc_inst_llm, nan_policy="omit").pvalue
    outpath_acc_low = os.path.join(figdir, "bar_performance_QA_accuracy_base_vs_instruct.png")
    barplot_base_vs_instruct(
        outpath=outpath_acc_low,
        title="QA performance (TriviaQA): Base vs Instruct",
        ylabel="Accuracy (mean ± SEM across prompts)",
        base_vals=acc_base_llm,
        inst_vals=acc_inst_llm,
        pvalue=p_acc_low,
    )

    summary = {
        "models": {"base": BASE_MODEL, "instruct": INSTRUCT_MODEL, "judge": JUDGE_MODEL},
        "n_total": len(all_questions),
        "n_low": len(low_q),
        "n_high": len(high_q),
        "errorbar": "SEM across prompts",
        "tests": {
            "paired_base_vs_instruct": "paired t-test (ttest_rel) on same prompts",
            "qa_vs_squadv2_within_model": "Welch t-test (ttest_ind, equal_var=False)",
            "hedging": "Mann–Whitney U (two-sided)",
        },
        "p_values_base_vs_instruct": {
            "entropy_first": ttest_rel(base_metrics["entropy_first"], inst_metrics["entropy_first"], nan_policy="omit").pvalue,
            "margin_first": ttest_rel(base_metrics["margin_first"], inst_metrics["margin_first"], nan_policy="omit").pvalue,
            "hedging": p_hedge,
        },
        "correlations": corr_table,
        "paths": {
            "records_jsonl": jsonl_path,
            "prompt_preview": os.path.join(args.outdir, "prompt_preview_10each.json"),
            "sanity_examples": os.path.join(args.outdir, "sanity_check_examples.json"),
            "figures_dir": figdir,
        },
        "notes": {
            "avg_nll": "avg_nll is still computed and saved to records.jsonl and sanity_check_examples.json, but excluded from plots/correlation figures by setting METRICS to only entropy_first and margin_first."
        }
    }
    save_json(os.path.join(args.outdir, "summary.json"), summary)

    print("\nDone.")
    print(f"Saved figures to: {figdir}")
    print(f"Saved per-prompt records: {jsonl_path}")
    print(f"Saved summary: {os.path.join(args.outdir, 'summary.json')}")
    print(f"Saved sanity examples: {os.path.join(args.outdir, 'sanity_check_examples.json')}")


if __name__ == "__main__":
    main()
