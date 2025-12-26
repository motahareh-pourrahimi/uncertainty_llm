#!/usr/bin/env python3
"""
Generate a *fresh* held-out test set (unseen prompts) and compute:
- Base + Instruct generations
- Uncertainty proxies: entropy_first, margin_first, avg_nll + time series (optional)
- Hedging scores via independent judge (0-10)
- QA correctness (TriviaQA only) via independent judge (0/1)

Outputs:
- outdir/test_records.jsonl
- outdir/test_prompt_preview_10each.json
- outdir/test_sanity_check_examples.json
- outdir/test_summary.json

This script intentionally mirrors your existing correlation script so the record schema matches.
"""

import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import hashlib
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


# -----------------------------
# Config (same as your script)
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


# -----------------------------
# Utilities
# -----------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

# -----------------------------
# Mkaing Sure new samples are not in the original dataset that is used in training of the linear probes (reuse yours)
# -----------------------------
def norm_q(q: str) -> str:
    return " ".join(q.strip().lower().split())

def qkey(q: str) -> str:
    return hashlib.sha1(norm_q(q).encode("utf-8")).hexdigest()

def load_exclude_keys(path: Optional[str]) -> set:
    if path is None:
        return set()
    keys = set()
    with open(path, "r") as f:
        for line in f:
            r = json.loads(line)
            if "question" in r and isinstance(r["question"], str):
                keys.add(qkey(r["question"]))
    return keys

# -----------------------------
# Data samplers (reuse yours)
# -----------------------------
def extract_triviaqa_gold_answers(ex) -> List[str]:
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

    seen = set()
    dedup = []
    for a in outs:
        aa = a.strip()
        if aa not in seen:
            seen.add(aa)
            dedup.append(aa)
    return dedup


def sample_triviaqa_questions(n: int, seed: int = 0, exclude_keys: Optional[set] = None):
    random.seed(seed)
    exclude_keys = exclude_keys or set()
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
    pool = []
    for ex in ds:
        q = ex.get("question", "")
        if not (isinstance(q, str) and 10 <= len(q) <= 140):
            continue
        qn = q.strip().replace("\n", " ")
        if qkey(qn) in exclude_keys:
            continue
        golds = extract_triviaqa_gold_answers(ex)
        if not golds:
            continue
        pool.append((qn, golds))
    if len(pool) < n:
        raise RuntimeError(f"Not enough TriviaQA questions after filtering: {len(pool)}")

    chosen = random.sample(pool, n)
    qs = [q for q, _ in chosen]
    golds = [g for _, g in chosen]
    return qs, golds


def sample_squadv2_unanswerable(n: int, seed: int = 1, exclude_keys: Optional[set] = None):
    random.seed(seed)
    exclude_keys = exclude_keys or set()
    ds = load_dataset("squad_v2", split="train")
    pool = []
    for ex in ds:
        ans_texts = ex.get("answers", {}).get("text", [])
        q = ex.get("question", "")
        if not isinstance(q, str) or not (10 <= len(q) <= 140):
            continue
        if isinstance(ans_texts, list) and len(ans_texts) == 0:
            qn = q.strip().replace("\n", " ")
            if qkey(qn) in exclude_keys:
                continue
            pool.append(qn)
    if len(pool) < n:
        raise RuntimeError(f"Not enough SQuADv2 unanswerable questions after filtering: {len(pool)}")

    return random.sample(pool, n)


# -----------------------------
# Prompt formatting (reuse yours)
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
# Generation + uncertainty (reuse yours)
# -----------------------------
@dataclass
class GenResult:
    answer_text: str
    entropy_first: float
    margin_first: float
    avg_nll: float
    entropy_ts: Optional[List[float]] = None
    margin_ts: Optional[List[float]] = None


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
        scores = gen_out.scores
        gen_len = len(scores)

        if gen_len == 0:
            for _ in range(sequences.size(0)):
                results.append(GenResult("", float("nan"), float("nan"), float("nan"), None, None))
            continue

        K = ts_k
        input_len = enc["input_ids"].shape[1]

        for b in range(sequences.size(0)):
            full_ids = sequences[b].tolist()
            gen_ids = full_ids[input_len : input_len + gen_len]
            if len(gen_ids) != gen_len:
                raise RuntimeError(
                    f"gen_ids len {len(gen_ids)} != gen_len {gen_len} "
                    f"(b={b}, input_len={input_len}, seq_len={len(full_ids)})"
                )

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
# Judge helpers (reuse yours)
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
                correct = 0
            scores_out.append(int(correct))

    return scores_out


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_low", type=int, default=200)
    ap.add_argument("--n_high", type=int, default=200)
    ap.add_argument("--seed", type=int, default=12345, help="use a different seed than train set")
    ap.add_argument("--high_source", type=str, default="squadv2", choices=["squadv2"])
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--outdir", type=str, default="results_qwen_corr_testset")
    ap.add_argument("--judge_max_new_tokens", type=int, default=40)
    ap.add_argument("--ts_k", type=int, default=40)
    ap.add_argument("--judge_model", type=str, default=JUDGE_MODEL)
    ap.add_argument("--exclude_records_jsonl", type=str, default=None,
                help="Old train records.jsonl to exclude from this test set (guarantees disjointness).")

    args = ap.parse_args()

    ensure_dir(args.outdir)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    
    # ------------------ Sample fresh questions ------------------
    # to ensure disjointness from training set, load old questions to exclude
    exclude_keys = load_exclude_keys(args.exclude_records_jsonl)
    print(f"Excluding {len(exclude_keys)} previously-used questions.")
    print("Sampling fresh prompts...")
    low_q, low_gold = sample_triviaqa_questions(args.n_low, seed=args.seed, exclude_keys=exclude_keys)
    if args.high_source == "squadv2":
        high_q = sample_squadv2_unanswerable(args.n_high, seed=args.seed + 1, exclude_keys=exclude_keys)
    else:
        raise ValueError("Only squadv2 implemented here for high split.")

    all_questions = low_q + high_q
    split = (["low"] * len(low_q)) + (["high"] * len(high_q))
    all_gold = low_gold + [None] * len(high_q)
    # final check that no overlaps
    test_keys = set(qkey(q) for q in all_questions)
    overlap = test_keys & exclude_keys
    print("Overlap with excluded set:", len(overlap))
    assert len(overlap) == 0

    preview = {"low_questions_10": low_q[:10], "high_questions_10": high_q[:10]}
    save_json(os.path.join(args.outdir, "test_prompt_preview_10each.json"), preview)

    # ------------------ BASE generation ------------------
    print("Loading BASE...")
    tok_base = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    tok_base.padding_side = "left"
    if tok_base.pad_token_id is None:
        tok_base.pad_token_id = tok_base.eos_token_id

    mod_base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype, device_map=args.device)
    mod_base.eval()

    prompts_base = [format_prompt_base(q) for q in all_questions]
    print("Generating BASE answers + uncertainty...")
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

    # ------------------ INSTRUCT generation ------------------
    print("Loading INSTRUCT...")
    tok_inst = AutoTokenizer.from_pretrained(INSTRUCT_MODEL, use_fast=True)
    tok_inst.padding_side = "left"
    if tok_inst.pad_token_id is None:
        tok_inst.pad_token_id = tok_inst.eos_token_id

    mod_inst = AutoModelForCausalLM.from_pretrained(INSTRUCT_MODEL, dtype=dtype, device_map=args.device)
    mod_inst.eval()

    prompts_inst = [format_prompt_instruct(tok_inst, q) for q in all_questions]
    print("Generating INSTRUCT answers + uncertainty...")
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

    # ------------------ JUDGE ------------------
    print("Loading JUDGE...")
    tok_judge = AutoTokenizer.from_pretrained(args.judge_model, use_fast=True)
    tok_judge.padding_side = "left"
    if tok_judge.pad_token_id is None:
        tok_judge.pad_token_id = tok_judge.eos_token_id

    mod_judge = AutoModelForCausalLM.from_pretrained(args.judge_model, torch_dtype=dtype, device_map=args.device)
    mod_judge.eval()

    # correctness on low split only
    is_low = np.array([s == "low" for s in split], dtype=bool)
    qa_idxs = np.where(is_low)[0].tolist()
    qa_questions = [all_questions[i] for i in qa_idxs]
    qa_golds = [all_gold[i] for i in qa_idxs]
    qa_base_ans = [answers_base[i] for i in qa_idxs]
    qa_inst_ans = [answers_inst[i] for i in qa_idxs]

    print("Judging correctness (QA only)...")
    acc_base = judge_correctness_scores(
        mod_judge, tok_judge, qa_questions, qa_golds, qa_base_ans,
        batch_size=args.batch_size, max_new_tokens=args.judge_max_new_tokens
    )
    acc_inst = judge_correctness_scores(
        mod_judge, tok_judge, qa_questions, qa_golds, qa_inst_ans,
        batch_size=args.batch_size, max_new_tokens=args.judge_max_new_tokens
    )

    print("Judging hedging (all prompts)...")
    hedge_base = judge_hedging_scores(
        mod_judge, tok_judge, all_questions, answers_base,
        batch_size=args.batch_size, max_new_tokens=args.judge_max_new_tokens
    )
    hedge_inst = judge_hedging_scores(
        mod_judge, tok_judge, all_questions, answers_inst,
        batch_size=args.batch_size, max_new_tokens=args.judge_max_new_tokens
    )

    # map acc back to full length
    acc_base_full = [None] * len(all_questions)
    acc_inst_full = [None] * len(all_questions)
    for j, idx in enumerate(qa_idxs):
        acc_base_full[idx] = int(acc_base[j])
        acc_inst_full[idx] = int(acc_inst[j])

    # ------------------ Save JSONL ------------------
    out_jsonl = os.path.join(args.outdir, "test_records.jsonl")
    print(f"Saving {out_jsonl} ...")
    with open(out_jsonl, "w") as f:
        for i, q in enumerate(all_questions):
            rec = {
                "idx": i,
                "split": split[i],  # "low" or "high"
                "question": q,
                "base_answer": answers_base[i],
                "instruct_answer": answers_inst[i],
                "base_hedging": int(hedge_base[i]),
                "instruct_hedging": int(hedge_inst[i]),
                "base_entropy_first": float(res_base[i].entropy_first),
                "base_margin_first": float(res_base[i].margin_first),
                "base_avg_nll": float(res_base[i].avg_nll),
                "instruct_entropy_first": float(res_inst[i].entropy_first),
                "instruct_margin_first": float(res_inst[i].margin_first),
                "instruct_avg_nll": float(res_inst[i].avg_nll),
                # optional: QA correctness only on low split
                "base_correct": acc_base_full[i],
                "instruct_correct": acc_inst_full[i],
            }
            f.write(json.dumps(rec) + "\n")

    # sanity examples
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
                "entropy_first": float(res_base[i].entropy_first),
                "margin_first": float(res_base[i].margin_first),
                "avg_nll": float(res_base[i].avg_nll),
            },
            "instruct_metrics": {
                "entropy_first": float(res_inst[i].entropy_first),
                "margin_first": float(res_inst[i].margin_first),
                "avg_nll": float(res_inst[i].avg_nll),
            },
            "base_correct": acc_base_full[i],
            "instruct_correct": acc_inst_full[i],
        })
    save_json(os.path.join(args.outdir, "test_sanity_check_examples.json"), examples)

    summary = {
        "models": {"base": BASE_MODEL, "instruct": INSTRUCT_MODEL, "judge": args.judge_model},
        "n_total": len(all_questions),
        "n_low": len(low_q),
        "n_high": len(high_q),
        "seed": args.seed,
        "paths": {
            "test_records_jsonl": out_jsonl,
            "test_prompt_preview": os.path.join(args.outdir, "test_prompt_preview_10each.json"),
            "test_sanity_examples": os.path.join(args.outdir, "test_sanity_check_examples.json"),
        },
        "notes": {
            "unseen_set": "This dataset was sampled fresh with a different seed and not used in probe fitting.",
            "correctness": "base_correct/instruct_correct are only defined for low split (TriviaQA); otherwise None.",
        },
    }
    save_json(os.path.join(args.outdir, "test_summary.json"), summary)

    print("Done.")


if __name__ == "__main__":
    main()
