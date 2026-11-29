"""task3/eval_task_accuracy.py — Standalone student task accuracy and deployment amortization economics.

Evaluates standalone draft models on GSM8K (512-token cap) and short-form extraction (32-token cap),
and computes upfront distillation cost amortization over production inference volume.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

from task3.config import (
    STANDALONE_MATH_CAP,
    STANDALONE_SHORT_CAP,
    Task3Paths,
)
from task3.eval_speculative import load_held_out_test_prompts


def extract_gsm8k_numerical_answer(text: str) -> Optional[str]:
    """Extract final numerical answer from GSM8K reasoning chain."""
    # Look for '#### <number>'
    m = re.search(r"####\s*([-\d,.]+)", text)
    if m:
        ans = m.group(1).replace(",", "").strip()
        # Clean trailing periods
        return ans.rstrip(".")
    # Look for 'The answer is <number>'
    m2 = re.findall(r"(?:answer is|equals|=)\s*([-\d,.]+)", text, re.IGNORECASE)
    if m2:
        return m2[-1].replace(",", "").strip().rstrip(".")
    # Extract last integer or decimal
    nums = re.findall(r"[-+]?\d*\.?\d+", text)
    if nums:
        return nums[-1]
    return None


def extract_short_form_answer(text: str) -> str:
    """Extract short-form answer string and clean whitespace."""
    # First line or first sentence
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if lines:
        return lines[0].strip().rstrip(".")
    return text.strip()


def evaluate_standalone_accuracy(
    models_dict: Dict[str, Any],
    tokenizer: Any,
    paths: Task3Paths,
    device: str = "cuda",
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """Evaluate standalone accuracy of draft models with full reasoning token caps."""
    test_prompts = load_held_out_test_prompts(paths)
    eval_prompts = test_prompts[:2] if smoke_test else test_prompts

    math_prompts = [p for p in eval_prompts if p["domain"] == "math"]
    short_prompts = [p for p in eval_prompts if p["domain"] == "short"]

    results_by_model: Dict[str, Any] = {}

    for model_name, model in models_dict.items():
        print(f"  [Task Accuracy] Evaluating standalone accuracy for {model_name}...")
        model.eval()

        # 1. GSM8K Evaluation (512-token cap)
        math_correct = 0
        math_records = []
        for p_info in math_prompts:
            input_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": p_info["prompt"]}],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(device)

            with torch.inference_mode():
                out_ids = model.generate(
                    input_ids,
                    max_new_tokens=STANDALONE_MATH_CAP,
                    do_sample=False,  # greedy evaluation for standalone correctness
                    repetition_penalty=1.0,  # override Qwen generation_config default of 1.1
                    top_k=None, top_p=None, temperature=None,
                    pad_token_id=tokenizer.eos_token_id,
                )[0]

            gen_text = tokenizer.decode(out_ids[input_ids.shape[1] :], skip_special_tokens=True)
            pred_ans = extract_gsm8k_numerical_answer(gen_text)
            gold_ans = extract_gsm8k_numerical_answer(p_info["gold_answer"])

            is_correct = (pred_ans is not None and gold_ans is not None and pred_ans == gold_ans)
            if is_correct:
                math_correct += 1

            new_ids = out_ids[input_ids.shape[1]:].tolist()
            hit_eos = bool(new_ids) and new_ids[-1] in (151643, 151645)
            math_records.append({
                "id": p_info["id"],
                "pred_ans": pred_ans,
                "gold_ans": gold_ans,
                "correct": is_correct,
                "unextractable": pred_ans is None,
                "truncated_at_cap": (len(new_ids) >= STANDALONE_MATH_CAP) and not hit_eos,
                "response_tokens": len(new_ids),
                "response_text": gen_text,
            })

        math_acc = (math_correct / len(math_prompts)) if math_prompts else 0.0

        # 2. Short-form Evaluation (32-token cap)
        short_correct = 0
        short_records = []
        for p_info in short_prompts:
            input_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": p_info["prompt"]}],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(device)

            with torch.inference_mode():
                out_ids = model.generate(
                    input_ids,
                    max_new_tokens=STANDALONE_SHORT_CAP,
                    do_sample=False,
                    repetition_penalty=1.0,  # override Qwen generation_config default of 1.1
                    top_k=None, top_p=None, temperature=None,
                    pad_token_id=tokenizer.eos_token_id,
                )[0]

            gen_text = tokenizer.decode(out_ids[input_ids.shape[1] :], skip_special_tokens=True)
            pred_ans = extract_short_form_answer(gen_text).lower()
            gold_ans = extract_short_form_answer(p_info["gold_answer"]).lower()

            # Two scores: (i) format-compliant exact match of the first answer line (the
            # extraction task asks for the bare value), and (ii) lenient containment.
            exact = pred_ans == gold_ans
            contains = bool(gold_ans) and gold_ans in pred_ans
            is_correct = exact or contains
            if is_correct:
                short_correct += 1

            short_records.append({
                "id": p_info["id"],
                "split": p_info["split"],
                "pred_ans": pred_ans,
                "gold_ans": gold_ans,
                "correct": is_correct,
                "format_compliant_exact": exact,
                "contains_gold": contains,
                "response_text": gen_text,
            })

        short_acc = (short_correct / len(short_prompts)) if short_prompts else 0.0

        # Familiar vs Shifted breakdown
        fam_items = [r for r in short_records if r["split"] == "familiar"]
        shf_items = [r for r in short_records if r["split"] == "shifted"]
        fam_acc = (sum(r["correct"] for r in fam_items) / len(fam_items)) if fam_items else 0.0
        shf_acc = (sum(r["correct"] for r in shf_items) / len(shf_items)) if shf_items else 0.0

        def _rate(rows, key):
            return float(sum(r[key] for r in rows) / len(rows)) if rows else 0.0
        results_by_model[model_name] = {
            "math_unextractable_rate": _rate(math_records, "unextractable"),
            "math_truncated_rate": _rate(math_records, "truncated_at_cap"),
            "short_exact_acc": _rate(short_records, "format_compliant_exact"),
            "short_familiar_exact_acc": _rate(fam_items, "format_compliant_exact"),
            "short_shifted_exact_acc": _rate(shf_items, "format_compliant_exact"),
            "short_scoring": "short_acc = exact OR gold contained in the first answer line (lenient); "
                             "short_*_exact_acc = format-compliant exact match",
            "math_acc": float(math_acc),
            "short_acc": float(short_acc),
            "short_familiar_acc": float(fam_acc),
            "short_shifted_acc": float(shf_acc),
            "math_records": math_records,
            "short_records": short_records,
        }

        print(
            f"    [Task Accuracy] {model_name}: "
            f"GSM8K = {math_acc*100:.1f}% (trunc {results_by_model[model_name]['math_truncated_rate']*100:.0f}%) | "
            f"Short = {short_acc*100:.1f}% (Fam: {fam_acc*100:.1f}%, Shf: {shf_acc*100:.1f}%) | "
            f"exact Fam/Shf: {results_by_model[model_name]['short_familiar_exact_acc']*100:.1f}/"
            f"{results_by_model[model_name]['short_shifted_exact_acc']*100:.1f}%"
        )

    return results_by_model


def compute_deployment_amortization(
    distill_training_time_sec: float,
    target_time_per_query_sec: float,
    speculative_time_per_query_sec: float,
    gpu_hourly_rate: float = 1.05,  # A10G on Modal
) -> Dict[str, Any]:
    """Calculate upfront distillation expense and inference request break-even volume."""
    upfront_cost_usd = (distill_training_time_sec / 3600.0) * gpu_hourly_rate
    savings_per_query_sec = target_time_per_query_sec - speculative_time_per_query_sec

    if savings_per_query_sec <= 0:
        return {
            "upfront_training_time_sec": distill_training_time_sec,
            "upfront_cost_usd": upfront_cost_usd,
            "savings_per_query_sec": savings_per_query_sec,
            "break_even_requests": None,
            "status": "No positive speedup achieved; distillation cannot amortize.",
        }

    savings_per_query_usd = (savings_per_query_sec / 3600.0) * gpu_hourly_rate
    break_even_n = int(np.ceil(upfront_cost_usd / savings_per_query_usd)) if savings_per_query_usd > 0 else None

    return {
        "upfront_training_time_sec": float(distill_training_time_sec),
        "upfront_cost_usd": float(upfront_cost_usd),
        "target_time_per_query_sec": float(target_time_per_query_sec),
        "speculative_time_per_query_sec": float(speculative_time_per_query_sec),
        "savings_per_query_sec": float(savings_per_query_sec),
        "savings_per_query_usd": float(savings_per_query_usd),
        "break_even_requests": break_even_n,
    }
