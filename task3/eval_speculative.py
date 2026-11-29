"""task3/eval_speculative.py — End-to-end speculative decoding benchmarking & cost model analysis.

Benchmarks 120 held-out prompts across gamma in {2, 4} (and ablation gamma in {1..6}),
measures 4-part latency decomposition, analytical cost model (c, v_gamma, S_hat),
paired 95% bootstrap confidence intervals, and unmerged wrapper overhead.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

from task3.config import (
    ABLATION_GAMMA_VALUES,
    BENCHMARK_REPETITIONS,
    BOOTSTRAP_RESAMPLES,
    SPEED_TEST_NEW_TOKEN_CAP,
    TEST_GAMMA_VALUES,
    Task3Paths,
)
from task3.sampler import run_speculative_generation


def load_held_out_test_prompts(paths: Task3Paths) -> List[Dict[str, Any]]:
    """Load the 120 held-out evaluation prompts: 60 GSM8K + 30 familiar short + 30 shifted short."""
    prompts = []

    # 1. 60 GSM8K test questions
    gsm_file = paths.gsm8k_test_path
    opener = gzip.open if str(gsm_file).endswith(".gz") else open
    with opener(gsm_file, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                order = item.get("order", len(prompts))
                prompts.append({
                    "id": f"GSM8K-{order:04d}",
                    "prompt": item["example"]["question"],
                    "domain": "math",
                    "split": "math",
                    "gold_answer": item["example"].get("answer", ""),
                })

    # 2. 60 Short-form test questions (30 familiar, 30 shifted)
    short_file = paths.short_test_path
    opener = gzip.open if str(short_file).endswith(".gz") else open
    with opener(short_file, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                prompts.append({
                    "id": item["id"],
                    "prompt": item["input"],
                    "domain": "short",
                    "split": item.get("split", "familiar"),
                    "gold_answer": item.get("answer", ""),
                })

    return prompts


def benchmark_target_only(
    target_model: Any,
    tokenizer: Any,
    prompts: List[Dict[str, Any]],
    device: str = "cuda",
    max_new_tokens: int = SPEED_TEST_NEW_TOKEN_CAP,
    temperature: float = 1.0,
    top_p: float = 1.0,
    ignore_eos: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """Benchmark target-only standard autoregressive generation on test prompts."""
    target_model.eval()
    results = []

    eval_prompts = prompts[:2] if smoke_test else prompts

    for idx, p_info in enumerate(eval_prompts):
        input_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": p_info["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(device)

        gen = torch.Generator(device=device).manual_seed(6304 + idx)

        # Warmup
        if idx == 0 and device == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.inference_mode():
            # HF generate() has no `generator` kwarg: draw a fresh per-call seed from `gen` (deterministic) and seed the global RNG.
            rollout_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=gen, device=gen.device).item())
            torch.manual_seed(rollout_seed)
            out_ids = target_model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                top_k=0,  # override Qwen generation_config (top_k=20, top_p=0.8, rep. penalty 1.1)
                repetition_penalty=1.0,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tokenizer.eos_token_id,
                # Fixed-length throughput diagnostic: EOS is suppressed so every prompt emits
                # exactly max_new_tokens, matching the speculative path's ignore_eos behaviour.
                min_new_tokens=max_new_tokens if ignore_eos else None,
            )[0]
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        new_tokens = out_ids.shape[0] - input_ids.shape[1]
        tps = new_tokens / elapsed if elapsed > 0 else 0.0

        results.append({
            "id": p_info["id"],
            "domain": p_info["domain"],
            "split": p_info["split"],
            "new_tokens": new_tokens,
            "elapsed_sec": elapsed,
            "tokens_per_sec": tps,
        })

    mean_tps = float(np.mean([r["tokens_per_sec"] for r in results]))
    mean_lat = float(np.mean([r["elapsed_sec"] for r in results]))

    return {
        "mean_tokens_per_sec": mean_tps,
        "mean_latency_sec": mean_lat,
        "per_prompt": results,
    }


def compute_paired_bootstrap_ci(
    diffs: List[float],
    num_resamples: int = BOOTSTRAP_RESAMPLES,
    ci: float = 0.95,
    seed: int = 6304,
) -> Tuple[float, float, float]:
    """Compute paired bootstrap confidence interval for mean differences."""
    arr = np.array(diffs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0

    mean_val = float(np.mean(arr))
    rng = np.random.default_rng(seed)

    boot_means = np.empty(num_resamples, dtype=np.float64)
    for i in range(num_resamples):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means[i] = np.mean(sample)

    alpha_half = (1.0 - ci) / 2.0
    ci_low = float(np.percentile(boot_means, alpha_half * 100))
    ci_high = float(np.percentile(boot_means, (1.0 - alpha_half) * 100))
    return mean_val, ci_low, ci_high


def run_speculative_suite(
    target_model: Any,
    draft_models_dict: Dict[str, Any],
    tokenizer: Any,
    prompts: List[Dict[str, Any]],
    gamma_values: List[int] = TEST_GAMMA_VALUES,
    device: str = "cuda",
    smoke_test: bool = False,
    ignore_eos: bool = False,
) -> Dict[str, Any]:
    """Run full speculative benchmark across gamma values, drafts, and test prompts."""
    eval_prompts = prompts[:2] if smoke_test else prompts
    suite_results: Dict[str, Any] = {}

    target_model.eval()

    # Benchmark target-only reference
    print("  [Speculative Suite] Benchmarking Target-Only Reference...")
    target_ref = benchmark_target_only(
        target_model, tokenizer, eval_prompts, device=device, smoke_test=smoke_test, ignore_eos=ignore_eos
    )
    suite_results["target_only"] = target_ref

    target_tps_by_id = {r["id"]: r["tokens_per_sec"] for r in target_ref["per_prompt"]}

    for model_name, draft_m in draft_models_dict.items():
        draft_m.eval()
        suite_results[model_name] = {}

        for gamma in gamma_values:
            print(f"  [Speculative Suite] Running {model_name} at gamma={gamma}...")
            gamma_records = []

            for idx, p_info in enumerate(eval_prompts):
                input_ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": p_info["prompt"]}],
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                ).to(device)

                gen = torch.Generator(device=device).manual_seed(6304 + idx * 7)

                spec_res = run_speculative_generation(
                    target_model=target_model,
                    draft_model=draft_m,
                    input_ids=input_ids,
                    max_new_tokens=SPEED_TEST_NEW_TOKEN_CAP,
                    gamma=gamma,
                    temperature=1.0,
                    top_p=1.0,
                    eos_token_id=tokenizer.eos_token_id,
                    generator=gen,
                    profile_latency=True,
                    ignore_eos=ignore_eos,
                )

                t_tps = target_tps_by_id.get(p_info["id"], 1.0)
                speedup = spec_res["tokens_per_sec"] / t_tps if t_tps > 0 else 1.0

                record = {
                    "id": p_info["id"],
                    "domain": p_info["domain"],
                    "split": p_info["split"],
                    "output_tokens": spec_res["output_tokens"],
                    "tokens_per_sec": spec_res["tokens_per_sec"],
                    "speedup": speedup,
                    "acceptance_rate": spec_res["acceptance_rate"],
                    "mean_accepted_prefix": spec_res["mean_accepted_prefix"],
                    "target_passes_per_token": spec_res["target_passes_per_token"],
                    "latency_decomposition": spec_res["latency_decomposition"],
                    "positional_stats": spec_res["positional_stats"],
                }
                gamma_records.append(record)

            # Summaries
            mean_speedup = float(np.mean([r["speedup"] for r in gamma_records]))
            mean_acc = float(np.mean([r["acceptance_rate"] for r in gamma_records]))
            mean_tps = float(np.mean([r["tokens_per_sec"] for r in gamma_records]))
            mean_accepted_len = float(np.mean([r["mean_accepted_prefix"] for r in gamma_records]))
            mean_target_passes = float(np.mean([r["target_passes_per_token"] for r in gamma_records]))

            # Average latency breakdown
            mean_tau_draft = float(np.mean([r["latency_decomposition"]["tau_draft_ms"] for r in gamma_records]))
            mean_tau_verify = float(np.mean([r["latency_decomposition"]["tau_verify_ms"] for r in gamma_records]))
            mean_tau_sample = float(np.mean([r["latency_decomposition"]["tau_sample_ms"] for r in gamma_records]))
            mean_tau_rollback = float(np.mean([r["latency_decomposition"]["tau_rollback_ms"] for r in gamma_records]))

            # Paired bootstrap CI on speedup vs target (speedup - 1.0)
            diffs = [r["speedup"] - 1.0 for r in gamma_records]
            mean_diff, ci_low, ci_high = compute_paired_bootstrap_ci(diffs)

            suite_results[model_name][f"gamma_{gamma}"] = {
                "mean_speedup": mean_speedup,
                "mean_acceptance_rate": mean_acc,
                "mean_tokens_per_sec": mean_tps,
                "mean_accepted_prefix": mean_accepted_len,
                "target_passes_per_token": mean_target_passes,
                "paired_speedup_diff_ci": {
                    "mean": mean_diff,
                    "ci_95_low": ci_low,
                    "ci_95_high": ci_high,
                },
                "latency_breakdown_ms": {
                    "draft": mean_tau_draft,
                    "verify": mean_tau_verify,
                    "sample": mean_tau_sample,
                    "rollback": mean_tau_rollback,
                },
                "per_prompt": gamma_records,
            }

            print(
                f"    [Speculative Suite] gamma={gamma} Finished: "
                f"Speedup = {mean_speedup:.2f}x | Acc = {mean_acc*100:.1f}% | TPS = {mean_tps:.1f}",
                flush=True,
            )

    return suite_results


def run_analytical_cost_model(
    target_model: Any,
    draft_model: Any,
    tokenizer: Any,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Measure single-token draft and target forward costs to calibrate analytical cost model."""
    target_model.eval()
    draft_model.eval()

    dummy_input = torch.tensor([[100, 200, 300]], device=device)
    dummy_tok = torch.tensor([[400]], device=device)

    # Warmup
    for _ in range(5):
        with torch.no_grad():
            target_model(dummy_tok)
            draft_model(dummy_tok)
    if device == "cuda":
        torch.cuda.synchronize()

    # Time single draft decode step (tau_d)
    reps = 30
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(reps):
            draft_model(dummy_tok)
    if device == "cuda":
        torch.cuda.synchronize()
    tau_d = (time.perf_counter() - t0) / reps

    # Time single target decode step (tau_t)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(reps):
            target_model(dummy_tok)
    if device == "cuda":
        torch.cuda.synchronize()
    tau_t = (time.perf_counter() - t0) / reps

    c = tau_d / tau_t if tau_t > 0 else 0.33

    # Verification costs for gamma in [2, 4]
    v_costs = {}
    for g in [2, 4, 6]:
        g_tensor = torch.tensor([[400] * g], device=device)
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(reps):
                target_model(g_tensor)
        if device == "cuda":
            torch.cuda.synchronize()
        tau_vg = (time.perf_counter() - t0) / reps
        v_costs[g] = tau_vg / tau_t if tau_t > 0 else 1.0

    # Compute predicted speedup S_hat and break-even alpha
    # S_hat = (1 + sum_{j=1}^gamma alpha^j) / (gamma * c + v_gamma)
    cost_model_predictions = {}
    for g in [2, 4]:
        vg = v_costs[g]
        denom = g * c + vg
        # Break-even alpha: 1 + sum_{j=1}^g alpha^j > denom
        # Find alpha in [0, 1] by bisection
        alphas = np.linspace(0.0, 1.0, 1001)
        numerators = np.array([1.0 + sum(a**j for j in range(1, g + 1)) for a in alphas])
        valid = alphas[numerators > denom]
        break_even_alpha = float(valid[0]) if len(valid) > 0 else None

        cost_model_predictions[f"gamma_{g}"] = {
            "c": float(c),
            "v_gamma": float(vg),
            "denominator": float(denom),
            "break_even_alpha": break_even_alpha,
        }

    return {
        "tau_d_ms": float(tau_d * 1000.0),
        "tau_t_ms": float(tau_t * 1000.0),
        "c_ratio": float(c),
        "v_costs": {f"gamma_{k}": float(v) for k, v in v_costs.items()},
        "predictions": cost_model_predictions,
    }
