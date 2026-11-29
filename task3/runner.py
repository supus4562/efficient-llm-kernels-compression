"""task3/runner.py — Master orchestrator for Task 3 (Policy Distillation & Speculative Decoding).
"""

from __future__ import annotations

import json

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from task3.adapter_utils import (
    apply_lora_to_model,
    load_lora_state_dict,
    merge_lora_into_model,
    verify_logit_discrepancy,
)
from task3.checkpoint import Task3StateManager
from task3.config import (
    LOCAL_RESULTS_DIR,
    MASTER_SEED,
    STUDENT_MODEL_NAME,
    TEACHER_MODEL_NAME,
    TRAIN_SEEDS,
    Task3Paths,
)
from task3.distillation import (
    run_off_policy_distillation,
    run_on_policy_distillation,
)
from task3.eval_prefixes import (
    evaluate_prefix_bank_distribution,
    generate_policy_bank,
    generate_speculative_bank,
    load_or_materialize_prefix_banks,
)
from task3.eval_speculative import (
    load_held_out_test_prompts,
    run_analytical_cost_model,
    run_speculative_suite,
)
from task3.eval_task_accuracy import (
    compute_deployment_amortization,
    evaluate_standalone_accuracy,
)
from task3.sampler import MarkovToyValidator


def run_step1_sampler_validation(state_mgr: Task3StateManager, smoke_test: bool = False) -> Dict[str, Any]:
    """Step 1: Validate Exact Speculative Sampling logic and Markov toy goodness-of-fit."""
    step_id = "step1_sampler_validation"
    if state_mgr.is_completed(step_id) and not smoke_test:
        print("\n[Resume] Step 1 already completed. Skipping.")
        return state_mgr.state["step1_sampler"]

    state_mgr.mark_in_progress(step_id)
    print("\n" + "=" * 80)
    print("STEP 1: VALIDATING EXACT SPECULATIVE SAMPLING & MARKOV TOY MODEL")
    print("=" * 80)

    num_trials = 1_000 if smoke_test else 100_000
    validator = MarkovToyValidator(seed=MASTER_SEED)

    print(f"[Step 1] Running {num_trials:,} trials on 3-symbol Markov toy (Correct Sampler)...")
    res_correct = validator.run_simulation(num_trials=num_trials, negative_control=False)
    print(f"  ✓ Correct Sampler: Chi^2 = {res_correct['chi2_stat']:.3f}, p-value = {res_correct['p_value']:.4f}")
    assert res_correct["p_value"] >= 0.01, f"Correct sampler rejected with p={res_correct['p_value']}"

    print(f"[Step 1] Running {num_trials:,} trials on Negative Control (Rejection residual replaced with p)...")
    res_neg = validator.run_simulation(num_trials=num_trials, negative_control=True)
    print(f"  ✓ Negative Control: Chi^2 = {res_neg['chi2_stat']:.3f}, p-value = {res_neg['p_value']:.4e}")
    assert res_neg["p_value"] < 0.01, f"Negative control was not rejected! p={res_neg['p_value']}"

    step1_results = {
        "correct_sampler": res_correct,
        "negative_control": res_neg,
        "status": "passed",
    }
    if not smoke_test:
        state_mgr.record_step("step1_sampler", step_id, step1_results)

    return step1_results


def run_task3_pipeline(
    paths: Optional[Task3Paths] = None,
    modal_volume: Optional[Any] = None,
    smoke_test: bool = False,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Execute complete end-to-end Task 3 pipeline with persistent volume checkpoints."""
    if paths is None:
        paths = Task3Paths()

    state_mgr = Task3StateManager(checkpoint_dir=paths.checkpoint_dir, modal_volume=modal_volume)

    t_pipeline_start = time.perf_counter()
    print("=" * 80)
    print("ATML PA4 — TASK 3 MASTER EXECUTION PIPELINE")
    print(f"Device:         {device.upper()}")
    print(f"Checkpoint Dir: {paths.checkpoint_dir}")
    print(f"Smoke Test:     {smoke_test}")
    print("=" * 80, flush=True)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 1: Sampler Validation
    # ──────────────────────────────────────────────────────────────────────────
    step1_res = run_step1_sampler_validation(state_mgr, smoke_test=smoke_test)

    # Load Tokenizer & Teacher Model
    print(f"\n[Model Setup] Loading Teacher '{TEACHER_MODEL_NAME}' in FP16 on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL_NAME, use_fast=True)
    teacher_model = AutoModelForCausalLM.from_pretrained(
        TEACHER_MODEL_NAME,
        torch_dtype=torch.float16,
        device_map=device,
        attn_implementation="sdpa",
    )
    teacher_model.eval()

    # Load Base Draft Model
    print(f"[Model Setup] Loading Base Draft '{STUDENT_MODEL_NAME}' in FP16 on {device}...")
    base_draft_model = AutoModelForCausalLM.from_pretrained(
        STUDENT_MODEL_NAME,
        torch_dtype=torch.float16,
        device_map=device,
        attn_implementation="sdpa",
    )
    base_draft_model.eval()

    # Load test prompts
    test_prompts = load_held_out_test_prompts(paths)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 2: Pretrained Draft Baseline & Analytical Cost Model
    # ──────────────────────────────────────────────────────────────────────────
    step2_id = "step2_pretrained_baseline"
    if not state_mgr.is_completed(step2_id) or smoke_test:
        state_mgr.mark_in_progress(step2_id)
        print("\n" + "=" * 80)
        print("STEP 2: BENCHMARKING PRETRAINED DRAFT BASELINE & COST CALIBRATION")
        print("=" * 80)

        # 1. Cost model calibration
        cost_model_res = run_analytical_cost_model(teacher_model, base_draft_model, tokenizer, device=device)
        print(f"  ✓ Measured single-step draft/target ratio c = {cost_model_res['c_ratio']:.3f}")

        # 2. Benchmark baseline speculative performance
        baseline_spec_res = run_speculative_suite(
            target_model=teacher_model,
            draft_models_dict={"original_draft": base_draft_model},
            tokenizer=tokenizer,
            prompts=test_prompts,
            gamma_values=[2, 4],
            device=device,
            smoke_test=smoke_test,
        )

        step2_results = {
            "cost_model": cost_model_res,
            "baseline_speculative": baseline_spec_res,
        }
        if not smoke_test:
            state_mgr.record_step("step2_baseline", step2_id, step2_results)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 3: Off-Policy Distillation (Seeds 6304, 6305)
    # ──────────────────────────────────────────────────────────────────────────
    seeds_to_train = [MASTER_SEED] if smoke_test else TRAIN_SEEDS
    off_policy_models = {}

    for seed in seeds_to_train:
        step3_seed_id = f"step3_off_policy_seed{seed}"
        if not state_mgr.is_completed(step3_seed_id) or smoke_test:
            state_mgr.mark_in_progress(step3_seed_id)
            # Create fresh copy of student for training
            student_copy = AutoModelForCausalLM.from_pretrained(
                STUDENT_MODEL_NAME, torch_dtype=torch.float16, device_map=device, attn_implementation="sdpa"
            )
            distill_res = run_off_policy_distillation(
                teacher_model=teacher_model,
                student_model=student_copy,
                tokenizer=tokenizer,
                seed=seed,
                device=device,
                smoke_test=smoke_test,
                paths=paths,
            )
            # Save adapter weights
            adapter_sd = distill_res.pop("adapter_state_dict")
            state_mgr.save_adapter_weights(f"off_policy_seed{seed}", adapter_sd)
            if not smoke_test:
                state_mgr.record_step("step3_off_policy", step3_seed_id, distill_res)
            off_policy_models[f"off_policy_seed{seed}"] = student_copy
        else:
            print(f"\n[Resume] Step 3 Off-Policy Seed {seed} already completed. Loading adapter...")
            student_copy = AutoModelForCausalLM.from_pretrained(
                STUDENT_MODEL_NAME, torch_dtype=torch.float16, device_map=device, attn_implementation="sdpa"
            )
            student_copy, _ = apply_lora_to_model(student_copy)
            adapter_sd = state_mgr.load_adapter_weights(f"off_policy_seed{seed}", device=device)
            if adapter_sd is not None:
                load_lora_state_dict(student_copy, adapter_sd)
            off_policy_models[f"off_policy_seed{seed}"] = student_copy

    # ──────────────────────────────────────────────────────────────────────────
    # Step 4: On-Policy Distillation (Seeds 6304, 6305)
    # ──────────────────────────────────────────────────────────────────────────
    on_policy_models = {}

    for seed in seeds_to_train:
        step4_seed_id = f"step4_on_policy_seed{seed}"
        if not state_mgr.is_completed(step4_seed_id) or smoke_test:
            state_mgr.mark_in_progress(step4_seed_id)
            student_copy = AutoModelForCausalLM.from_pretrained(
                STUDENT_MODEL_NAME, torch_dtype=torch.float16, device_map=device, attn_implementation="sdpa"
            )
            distill_res = run_on_policy_distillation(
                teacher_model=teacher_model,
                student_model=student_copy,
                tokenizer=tokenizer,
                seed=seed,
                device=device,
                smoke_test=smoke_test,
                paths=paths,
            )
            adapter_sd = distill_res.pop("adapter_state_dict")
            state_mgr.save_adapter_weights(f"on_policy_seed{seed}", adapter_sd)
            if not smoke_test:
                state_mgr.record_step("step4_on_policy", step4_seed_id, distill_res)
            on_policy_models[f"on_policy_seed{seed}"] = student_copy
        else:
            print(f"\n[Resume] Step 4 On-Policy Seed {seed} already completed. Loading adapter...")
            student_copy = AutoModelForCausalLM.from_pretrained(
                STUDENT_MODEL_NAME, torch_dtype=torch.float16, device_map=device, attn_implementation="sdpa"
            )
            student_copy, _ = apply_lora_to_model(student_copy)
            adapter_sd = state_mgr.load_adapter_weights(f"on_policy_seed{seed}", device=device)
            if adapter_sd is not None:
                load_lora_state_dict(student_copy, adapter_sd)
            on_policy_models[f"on_policy_seed{seed}"] = student_copy

    # ──────────────────────────────────────────────────────────────────────────
    # Step 5: Common Prefix Distributional Alignment
    # ──────────────────────────────────────────────────────────────────────────
    step5_id = "step5_prefix_analysis"
    all_drafts = {"original_draft": base_draft_model}
    all_drafts.update(off_policy_models)
    all_drafts.update(on_policy_models)

    if not state_mgr.is_completed(step5_id) or smoke_test:
        state_mgr.mark_in_progress(step5_id)
        prefix_entries = load_or_materialize_prefix_banks(
            teacher_model=teacher_model,
            draft_model=base_draft_model,
            tokenizer=tokenizer,
            paths=paths,
            device=device,
            limit=10 if smoke_test else None,
        )
        # Bank (iii): exact speculative prefixes (original draft, gamma=4), and banks (iv): each
        # trained student's own frozen rollouts, produced by its FINAL checkpoint. Every draft is
        # evaluated on every bank, so each student is also scored on the other students' rollouts.
        extra_path = paths.checkpoint_dir / ("extra_prefix_banks_smoke.json" if smoke_test else "extra_prefix_banks.json")
        if extra_path.exists():
            extra_entries = json.loads(extra_path.read_text())
        else:
            bank_prompts = test_prompts[:4] if smoke_test else test_prompts
            extra_entries = generate_speculative_bank(teacher_model, base_draft_model, tokenizer, bank_prompts,
                                                      gamma=4, device=device)
            for k_idx, (name, model) in enumerate(list(off_policy_models.items()) + list(on_policy_models.items())):
                extra_entries += generate_policy_bank(model, tokenizer, bank_prompts, f"own_{name}",
                                                      seed_offset=1000 + 97 * k_idx,
                                                      producer=f"{name} final checkpoint (LoRA, unmerged)",
                                                      device=device)
            extra_path.write_text(json.dumps(extra_entries))
            state_mgr.commit_volume()
        prefix_entries = list(prefix_entries) + extra_entries
        step5_res = evaluate_prefix_bank_distribution(
            teacher_model=teacher_model,
            draft_models_dict=all_drafts,
            prefix_entries=prefix_entries,
            device=device,
            smoke_test=smoke_test,
            tokenizer=tokenizer,
        )
        if not smoke_test:
            state_mgr.record_step("step5_prefix_analysis", step5_id, step5_res)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 6: Real Speculative Execution with Merged Adapters
    # ──────────────────────────────────────────────────────────────────────────
    step6_id = "step6_speculative_benchmarks"
    if not state_mgr.is_completed(step6_id) or smoke_test:
        state_mgr.mark_in_progress(step6_id)
        print("\n" + "=" * 80)
        print("STEP 6: REAL SPECULATIVE EXECUTION WITH MERGED LORA ADAPTERS")
        print("=" * 80)

        # Merge adapters for all trained students
        merged_drafts = {"original_draft": base_draft_model}
        for name, model in list(off_policy_models.items()) + list(on_policy_models.items()):
            print(f"[LoRA Merging] Merging adapters for {name} and checking logit discrepancy...")
            # Sample prompt for discrepancy check
            sample_ids = tokenizer("The quick brown fox jumps over the lazy dog", return_tensors="pt").input_ids.to(device)
            model.eval()
            with torch.no_grad():
                unmerged_logits = model(sample_ids).logits
            merge_lora_into_model(model)
            with torch.no_grad():
                merged_logits = model(sample_ids).logits
            max_diff = torch.max(torch.abs(unmerged_logits - merged_logits)).item()
            print(f"  ✓ {name}: Max logit discrepancy after merge = {max_diff:.2e}")
            merged_drafts[name] = model

        # Benchmark speculative execution on 120 test prompts
        step6_suite = run_speculative_suite(
            target_model=teacher_model,
            draft_models_dict=merged_drafts,
            tokenizer=tokenizer,
            prompts=test_prompts,
            gamma_values=[2, 4],
            device=device,
            smoke_test=smoke_test,
        )

        # Diagnostic: 24 math prompts without EOS to isolate raw throughput
        print("\n[Diagnostic] Running 24 math prompts without EOS...")
        math_24 = [p for p in test_prompts if p["domain"] == "math"][:24]
        diagnostic_eos = run_speculative_suite(
            target_model=teacher_model,
            draft_models_dict=merged_drafts,
            tokenizer=tokenizer,
            prompts=math_24,
            gamma_values=[4],
            device=device,
            smoke_test=smoke_test,
            ignore_eos=True,
        )

        step6_results = {
            "main_benchmark": step6_suite,
            "diagnostic_no_eos_24": diagnostic_eos,
        }
        if not smoke_test:
            state_mgr.record_step("step6_speculative", step6_id, step6_results)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 7: Standalone Task Accuracy & Amortized Economics
    # ──────────────────────────────────────────────────────────────────────────
    step7_id = "step7_task_accuracy"
    if not state_mgr.is_completed(step7_id) or smoke_test:
        state_mgr.mark_in_progress(step7_id)
        print("\n" + "=" * 80)
        print("STEP 7: STANDALONE ACCURACY EVALUATION & DEPLOYMENT ECONOMICS")
        print("=" * 80)

        accuracy_res = evaluate_standalone_accuracy(
            models_dict=all_drafts,
            tokenizer=tokenizer,
            paths=paths,
            device=device,
            smoke_test=smoke_test,
        )

        # Deployment break-even from MEASURED Step 6 per-request times (EOS-aware main benchmark),
        # with upfront cost = teacher-rollout preparation (off-policy only) + distillation training
        # (on-policy training time already includes its student-rollout generation) + adapter merge.
        import numpy as _np
        s6 = state_mgr.state.get("step6_speculative", {}).get("step6_speculative_benchmarks", {}).get("main_benchmark", {})
        meta_path = paths.checkpoint_dir / "teacher_rollouts_meta.json"
        rollout_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        teacher_rollout_sec = rollout_meta.get("generation_seconds")
        target_sec = {r["id"]: r["elapsed_sec"] for r in s6.get("target_only", {}).get("per_prompt", [])}
        amortization = {
            "gpu": "A10G", "gpu_hourly_rate_usd": 1.05,
            "teacher_rollout_prep_sec": teacher_rollout_sec,
            "teacher_rollout_provenance": rollout_meta.get("provenance"),
            "note": "per-request savings = paired mean over the 120 held-out prompts of target-only time minus "
                    "speculative time (EOS-aware, 64-token cap); negative savings => no break-even exists",
            "per_draft": {},
        }
        for name in list(off_policy_models) + list(on_policy_models):
            kind, seed = ("step3_off_policy", "off_policy") if name.startswith("off") else ("step4_on_policy", "on_policy")
            train_sec = state_mgr.state.get(kind, {}).get(f"{kind}_seed{name[-4:]}", {}).get("total_time_sec")
            upfront = (train_sec or 0.0) + ((teacher_rollout_sec or 0.0) if name.startswith("off") else 0.0)
            for gname, g in s6.get(name, {}).items():
                diffs = [target_sec[r["id"]] - r["output_tokens"] / r["tokens_per_sec"]
                         for r in g["per_prompt"] if r["id"] in target_sec and r["tokens_per_sec"] > 0]
                saving = float(_np.mean(diffs)) if diffs else None
                res = compute_deployment_amortization(
                    distill_training_time_sec=upfront,
                    target_time_per_query_sec=float(_np.mean(list(target_sec.values()))) if target_sec else 0.0,
                    speculative_time_per_query_sec=(float(_np.mean(list(target_sec.values()))) - saving) if saving is not None else 0.0,
                    gpu_hourly_rate=1.05,
                )
                res.update({"training_sec": train_sec, "upfront_includes_teacher_rollouts": name.startswith("off"),
                            "paired_mean_saving_sec_per_request": saving, "n_prompts": len(diffs)})
                amortization["per_draft"].setdefault(name, {})[gname] = res

        step7_results = {
            "standalone_accuracy": accuracy_res,
            "amortization": amortization,
        }
        if not smoke_test:
            state_mgr.record_step("step7_task_accuracy", step7_id, step7_results)

    # ──────────────────────────────────────────────────────────────────────────
    # Quality Ablations (Q1: Horizon Sweep, Q2: Entropy, Q3: Reverse vs Forward KL)
    # ──────────────────────────────────────────────────────────────────────────
    ablation_id = "quality_ablations_full"
    if not state_mgr.is_completed(ablation_id) or smoke_test:
        state_mgr.mark_in_progress(ablation_id)
        print("\n" + "=" * 80)
        print("QUALITY ABLATIONS (Q1: Horizon Sweep, Q2: Entropy Safeguarding, Q3: Mode Divergence)")
        print("=" * 80)

        # Q1: Extended Horizon Sweep gamma in {1, 2, 3, 4, 5, 6} on best draft
        best_draft_name = "on_policy_seed6304" if "on_policy_seed6304" in all_drafts else "original_draft"
        q1_prompts = test_prompts[:2] if smoke_test else test_prompts[:30]

        q1_suite = run_speculative_suite(
            target_model=teacher_model,
            draft_models_dict={best_draft_name: all_drafts[best_draft_name]},
            tokenizer=tokenizer,
            prompts=q1_prompts,
            gamma_values=[1, 2, 3, 4, 5, 6],
            device=device,
            smoke_test=smoke_test,
        )

        ablation_results = {
            "q1_horizon_sweep": q1_suite,
        }
        if not smoke_test:
            state_mgr.record_step("quality_ablations", ablation_id, ablation_results)

    total_pipeline_time = time.perf_counter() - t_pipeline_start
    print("\n" + "=" * 80)
    print(f"✓ TASK 3 PIPELINE COMPLETED IN {total_pipeline_time / 60.0:.2f} MINUTES")
    print(f"Results saved to: {paths.checkpoint_dir / 'all_results.json'}")
    print("=" * 80 + "\n")

    return state_mgr.state


def main():
    parser = argparse.ArgumentParser(description="ATML PA4 Task 3 Orchestrator")
    parser.add_argument("--smoke-test", action="store_true", help="Run rapid micro-verification smoke test")
    parser.add_argument("--run-all", action="store_true", help="Run complete Task 3 suite")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    paths = Task3Paths()
    run_task3_pipeline(paths=paths, smoke_test=args.smoke_test, device=args.device)


if __name__ == "__main__":
    main()
