"""task3/step6_rerun.py — Step 6 speculative benchmark rerun with the full measurement protocol.

Adds what the first Step 6 run lacked:
  * two paired repetitions per (draft, gamma) condition, with the same per-prompt generator seeds
    across drafts inside a repetition (rep 0 reuses the original Step 6 seeds);
  * counterbalanced order: repetition 1 visits the conditions in the reverse order of repetition 0,
    and inside each condition the adjacent target-only block runs before or after the speculative
    block in alternation (ABBA);
  * an adjacent target-only timing for every condition (not a single up-front reference);
  * peak allocated GPU memory per prompt and per block (speculative and target-only);
  * prefill (target, draft) and host overhead reported separately from the four round phases;
  * per-prompt EOS / truncation flags;
  * merged-vs-unmerged logit error for every adapter on the same prompt batch, saved to results;
  * one unmerged adapter timed separately (wrapper overhead; not the primary comparison);
  * model and adapter parameter counts.

Merged drafts are plain FP16 0.5B models: after merging, each LoRALinear wrapper is replaced by
its base nn.Linear so the merged draft has exactly the original architecture.

Results go to <checkpoint_dir>/step6_rerun_results.json (partial results are rewritten after
every block so a crash keeps completed blocks). Existing state.json / all_results.json are untouched.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from task3.adapter_utils import LoRALinear, apply_lora_to_model, load_lora_state_dict, merge_lora_into_model
from task3.checkpoint import Task3StateManager
from task3.config import SPEED_TEST_NEW_TOKEN_CAP, STUDENT_MODEL_NAME, TEACHER_MODEL_NAME, Task3Paths
from task3.eval_speculative import load_held_out_test_prompts
from task3.sampler import run_speculative_generation

DRAFT_NAMES = ["original_draft", "off_policy_seed6304", "off_policy_seed6305",
               "on_policy_seed6304", "on_policy_seed6305"]
GAMMAS = [2, 4]
N_REPS = 2
UNMERGED_ADAPTER = "off_policy_seed6304"
REP_SEED_OFFSET = 1_000_003  # rep r adds r * offset to the original Step 6 per-prompt seeds
N_DISCREPANCY_PROMPTS = 8
RESULTS_NAME = "step6_rerun_results.json"


def _load_fp16(name: str, device: str):
    return AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.float16, device_map=device, attn_implementation="sdpa"
    ).eval()


def _unwrap_merged(model: nn.Module) -> int:
    """Replace every (merged) LoRALinear with its base nn.Linear. Returns the number replaced."""
    n = 0
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                assert child.merged, "unwrap called on an unmerged adapter"
                setattr(module, child_name, child.base_linear)
                n += 1
    return n


def _load_lora(name: str, state_mgr: Task3StateManager, device: str):
    model = _load_fp16(STUDENT_MODEL_NAME, device)
    model, _ = apply_lora_to_model(model)
    sd = state_mgr.load_adapter_weights(name, device=device)
    if sd is None:
        raise FileNotFoundError(f"Adapter weights for {name} not found on the volume")
    load_lora_state_dict(model, sd)
    return model.eval()


def _param_counts(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    lora = sum(p.numel() for n, p in model.named_parameters() if "lora_A" in n or "lora_B" in n)
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    tied = emb.data_ptr() == head.data_ptr()
    return {"total_unique": int(total), "lora_adapter": int(lora), "backbone": int(total - lora),
            "embedding": int(emb.numel()), "lm_head_tied_to_embedding": bool(tied)}


def _eos_flags(gen_ids: List[int], eos_id: int, cap: int) -> Dict[str, Any]:
    eos = eos_id in gen_ids
    return {"eos_emitted": bool(eos), "truncated_at_cap": bool((not eos) and len(gen_ids) >= cap),
            "eos_position": (gen_ids.index(eos_id) + 1) if eos else None}


def _encode(tokenizer, prompt: str, device: str) -> torch.Tensor:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(device)


def _target_block(target, tokenizer, encoded, prompts, rep: int, cap: int) -> Dict[str, Any]:
    """Target-only sampling with HF generate (same settings and seed rule as the original Step 6)."""
    recs = []
    torch.cuda.reset_peak_memory_stats()
    for idx, (p_info, ids) in enumerate(zip(prompts, encoded)):
        gen = torch.Generator(device="cuda").manual_seed(6304 + idx + rep * REP_SEED_OFFSET)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        with torch.inference_mode():
            rollout_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=gen, device="cuda").item())
            torch.manual_seed(rollout_seed)
            out = target.generate(ids, max_new_tokens=cap, do_sample=True, top_k=0, repetition_penalty=1.0,
                                  temperature=1.0, top_p=1.0, pad_token_id=tokenizer.eos_token_id)[0]
        torch.cuda.synchronize()
        el = time.perf_counter() - t0
        gen_ids = out[ids.shape[1]:].tolist()
        recs.append({"id": p_info["id"], "domain": p_info["domain"], "split": p_info["split"],
                     "prompt_tokens": int(ids.shape[1]), "new_tokens": len(gen_ids), "elapsed_sec": el,
                     "tokens_per_sec": len(gen_ids) / el if el > 0 else 0.0,
                     "peak_alloc_gb": torch.cuda.max_memory_allocated() / 1024**3,
                     "peak_increment_gb": (torch.cuda.max_memory_allocated() - base) / 1024**3,
                     **_eos_flags(gen_ids, tokenizer.eos_token_id, cap)})
    return {"per_prompt": recs, "peak_alloc_gb": max(r["peak_alloc_gb"] for r in recs),
            "peak_increment_gb": max(r["peak_increment_gb"] for r in recs),
            "mean_tokens_per_sec": float(np.mean([r["tokens_per_sec"] for r in recs])),
            "mean_latency_sec": float(np.mean([r["elapsed_sec"] for r in recs]))}


def _spec_block(target, draft, tokenizer, encoded, prompts, gamma: int, rep: int, cap: int) -> Dict[str, Any]:
    recs = []
    for idx, (p_info, ids) in enumerate(zip(prompts, encoded)):
        gen = torch.Generator(device="cuda").manual_seed(6304 + idx * 7 + rep * REP_SEED_OFFSET)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        r = run_speculative_generation(target_model=target, draft_model=draft, input_ids=ids,
                                       max_new_tokens=cap, gamma=gamma, temperature=1.0, top_p=1.0,
                                       eos_token_id=tokenizer.eos_token_id, generator=gen, profile_latency=True)
        peak = torch.cuda.max_memory_allocated() / 1024**3
        gen_ids = r["output_ids"][ids.shape[1]:]
        recs.append({
            "id": p_info["id"], "domain": p_info["domain"], "split": p_info["split"],
            "prompt_tokens": int(ids.shape[1]), "output_tokens": r["output_tokens"],
            "elapsed_sec": r["total_time_sec"], "tokens_per_sec": r["tokens_per_sec"],
            "accepted": r["total_accepted_tokens"], "examined": r["total_draft_tokens"],
            "proposed": r["total_proposed_tokens"],
            "accepted_over_examined": r["accepted_over_examined"],
            "accepted_over_proposed": r["accepted_over_proposed"],
            "mean_accepted_prefix": r["mean_accepted_prefix"], "rounds": r["total_rounds"],
            "target_passes": r["total_target_passes"], "draft_passes": r["total_draft_passes"],
            "target_passes_per_token": r["target_passes_per_token"],
            "draft_passes_per_token": (r["total_draft_passes"] / r["output_tokens"]) if r["output_tokens"] else 0.0,
            "latency_decomposition": r["latency_decomposition"],
            "positional_stats": r["positional_stats"],
            "peak_alloc_gb": peak,
            "peak_increment_gb": peak - base / 1024**3,
            **_eos_flags(gen_ids, tokenizer.eos_token_id, cap),
        })
    return {"per_prompt": recs, "peak_alloc_gb": max(r["peak_alloc_gb"] for r in recs),
            "peak_increment_gb": max(r["peak_increment_gb"] for r in recs),
            "mean_tokens_per_sec": float(np.mean([r["tokens_per_sec"] for r in recs])),
            "mean_acceptance": float(np.mean([r["accepted_over_examined"] for r in recs]))}


def _attach_ratios(spec: Dict[str, Any], tgt: Dict[str, Any]) -> None:
    t_by = {r["id"]: r for r in tgt["per_prompt"]}
    for r in spec["per_prompt"]:
        t = t_by[r["id"]]
        r["target_only_tokens_per_sec"] = t["tokens_per_sec"]
        r["target_only_elapsed_sec"] = t["elapsed_sec"]
        r["throughput_ratio"] = r["tokens_per_sec"] / t["tokens_per_sec"] if t["tokens_per_sec"] > 0 else None
    ratios = [r["throughput_ratio"] for r in spec["per_prompt"] if r["throughput_ratio"] is not None]
    spec["mean_throughput_ratio"] = float(np.mean(ratios))
    spec["ratio_of_mean_tokens_per_sec"] = spec["mean_tokens_per_sec"] / tgt["mean_tokens_per_sec"]


def _cost_model(target, draft, reps: int = 30) -> Dict[str, Any]:
    """Single-step draft/target cost and gamma-token verification cost, with a 64-token cached context."""
    ctx = torch.randint(100, 1000, (1, 64), device="cuda")

    def timed(model, n_new):
        from transformers import DynamicCache
        times = []
        for i in range(reps + 5):
            cache = DynamicCache()
            with torch.no_grad():
                model(ctx, past_key_values=cache, use_cache=True)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(torch.full((1, n_new), 400, device="cuda"), past_key_values=cache, use_cache=True)
                torch.cuda.synchronize()
            if i >= 5:
                times.append(time.perf_counter() - t0)
        return float(np.median(times))

    tau_d, tau_t = timed(draft, 1), timed(target, 1)
    out = {"tau_d_ms": tau_d * 1e3, "tau_t_ms": tau_t * 1e3, "c": tau_d / tau_t, "v_gamma": {}, "context_tokens": 64,
           "statistic": f"median over {reps} synchronized calls after 5 warmups"}
    for g in GAMMAS:
        # Verification feeds the pending token plus gamma drafts, i.e. gamma+1 positions (gamma on round 1).
        out["v_gamma"][f"gamma_{g}"] = timed(target, g + 1) / tau_t
    return out


def run_step6_rerun(paths: Task3Paths, modal_volume: Any = None, smoke_test: bool = False) -> Path:
    state_mgr = Task3StateManager(checkpoint_dir=paths.checkpoint_dir, modal_volume=modal_volume)
    save_path = paths.checkpoint_dir / ("step6_rerun_smoke.json" if smoke_test else RESULTS_NAME)
    cap = SPEED_TEST_NEW_TOKEN_CAP
    t_run = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL_NAME, use_fast=True)
    target = _load_fp16(TEACHER_MODEL_NAME, "cuda")
    prompts = load_held_out_test_prompts(paths)
    if smoke_test:
        prompts = prompts[:3] + prompts[60:62] + prompts[90:92]
    encoded = [_encode(tokenizer, p["prompt"], "cuda") for p in prompts]
    disc_ids = encoded[:N_DISCREPANCY_PROMPTS]

    out: Dict[str, Any] = {
        "config": {
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "drafts": DRAFT_NAMES, "gammas": GAMMAS, "repetitions": N_REPS, "max_new_tokens": cap,
            "temperature": 1.0, "top_p": 1.0, "eos_aware": True, "n_prompts": len(prompts),
            "seed_rule": {"speculative": f"6304 + 7*prompt_index + rep*{REP_SEED_OFFSET}",
                          "target_only": f"6304 + prompt_index + rep*{REP_SEED_OFFSET}"},
            "order": "rep 0 visits conditions in listed order, rep 1 in reverse; inside condition k of rep r "
                     "the target-only block runs first when (k + r) is even, else second",
            "merged_drafts": "LoRA merged into a fresh FP16 0.5B backbone, wrappers replaced by plain nn.Linear",
            "unmerged_adapter": UNMERGED_ADAPTER,
            "peak_memory": "torch.cuda.max_memory_allocated reset before every prompt. All models stay resident, so "
                           "peak_alloc_gb includes every loaded model; peak_increment_gb is the peak above the "
                           "allocation at prompt start. Standalone peak for a configuration = weight_bytes of the "
                           "models it uses + peak_increment_gb.",
            "smoke_test": smoke_test,
        },
        "param_counts": {}, "merge_discrepancy": {}, "load_and_merge_sec": {}, "blocks": [],
        "unmerged_timing": [],
    }

    def save():
        out["elapsed_total_sec"] = time.perf_counter() - t_run
        save_path.write_text(json.dumps(out))
        state_mgr.commit_volume()

    out["param_counts"]["target"] = _param_counts(target)
    out["weight_bytes_gb"] = {"target": sum(p.numel() * p.element_size() for p in target.parameters()) / 1024**3}

    # ── Load drafts: merge each adapter, record merged-vs-unmerged error, then unwrap ──
    drafts: Dict[str, nn.Module] = {}
    unmerged_model: Optional[nn.Module] = None
    for name in DRAFT_NAMES:
        t0 = time.perf_counter()
        if name == "original_draft":
            drafts[name] = _load_fp16(STUDENT_MODEL_NAME, "cuda")
            out["param_counts"][name] = _param_counts(drafts[name])
            out["weight_bytes_gb"][name] = sum(p.numel() * p.element_size() for p in drafts[name].parameters()) / 1024**3
            out["load_and_merge_sec"][name] = {"load": time.perf_counter() - t0}
            continue
        model = _load_lora(name, state_mgr, "cuda")
        out["param_counts"][name] = _param_counts(model)
        t_load = time.perf_counter() - t0
        with torch.no_grad():
            unmerged_logits = [model(ids).logits.float() for ids in disc_ids]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        merge_lora_into_model(model)
        n_unwrapped = _unwrap_merged(model)
        torch.cuda.synchronize()
        t_merge = time.perf_counter() - t1
        assert not any(isinstance(m, LoRALinear) for m in model.modules())
        max_abs, mean_abs, argmax_agree, n_pos = 0.0, 0.0, 0, 0
        with torch.no_grad():
            for ids, ul in zip(disc_ids, unmerged_logits):
                ml = model(ids).logits.float()
                d = (ml - ul).abs()
                max_abs = max(max_abs, float(d.max()))
                mean_abs += float(d.mean()) * ids.shape[1]
                argmax_agree += int((ml.argmax(-1) == ul.argmax(-1)).sum())
                n_pos += ids.shape[1]
        out["merge_discrepancy"][name] = {
            "n_prompts": len(disc_ids), "n_positions": n_pos, "max_abs_logit_diff": max_abs,
            "mean_abs_logit_diff": mean_abs / n_pos, "argmax_agreement": argmax_agree / n_pos,
            "prompt_ids": [p["id"] for p in prompts[:len(disc_ids)]],
            "wrappers_replaced": n_unwrapped,
        }
        out["load_and_merge_sec"][name] = {"load_and_apply_adapter": t_load, "merge_and_unwrap": t_merge}
        out["param_counts"][name + "_merged"] = _param_counts(model)
        out["weight_bytes_gb"][name] = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**3
        drafts[name] = model
        print(f"[Step6 rerun] {name}: merged, max|dlogit| = {max_abs:.3e}", flush=True)
    unmerged_model = _load_lora(UNMERGED_ADAPTER, state_mgr, "cuda")
    out["weight_bytes_gb"][UNMERGED_ADAPTER + "_unmerged"] = sum(
        p.numel() * p.element_size() for p in unmerged_model.parameters()) / 1024**3
    save()

    # ── Warmup (not recorded) ──
    for ids in encoded[:2]:
        with torch.inference_mode():
            target.generate(ids, max_new_tokens=16, do_sample=True, top_k=0, pad_token_id=tokenizer.eos_token_id)
        for d in list(drafts.values()) + [unmerged_model]:
            run_speculative_generation(target, d, ids, max_new_tokens=16, gamma=4, temperature=1.0,
                                       eos_token_id=tokenizer.eos_token_id,
                                       generator=torch.Generator(device="cuda").manual_seed(0))
    torch.cuda.synchronize()

    # ── Cost model per draft (merged), and for the unmerged adapter ──
    out["cost_model"] = {name: _cost_model(target, d) for name, d in drafts.items()}
    out["cost_model"][UNMERGED_ADAPTER + "_unmerged"] = _cost_model(target, unmerged_model)
    save()

    # ── Main benchmark: counterbalanced, adjacent target-only per condition ──
    conditions = [(n, g) for n in DRAFT_NAMES for g in GAMMAS]
    for rep in range(N_REPS):
        order = conditions if rep == 0 else conditions[::-1]
        for k, (name, gamma) in enumerate(order):
            target_first = (k + rep) % 2 == 0
            t0 = time.time()
            if target_first:
                tgt = _target_block(target, tokenizer, encoded, prompts, rep, cap)
            spec = _spec_block(target, drafts[name], tokenizer, encoded, prompts, gamma, rep, cap)
            if not target_first:
                tgt = _target_block(target, tokenizer, encoded, prompts, rep, cap)
            _attach_ratios(spec, tgt)
            out["blocks"].append({"rep": rep, "order_index": k, "draft": name, "gamma": gamma,
                                  "target_first": target_first, "wall_start_unix": t0,
                                  "speculative": spec, "target_only": tgt})
            print(f"[Step6 rerun] rep {rep} #{k} {name} g={gamma} target_first={target_first}: "
                  f"spec {spec['mean_tokens_per_sec']:.1f} tok/s, target {tgt['mean_tokens_per_sec']:.1f} tok/s, "
                  f"acc {spec['mean_acceptance']:.3f}, ratio {spec['mean_throughput_ratio']:.3f} "
                  f"({time.perf_counter() - t_run:.0f} s elapsed)", flush=True)
            save()

    # ── Unmerged adapter (wrapper overhead): adjacent merged run of the same adapter, ABBA ──
    for rep in range(N_REPS):
        for k, gamma in enumerate(GAMMAS):
            unmerged_first = (k + rep) % 2 == 0
            runs = {}
            for kind in (["unmerged", "merged"] if unmerged_first else ["merged", "unmerged"]):
                model = unmerged_model if kind == "unmerged" else drafts[UNMERGED_ADAPTER]
                runs[kind] = _spec_block(target, model, tokenizer, encoded, prompts, gamma, rep, cap)
            out["unmerged_timing"].append({"rep": rep, "gamma": gamma, "adapter": UNMERGED_ADAPTER,
                                           "unmerged_first": unmerged_first, **runs})
            print(f"[Step6 rerun] unmerged rep {rep} g={gamma}: unmerged {runs['unmerged']['mean_tokens_per_sec']:.1f} "
                  f"vs merged {runs['merged']['mean_tokens_per_sec']:.1f} tok/s", flush=True)
            save()

    out["status"] = "complete"
    save()
    print(f"[Step6 rerun] Done in {(time.perf_counter() - t_run) / 60:.1f} min -> {save_path}", flush=True)
    return save_path
