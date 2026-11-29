"""task3/case_studies.py — Logged speculative-decoding traces for the qualitative analysis.

Re-runs exact speculative sampling (gamma=4, temperature 1, 64-token cap) on all 120 held-out prompts
for the original draft and one merged off-policy and on-policy student (seed 6304), using the same
per-prompt generator seeds as the Step 6 benchmark (6304 + 7 * prompt_index). Every round's proposals,
p(x), q(x), acceptance probability, residual/bonus token and the top-3 tokens of p and q at a rejection
are logged so the qualitative case studies can be built from real decisions instead of invented ones.

Not a timing run: tracing adds host syncs. Tokens match Step 6 up to GPU kernel nondeterminism.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from task3.adapter_utils import apply_lora_to_model, load_lora_state_dict, merge_lora_into_model
from task3.checkpoint import Task3StateManager
from task3.config import SPEED_TEST_NEW_TOKEN_CAP, STUDENT_MODEL_NAME, TEACHER_MODEL_NAME, Task3Paths
from task3.eval_speculative import load_held_out_test_prompts
from task3.sampler import run_speculative_generation

CASE_STUDY_DRAFTS = ["original_draft", "off_policy_seed6304", "on_policy_seed6304"]
CASE_STUDY_GAMMA = 4


def _load_draft(name: str, state_mgr: Task3StateManager, device: str):
    model = AutoModelForCausalLM.from_pretrained(
        STUDENT_MODEL_NAME, torch_dtype=torch.float16, device_map=device, attn_implementation="sdpa"
    )
    if name != "original_draft":
        model, _ = apply_lora_to_model(model)
        sd = state_mgr.load_adapter_weights(name, device=device)
        if sd is None:
            raise FileNotFoundError(f"Adapter weights for {name} not found on the volume")
        load_lora_state_dict(model, sd)
        merge_lora_into_model(model)
    model.eval()
    return model


def run_case_study_traces(paths: Task3Paths, modal_volume: Any = None, device: str = "cuda") -> Path:
    state_mgr = Task3StateManager(checkpoint_dir=paths.checkpoint_dir, modal_volume=modal_volume)
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL_NAME, use_fast=True)
    target = AutoModelForCausalLM.from_pretrained(
        TEACHER_MODEL_NAME, torch_dtype=torch.float16, device_map=device, attn_implementation="sdpa"
    )
    target.eval()
    prompts = load_held_out_test_prompts(paths)

    def tok_str(t: int) -> str:
        return tokenizer.decode([t])

    out: Dict[str, Any] = {
        "config": {
            "gamma": CASE_STUDY_GAMMA, "temperature": 1.0, "top_p": 1.0,
            "max_new_tokens": SPEED_TEST_NEW_TOKEN_CAP,
            "seed_rule": "torch.Generator(cuda).manual_seed(6304 + 7 * prompt_index), as in Step 6",
            "drafts": CASE_STUDY_DRAFTS, "adapters": "merged into a fresh 0.5B backbone",
        },
        "runs": {},
    }
    for name in CASE_STUDY_DRAFTS:
        print(f"[Case studies] Tracing {name} on {len(prompts)} prompts...", flush=True)
        draft = _load_draft(name, state_mgr, device)
        runs: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        for idx, p_info in enumerate(prompts):
            input_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": p_info["prompt"]}],
                tokenize=True, add_generation_prompt=True, return_tensors="pt",
            ).to(device)
            gen = torch.Generator(device=device).manual_seed(6304 + idx * 7)
            trace: List[Dict[str, Any]] = []
            res = run_speculative_generation(
                target_model=target, draft_model=draft, input_ids=input_ids,
                max_new_tokens=SPEED_TEST_NEW_TOKEN_CAP, gamma=CASE_STUDY_GAMMA,
                temperature=1.0, top_p=1.0, eos_token_id=tokenizer.eos_token_id,
                generator=gen, trace=trace,
            )
            for r in trace:
                for e in r["proposed"]:
                    e["text"] = tok_str(e["token"])
                    for key in ("p_top3", "q_top3"):
                        if key in e:
                            e[key] = [[tok_str(t), v] for t, v in e[key]]
                for key in ("residual", "bonus"):
                    if r[key] is not None:
                        r[key]["text"] = tok_str(r[key]["token"])
                r["drafted_text"] = [tok_str(t) for t in r["drafted"]]
                r["emitted_text"] = [tok_str(t) for t in r["emitted"]]
            gen_ids = res["output_ids"][input_ids.shape[1]:]
            runs.append({
                "id": p_info["id"], "domain": p_info["domain"], "split": p_info["split"],
                "prompt": p_info["prompt"], "gold_answer": p_info["gold_answer"],
                "output_text": tokenizer.decode(gen_ids, skip_special_tokens=True),
                "output_tokens": res["output_tokens"],
                "acceptance_rate": res["acceptance_rate"],
                "mean_accepted_prefix": res["mean_accepted_prefix"],
                "total_rounds": res["total_rounds"],
                "rounds": trace,
            })
        mean_acc = sum(r["acceptance_rate"] for r in runs) / len(runs)
        print(f"[Case studies] {name}: mean acceptance {mean_acc:.4f} ({time.perf_counter() - t0:.0f} s)", flush=True)
        out["runs"][name] = runs
        del draft
        torch.cuda.empty_cache()

    save_path = paths.checkpoint_dir / "case_study_traces.json"
    save_path.write_text(json.dumps(out, ensure_ascii=False))
    state_mgr.commit_volume()
    print(f"[Case studies] Saved {save_path}", flush=True)
    return save_path
