"""task3/distillation.py — Off-policy and on-policy distillation engines for draft models.

Trains LoRA adapters on Qwen2.5-0.5B-Instruct to match Qwen2.5-1.5B-Instruct
using exact forward token-level KL divergence with a 40,000-token quota:
    30,000 mathematics tokens (GSM8K) + 10,000 short-form extraction tokens.
"""

from __future__ import annotations

import gzip
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from transformers import AutoModelForCausalLM, AutoTokenizer

from task3.config import (
    DISTILL_GRAD_CLIP,
    DISTILL_LR,
    DISTILL_TEMPERATURE,
    DISTILL_TOP_P,
    DISTILL_UPDATE_INTERVAL_TOKENS,
    DISTILL_WEIGHT_DECAY,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MATH_RESPONSE_CAP,
    MATH_TOKEN_QUOTA,
    SHORT_RESPONSE_CAP,
    SHORT_TOKEN_QUOTA,
    STUDENT_MODEL_NAME,
    TEACHER_MODEL_NAME,
    TOTAL_TOKEN_QUOTA,
    Task3Paths,
)
from task3.adapter_utils import apply_lora_to_model, extract_lora_state_dict, LoRALinear


def load_training_prompts(paths: Task3Paths) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load and separate GSM8K (500) and short-form (300) training prompts."""
    # 1. GSM8K train prompts
    gsm_prompts = []
    gsm_file = paths.gsm8k_train_path
    opener = gzip.open if str(gsm_file).endswith(".gz") else open
    with opener(gsm_file, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                order = item.get("order", len(gsm_prompts))
                q = item["example"]["question"]
                gsm_prompts.append({
                    "id": f"GSM8K-{order:04d}",
                    "prompt": q,
                    "domain": "math",
                    "response_cap": MATH_RESPONSE_CAP,
                })

    # 2. Short-form train prompts
    short_prompts = []
    short_file = paths.short_train_path
    opener = gzip.open if str(short_file).endswith(".gz") else open
    with opener(short_file, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                short_prompts.append({
                    "id": item["id"],
                    "prompt": item["input"],
                    "domain": "short",
                    "response_cap": SHORT_RESPONSE_CAP,
                })

    return gsm_prompts, short_prompts


class PromptScheduler:
    """Fixed round-robin prompt scheduler cycling through math and short prompts."""

    def __init__(self, gsm_prompts: List[Dict[str, Any]], short_prompts: List[Dict[str, Any]], seed: int = 6304):
        self.rng = random.Random(seed)
        self.gsm_pool = list(gsm_prompts)
        self.short_pool = list(short_prompts)
        self.rng.shuffle(self.gsm_pool)
        self.rng.shuffle(self.short_pool)
        self.gsm_idx = 0
        self.short_idx = 0

    def next_prompt(self, domain: str) -> Dict[str, Any]:
        if domain == "math":
            item = self.gsm_pool[self.gsm_idx % len(self.gsm_pool)]
            self.gsm_idx += 1
            return item
        else:
            item = self.short_pool[self.short_idx % len(self.short_pool)]
            self.short_idx += 1
            return item


def compute_forward_kl_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    """Compute forward token-level KL: D_KL(p_T || q_phi).

    teacher_logits, student_logits: (B, L, V)
    Returns:
        (loss_tensor, scalar_mean_kl)
    """
    t = temperature
    p_log = F.log_softmax(teacher_logits / t, dim=-1)
    p_probs = F.softmax(teacher_logits / t, dim=-1)
    q_log = F.log_softmax(student_logits / t, dim=-1)

    # D_KL(p || q) = sum p * (log p - log q)
    kl_per_token = (p_probs * (p_log - q_log)).sum(dim=-1)  # shape (B, L)
    loss = kl_per_token.mean()
    mean_kl = float(loss.detach().item())
    return loss, mean_kl


def generate_teacher_rollouts_if_needed(
    teacher_model: Any,
    tokenizer: Any,
    paths: Task3Paths,
    seed: int = 6304,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """Generate fixed teacher responses for off-policy distillation and cache them."""
    cached_path = paths.checkpoint_dir / "teacher_rollouts.json"
    if cached_path.exists():
        print(f"[Teacher Rollouts] Loading cached rollouts from {cached_path}...")
        with open(cached_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("[Teacher Rollouts] Generating fixed teacher rollouts on prompts...")
    t_gen0 = time.perf_counter()
    gsm_prompts, short_prompts = load_training_prompts(paths)
    all_prompts = gsm_prompts + short_prompts
    rollouts = []

    teacher_model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)

    for i, p_info in enumerate(all_prompts):
        prompt_text = p_info["prompt"]
        cap = p_info["response_cap"]
        input_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(device)

        prompt_len = input_ids.shape[1]
        with torch.inference_mode():
            # HF generate() has no `generator` kwarg: draw a fresh per-call seed from `gen` (deterministic) and seed the global RNG.
            rollout_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=gen, device=gen.device).item())
            torch.manual_seed(rollout_seed)
            out_ids = teacher_model.generate(
                input_ids,
                max_new_tokens=cap,
                do_sample=True,
                top_k=0,  # override Qwen generation_config (top_k=20, top_p=0.8, rep. penalty 1.1)
                repetition_penalty=1.0,
                temperature=DISTILL_TEMPERATURE,
                top_p=DISTILL_TOP_P,
                pad_token_id=tokenizer.eos_token_id,
            )[0]

        response_ids = out_ids[prompt_len:].tolist()
        rollouts.append({
            "id": p_info["id"],
            "domain": p_info["domain"],
            "prompt": prompt_text,
            "prompt_ids": input_ids[0].tolist(),
            "response_ids": response_ids,
            "response_len": len(response_ids),
            "rollout_seed": rollout_seed,
        })

        if (i + 1) % 100 == 0 or (i + 1) == len(all_prompts):
            print(f"  [Teacher Rollouts] Generated {i + 1}/{len(all_prompts)} rollouts...", flush=True)

    paths.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with open(cached_path, "w", encoding="utf-8") as f:
        json.dump(rollouts, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    meta = {"generation_seconds": time.perf_counter() - t_gen0, "rollouts": len(rollouts),
            "provenance": "measured in-process (time.perf_counter)"}
    (paths.checkpoint_dir / "teacher_rollouts_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[Teacher Rollouts] ✓ Saved {len(rollouts)} rollouts to {cached_path} "
          f"({meta['generation_seconds']:.0f} s).")
    return rollouts


def run_off_policy_distillation(
    teacher_model: Any,
    student_model: Any,
    tokenizer: Any,
    seed: int = 6304,
    math_quota: int = MATH_TOKEN_QUOTA,
    short_quota: int = SHORT_TOKEN_QUOTA,
    device: str = "cuda",
    smoke_test: bool = False,
    paths: Optional[Task3Paths] = None,
) -> Dict[str, Any]:
    """Train student model with forward KL on fixed teacher-generated rollouts."""
    if paths is None:
        paths = Task3Paths()

    if smoke_test:
        math_quota = 300
        short_quota = 200

    print("\n" + "=" * 80)
    print(f"RUNNING OFF-POLICY DISTILLATION (Seed: {seed})")
    print(f"Target Token Quota: {math_quota} Math + {short_quota} Short = {math_quota + short_quota} Total")
    print("=" * 80)

    # 1. Ensure LoRA applied to student
    student_model, lora_dict = apply_lora_to_model(
        student_model, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT, target_modules=LORA_TARGET_MODULES
    )
    student_model.to(device)
    teacher_model.eval()

    # Collect trainable parameters
    trainable_params = [p for p in student_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=DISTILL_LR, weight_decay=DISTILL_WEIGHT_DECAY)
    scaler = GradScaler()

    # 2. Load teacher rollouts
    rollouts = generate_teacher_rollouts_if_needed(teacher_model, tokenizer, paths, seed=seed, device=device)
    math_rollouts = [r for r in rollouts if r["domain"] == "math"]
    short_rollouts = [r for r in rollouts if r["domain"] == "short"]

    rng = random.Random(seed)
    rng.shuffle(math_rollouts)
    rng.shuffle(short_rollouts)

    scored_math_tokens = 0
    scored_short_tokens = 0
    total_optimizer_updates = 0
    accumulated_tokens = 0
    accumulated_loss = torch.tensor(0.0, device=device)
    skipped_updates = 0
    presentations: List[Dict[str, Any]] = []

    loss_history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    math_idx = 0
    short_idx = 0

    optimizer.zero_grad()

    while scored_math_tokens < math_quota or scored_short_tokens < short_quota:
        # Round-robin selection based on remaining quota
        need_math = scored_math_tokens < math_quota
        need_short = scored_short_tokens < short_quota

        if need_math and need_short:
            # Same quota-proportional round-robin rule as the on-policy loop
            domain = "math" if (scored_math_tokens / math_quota <= scored_short_tokens / short_quota) else "short"
        elif need_math:
            domain = "math"
        else:
            domain = "short"

        if domain == "math":
            r_item = math_rollouts[math_idx % len(math_rollouts)]
            math_idx += 1
            max_allowed = math_quota - scored_math_tokens
        else:
            r_item = short_rollouts[short_idx % len(short_rollouts)]
            short_idx += 1
            max_allowed = short_quota - scored_short_tokens

        prompt_ids = r_item["prompt_ids"]
        resp_ids = r_item["response_ids"]
        if not resp_ids:
            continue

        resp_len = min(len(resp_ids), max_allowed)
        full_ids = torch.tensor([prompt_ids + resp_ids[:resp_len]], device=device)
        p_len = len(prompt_ids)

        # Target teacher forward pass (FP16, inference_mode)
        with torch.inference_mode():
            teacher_logits = teacher_model(full_ids).logits  # (1, L, V)
            # Logits predicting the response tokens: positions p_len-1 to p_len-1+resp_len-1
            t_logits = teacher_logits[:, p_len - 1 : p_len - 1 + resp_len, :]

        # Student forward pass with LoRA
        student_model.train()
        with autocast(dtype=torch.float16):
            student_logits = student_model(full_ids).logits
            s_logits = student_logits[:, p_len - 1 : p_len - 1 + resp_len, :]
            token_kl_loss, mean_kl = compute_forward_kl_loss(t_logits, s_logits, temperature=DISTILL_TEMPERATURE)
            # Scale loss by response token count in microbatch
            scaled_loss = token_kl_loss * resp_len

        scaler.scale(scaled_loss).backward()

        accumulated_tokens += resp_len
        accumulated_loss += token_kl_loss.detach() * resp_len
        presentations.append({
            "source_id": r_item["id"], "domain": domain, "rollout_seed": r_item.get("rollout_seed"),
            "response_token_ids": resp_ids[:resp_len], "response_len": len(resp_ids),
            "termination": "eos" if resp_ids and resp_ids[-1] in (151643, 151645) else "length_cap",
            "teacher_scored_tokens": resp_len, "truncated_by_quota": resp_len < len(resp_ids),
        })

        if domain == "math":
            scored_math_tokens += resp_len
        else:
            scored_short_tokens += resp_len

        # Check if update interval reached or final step
        is_final = (scored_math_tokens >= math_quota and scored_short_tokens >= short_quota)
        if accumulated_tokens >= DISTILL_UPDATE_INTERVAL_TOKENS or is_final:
            scaler.unscale_(optimizer)
            # Each microbatch contributed sum-over-tokens KL; normalize by the supervised tokens
            # in THIS update (PA4: "normalize KL by supervised tokens in each optimizer update")
            # before clipping, so the clip acts on the gradient of the per-token mean KL.
            for p_ in trainable_params:
                if p_.grad is not None:
                    p_.grad.div_(accumulated_tokens)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, DISTILL_GRAD_CLIP))
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            update_skipped = scaler.get_scale() < scale_before  # inf/NaN gradients -> step skipped
            skipped_updates += int(update_skipped)
            optimizer.zero_grad()

            total_optimizer_updates += 1
            avg_kl = float(accumulated_loss.item() / accumulated_tokens)
            loss_history.append({
                "update": total_optimizer_updates,
                "tokens_in_update": accumulated_tokens,
                "grad_norm_before_clip": grad_norm,
                "skipped_overflow": bool(update_skipped),
                "loss_scale": scale_before,
                "scored_math_tokens": scored_math_tokens,
                "scored_short_tokens": scored_short_tokens,
                "total_scored_tokens": scored_math_tokens + scored_short_tokens,
                "avg_forward_kl": avg_kl,
                "elapsed_sec": time.perf_counter() - t0,
            })

            if total_optimizer_updates % 20 == 0 or is_final:
                print(
                    f"  [Off-Policy Seed {seed}] Update {total_optimizer_updates:4d} | "
                    f"Tokens: {scored_math_tokens + scored_short_tokens:5d}/{math_quota + short_quota} | "
                    f"KL: {avg_kl:.4f} | Time: {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

            accumulated_tokens = 0
            accumulated_loss = torch.tensor(0.0, device=device)

    total_time = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device == "cuda" else 0.0

    # Extract adapter state dict
    adapter_sd = extract_lora_state_dict(student_model)

    return {
        "seed": seed,
        "method": "off_policy",
        "scored_math_tokens": scored_math_tokens,
        "scored_short_tokens": scored_short_tokens,
        "total_scored_tokens": scored_math_tokens + scored_short_tokens,
        "total_optimizer_updates": total_optimizer_updates,
        "skipped_overflow_updates": skipped_updates,
        "presentations": presentations,
        "total_time_sec": total_time,
        "peak_vram_gb": peak_vram,
        "loss_history": loss_history,
        "adapter_state_dict": adapter_sd,
    }


def run_on_policy_distillation(
    teacher_model: Any,
    student_model: Any,
    tokenizer: Any,
    seed: int = 6304,
    math_quota: int = MATH_TOKEN_QUOTA,
    short_quota: int = SHORT_TOKEN_QUOTA,
    device: str = "cuda",
    smoke_test: bool = False,
    paths: Optional[Task3Paths] = None,
) -> Dict[str, Any]:
    """Train student model with forward KL on dynamically generated student rollouts."""
    if paths is None:
        paths = Task3Paths()

    if smoke_test:
        math_quota = 300
        short_quota = 200

    print("\n" + "=" * 80)
    print(f"RUNNING ON-POLICY DISTILLATION (Seed: {seed})")
    print(f"Target Token Quota: {math_quota} Math + {short_quota} Short = {math_quota + short_quota} Total")
    print("=" * 80)

    # 1. Apply LoRA to student
    student_model, lora_dict = apply_lora_to_model(
        student_model, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT, target_modules=LORA_TARGET_MODULES
    )
    student_model.to(device)
    teacher_model.eval()

    trainable_params = [p for p in student_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=DISTILL_LR, weight_decay=DISTILL_WEIGHT_DECAY)
    scaler = GradScaler()

    gsm_prompts, short_prompts = load_training_prompts(paths)
    scheduler = PromptScheduler(gsm_prompts, short_prompts, seed=seed)

    gen = torch.Generator(device=device).manual_seed(seed)

    scored_math_tokens = 0
    scored_short_tokens = 0
    total_optimizer_updates = 0
    accumulated_tokens = 0
    accumulated_loss = torch.tensor(0.0, device=device)
    skipped_updates = 0
    presentations: List[Dict[str, Any]] = []

    loss_history: List[Dict[str, Any]] = []
    own_rollout_bank: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    optimizer.zero_grad()

    while scored_math_tokens < math_quota or scored_short_tokens < short_quota:
        need_math = scored_math_tokens < math_quota
        need_short = scored_short_tokens < short_quota

        if need_math and need_short:
            domain = "math" if (scored_math_tokens / math_quota <= scored_short_tokens / short_quota) else "short"
        elif need_math:
            domain = "math"
        else:
            domain = "short"

        p_info = scheduler.next_prompt(domain)
        prompt_text = p_info["prompt"]
        cap = p_info["response_cap"]
        max_allowed = (math_quota - scored_math_tokens) if domain == "math" else (short_quota - scored_short_tokens)

        input_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(device)

        prompt_len = input_ids.shape[1]

        # 1. Generate student response at current checkpoint (NO AUTOGRAD THROUGH GENERATION)
        student_model.eval()
        with torch.inference_mode():
            gen_cap = min(cap, max_allowed)
            if gen_cap <= 0:
                break
            # HF generate() has no `generator` kwarg: draw a fresh per-call seed from `gen` (deterministic) and seed the global RNG.
            rollout_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=gen, device=gen.device).item())
            torch.manual_seed(rollout_seed)
            out_ids = student_model.generate(
                input_ids,
                max_new_tokens=gen_cap,
                do_sample=True,
                top_k=0,  # override Qwen generation_config (top_k=20, top_p=0.8, rep. penalty 1.1)
                repetition_penalty=1.0,
                temperature=DISTILL_TEMPERATURE,
                top_p=DISTILL_TOP_P,
                pad_token_id=tokenizer.eos_token_id,
            )[0]

        resp_ids = out_ids[prompt_len:].tolist()
        resp_len = len(resp_ids)
        if resp_len == 0:
            continue

        # Save sample rollouts for own-student prefix bank evaluation
        if len(own_rollout_bank) < 100:
            own_rollout_bank.append({
                "id": p_info["id"],
                "domain": domain,
                "prompt": prompt_text,
                "prompt_ids": input_ids[0].tolist(),
                "response_ids": resp_ids,
            })

        full_ids = out_ids.unsqueeze(0)

        # 2. Teacher soft-scores the student prefix tokens
        with torch.inference_mode():
            t_logits = teacher_model(full_ids).logits[:, prompt_len - 1 : prompt_len - 1 + resp_len, :]

        # 3. Student forward pass with LoRA gradients
        student_model.train()
        with autocast(dtype=torch.float16):
            s_logits = student_model(full_ids).logits[:, prompt_len - 1 : prompt_len - 1 + resp_len, :]
            token_kl_loss, mean_kl = compute_forward_kl_loss(t_logits, s_logits, temperature=DISTILL_TEMPERATURE)
            scaled_loss = token_kl_loss * resp_len

        scaler.scale(scaled_loss).backward()

        accumulated_tokens += resp_len
        accumulated_loss += token_kl_loss.detach() * resp_len
        presentations.append({
            "source_id": p_info["id"], "domain": domain, "rollout_seed": rollout_seed,
            "response_token_ids": resp_ids, "response_len": resp_len,
            "termination": "eos" if resp_ids[-1] in (151643, 151645) else (
                "quota" if resp_len >= max_allowed else "length_cap"),
            "teacher_scored_tokens": resp_len, "truncated_by_quota": resp_len >= max_allowed and resp_ids[-1] not in (151643, 151645),
        })

        if domain == "math":
            scored_math_tokens += resp_len
        else:
            scored_short_tokens += resp_len

        is_final = (scored_math_tokens >= math_quota and scored_short_tokens >= short_quota)
        if accumulated_tokens >= DISTILL_UPDATE_INTERVAL_TOKENS or is_final:
            scaler.unscale_(optimizer)
            # Each microbatch contributed sum-over-tokens KL; normalize by the supervised tokens
            # in THIS update (PA4: "normalize KL by supervised tokens in each optimizer update")
            # before clipping, so the clip acts on the gradient of the per-token mean KL.
            for p_ in trainable_params:
                if p_.grad is not None:
                    p_.grad.div_(accumulated_tokens)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, DISTILL_GRAD_CLIP))
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            update_skipped = scaler.get_scale() < scale_before  # inf/NaN gradients -> step skipped
            skipped_updates += int(update_skipped)
            optimizer.zero_grad()

            total_optimizer_updates += 1
            avg_kl = float(accumulated_loss.item() / accumulated_tokens)
            loss_history.append({
                "update": total_optimizer_updates,
                "tokens_in_update": accumulated_tokens,
                "grad_norm_before_clip": grad_norm,
                "skipped_overflow": bool(update_skipped),
                "loss_scale": scale_before,
                "scored_math_tokens": scored_math_tokens,
                "scored_short_tokens": scored_short_tokens,
                "total_scored_tokens": scored_math_tokens + scored_short_tokens,
                "avg_forward_kl": avg_kl,
                "elapsed_sec": time.perf_counter() - t0,
            })

            if total_optimizer_updates % 20 == 0 or is_final:
                print(
                    f"  [On-Policy Seed {seed}] Update {total_optimizer_updates:4d} | "
                    f"Tokens: {scored_math_tokens + scored_short_tokens:5d}/{math_quota + short_quota} | "
                    f"KL: {avg_kl:.4f} | Time: {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

            accumulated_tokens = 0
            accumulated_loss = torch.tensor(0.0, device=device)

    total_time = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device == "cuda" else 0.0
    adapter_sd = extract_lora_state_dict(student_model)

    return {
        "seed": seed,
        "method": "on_policy",
        "scored_math_tokens": scored_math_tokens,
        "scored_short_tokens": scored_short_tokens,
        "total_scored_tokens": scored_math_tokens + scored_short_tokens,
        "total_optimizer_updates": total_optimizer_updates,
        "skipped_overflow_updates": skipped_updates,
        "presentations": presentations,
        "total_time_sec": total_time,
        "peak_vram_gb": peak_vram,
        "loss_history": loss_history,
        "adapter_state_dict": adapter_sd,
        "own_rollout_bank": own_rollout_bank,
    }
