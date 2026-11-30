"""task3/sampler.py — Exact speculative sampling engine & Markov toy validator.

Implements exact stochastic acceptance, normalized positive residual sampling,
bonus token generation, and precise KV cache rollback/advancement.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import scipy.stats as stats
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache


def sample_token_from_probs(probs: torch.Tensor, generator: Optional[torch.Generator] = None) -> int:
    """Sample a single discrete token index from a probability distribution vector."""
    if probs.ndim > 1:
        probs = probs.squeeze(0)
    # Ensure numerical stability
    probs = probs.float()
    probs = torch.clamp(probs, min=0.0)
    probs_sum = probs.sum()
    if probs_sum <= 0 or torch.isnan(probs_sum):
        probs = torch.ones_like(probs) / probs.numel()
    else:
        probs = probs / probs_sum
    token_idx = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(token_idx.item())


def stochastic_acceptance_and_residual(
    p_dist: torch.Tensor,
    q_dist: torch.Tensor,
    proposed_token: int,
    generator: Optional[torch.Generator] = None,
    negative_control: bool = False,
) -> Tuple[bool, Optional[int], float]:
    """Execute stochastic acceptance test and residual sampling if rejected.

    Acceptance rule:
        a = min(1.0, p(x) / q(x))
    Rejection residual:
        r(y) = max(0, p(y) - q(y)) / sum_z max(0, p(z) - q(z))

    Args:
        p_dist: Target distribution (vocab_size,)
        q_dist: Draft distribution (vocab_size,)
        proposed_token: Proposed token index x ~ q
        generator: Optional PyTorch random generator
        negative_control: If True, replace residual r with p (deliberately broken control)

    Returns:
        (accepted, residual_token, accept_prob)
    """
    p_x = float(p_dist[proposed_token].item())
    q_x = float(q_dist[proposed_token].item())

    if q_x <= 1e-12:
        accept_prob = 1.0 if p_x > 0 else 0.0
    else:
        accept_prob = min(1.0, p_x / q_x)

    rand_val = torch.rand(1, generator=generator, device=generator.device if generator is not None else p_dist.device).item()

    if rand_val < accept_prob:  # u ~ U[0,1): accept with probability exactly a
        return True, None, accept_prob

    # Proposal rejected -> sample from normalized positive residual
    if negative_control:
        # Deliberately incorrect sampler: samples directly from p
        residual_token = sample_token_from_probs(p_dist, generator=generator)
    else:
        diff = torch.clamp(p_dist - q_dist, min=0.0)
        diff_sum = diff.sum()
        if diff_sum <= 1e-12:
            # Numerically identical distributions or edge case
            residual_probs = p_dist
        else:
            residual_probs = diff / diff_sum
        residual_token = sample_token_from_probs(residual_probs, generator=generator)

    return False, residual_token, accept_prob


class MarkovToyValidator:
    """3-symbol Markov chain validation suite for Exact Speculative Sampling."""

    def __init__(self, seed: int = 6304):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # 3 symbols: 0, 1, 2
        # Target transition matrix P (3x3)
        self.P_target = np.array([
            [0.60, 0.30, 0.10],
            [0.15, 0.70, 0.15],
            [0.20, 0.20, 0.60],
        ], dtype=np.float64)

        # Draft transition matrix Q (3x3) - misaligned but non-degenerate
        self.Q_draft = np.array([
            [0.40, 0.40, 0.20],
            [0.30, 0.40, 0.30],
            [0.35, 0.25, 0.40],
        ], dtype=np.float64)

        # Initial distributions
        self.pi_target = np.array([0.40, 0.35, 0.25], dtype=np.float64)
        self.pi_draft = np.array([0.33, 0.33, 0.34], dtype=np.float64)

    def compute_exact_sequence_probabilities(self) -> Dict[Tuple[int, int, int], float]:
        """Compute exact theoretical joint probability P(w1, w2, w3) under target model."""
        exact_probs = {}
        for w1 in range(3):
            p1 = self.pi_target[w1]
            for w2 in range(3):
                p2 = self.P_target[w1, w2]
                for w3 in range(3):
                    p3 = self.P_target[w2, w3]
                    exact_probs[(w1, w2, w3)] = p1 * p2 * p3
        return exact_probs

    def run_simulation(
        self,
        num_trials: int = 100_000,
        negative_control: bool = False,
    ) -> Dict[str, Any]:
        """Simulate speculative sampling of length-3 sequences on the Markov toy model."""
        exact_probs = self.compute_exact_sequence_probabilities()
        sequence_keys = sorted(list(exact_probs.keys()))
        observed_counts = {seq: 0 for seq in sequence_keys}

        gen = torch.Generator().manual_seed(self.seed)

        p_t_tensor = torch.tensor(self.P_target, dtype=torch.float32)
        q_d_tensor = torch.tensor(self.Q_draft, dtype=torch.float32)
        pi_t_tensor = torch.tensor(self.pi_target, dtype=torch.float32)
        pi_d_tensor = torch.tensor(self.pi_draft, dtype=torch.float32)

        for _ in range(num_trials):
            # Step 1: Draft proposes initial symbol w1 ~ pi_draft
            w1_draft = sample_token_from_probs(pi_d_tensor, generator=gen)
            acc, res, _ = stochastic_acceptance_and_residual(
                pi_t_tensor, pi_d_tensor, w1_draft, generator=gen, negative_control=negative_control
            )
            w1 = w1_draft if acc else res

            # Step 2: Speculative round for (w2, w3) with gamma=2
            # Draft proposes w2 given w1, and w3 given w2
            q_w2_dist = q_d_tensor[w1]
            w2_draft = sample_token_from_probs(q_w2_dist, generator=gen)
            q_w3_dist = q_d_tensor[w2_draft]
            w3_draft = sample_token_from_probs(q_w3_dist, generator=gen)

            # Target verifies w2 given w1
            p_w2_dist = p_t_tensor[w1]
            acc2, res2, _ = stochastic_acceptance_and_residual(
                p_w2_dist, q_w2_dist, w2_draft, generator=gen, negative_control=negative_control
            )

            if not acc2:
                # w2 rejected -> replace with residual, discard w3_draft
                w2 = res2
                # Target generates w3 directly given w2
                w3 = sample_token_from_probs(p_t_tensor[w2], generator=gen)
            else:
                # w2 accepted -> test w3
                w2 = w2_draft
                p_w3_dist = p_t_tensor[w2]
                acc3, res3, _ = stochastic_acceptance_and_residual(
                    p_w3_dist, q_w3_dist, w3_draft, generator=gen, negative_control=negative_control
                )
                if not acc3:
                    w3 = res3
                else:
                    w3 = w3_draft

            seq = (w1, w2, w3)
            observed_counts[seq] += 1

        # Compute Pearson Chi-squared goodness-of-fit test
        obs = np.array([observed_counts[k] for k in sequence_keys], dtype=np.float64)
        exp = np.array([exact_probs[k] * num_trials for k in sequence_keys], dtype=np.float64)

        chi2_stat, p_value = stats.chisquare(f_obs=obs, f_exp=exp)

        return {
            "num_trials": num_trials,
            "negative_control": negative_control,
            "chi2_stat": float(chi2_stat),
            "p_value": float(p_value),
            "degrees_of_freedom": len(sequence_keys) - 1,
            "passed": (p_value >= 0.01) if not negative_control else (p_value < 0.01),
            "observed_counts": {str(k): int(v) for k, v in observed_counts.items()},
            "expected_counts": {str(k): float(v) for k, v in zip(sequence_keys, exp)},
        }


def run_speculative_generation(
    target_model: Any,
    draft_model: Any,
    input_ids: torch.Tensor,
    max_new_tokens: int = 64,
    gamma: int = 4,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token_id: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    profile_latency: bool = False,
    ignore_eos: bool = False,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Execute Exact Speculative Sampling with full KV cache management and 4-part latency profiling.

    Returns:
        Dict with generated token ids, accepted tokens, proposal rounds, throughput, and latency decomposition.

    If ``trace`` is a list, one record per round is appended to it (proposed tokens with p(x), q(x) and
    the acceptance probability, the residual or bonus token, and the top-3 tokens of p and q at a
    rejected position). Tracing adds host syncs, so it must not be used for timing runs; it does not
    change the random stream, so tokens match an untraced run with the same generator seed.
    """
    device = input_ids.device
    B, initial_len = input_ids.shape
    assert B == 1, "Speculative decoding currently supports batch size 1"

    current_ids = input_ids.clone()

    # Pre-fill initial prompt through target and draft
    target_cache = DynamicCache()
    draft_cache = DynamicCache()

    t_start = time.perf_counter()

    # Prefill is timed separately (synchronized) so it can be reported apart from the decode rounds.
    with torch.no_grad():
        target_out = target_model(input_ids, past_key_values=target_cache, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_prefill_target = time.perf_counter() - t_start
        draft_out = draft_model(input_ids, past_key_values=draft_cache, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_prefill_draft = time.perf_counter() - t_start - t_prefill_target

    target_next_logits = target_out.logits[:, -1, :]
    draft_next_logits = draft_out.logits[:, -1, :]

    total_draft_tokens = 0
    total_accepted_tokens = 0
    total_target_passes = 1  # prompt prefill is 1 pass
    total_draft_passes = 1  # prompt prefill
    total_rounds = 0

    tau_draft_total = 0.0
    tau_verify_total = 0.0
    tau_sample_total = 0.0
    tau_rollback_total = 0.0

    total_proposed_tokens = 0  # all drafted tokens, including those after a rejection (never examined)
    # Token already appended to current_ids but not yet fed to the target. It is prepended to the
    # next verification input, so every round costs exactly ONE target forward pass.
    pending_tok: Optional[int] = None

    positional_accepts = [0] * (gamma + 1)
    positional_proposals = [0] * (gamma + 1)

    while (current_ids.shape[1] - initial_len) < max_new_tokens:
        remaining = max_new_tokens - (current_ids.shape[1] - initial_len)
        step_gamma = min(gamma, remaining)
        if step_gamma <= 0:
            break

        total_rounds += 1
        prefix_len = current_ids.shape[1]

        # ──────────────────────────────────────────────────────────────────────
        # 1. Draft Proposal Generation (Autoregressive γ steps)
        # ──────────────────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        draft_tokens: List[int] = []
        draft_probs_list: List[torch.Tensor] = []

        curr_draft_logits = draft_next_logits
        for step_idx in range(step_gamma):
            if temperature > 0:
                scaled_logits = curr_draft_logits / temperature
                q_probs = F.softmax(scaled_logits, dim=-1)
            else:
                q_probs = torch.zeros_like(curr_draft_logits).scatter_(
                    -1, curr_draft_logits.argmax(dim=-1, keepdim=True), 1.0
                )
            draft_probs_list.append(q_probs.squeeze(0))
            next_draft_tok = sample_token_from_probs(q_probs, generator=generator)
            draft_tokens.append(next_draft_tok)

            if step_idx < step_gamma - 1:
                tok_tensor = torch.tensor([[next_draft_tok]], device=device)
                total_draft_passes += 1
                with torch.no_grad():
                    d_step = draft_model(tok_tensor, past_key_values=draft_cache, use_cache=True)
                curr_draft_logits = d_step.logits[:, -1, :]

        if device.type == "cuda":
            torch.cuda.synchronize()
        tau_draft_total += time.perf_counter() - t0

        # ──────────────────────────────────────────────────────────────────────
        # 2. Target Single Verification Pass
        # ──────────────────────────────────────────────────────────────────────
        t1 = time.perf_counter()
        total_target_passes += 1
        total_proposed_tokens += step_gamma
        verify_input = ([pending_tok] if pending_tok is not None else []) + draft_tokens
        proposed_tensor = torch.tensor([verify_input], device=device)
        with torch.no_grad():
            target_step = target_model(proposed_tensor, past_key_values=target_cache, use_cache=True)

        target_all_logits = target_step.logits  # (1, len(verify_input), vocab)
        if pending_tok is not None:
            # logits[i] is p(. | prefix incl. pending, draft[:i]) -> verifies draft[i]; logits[gamma] is the bonus.
            target_verify_logits = [target_all_logits[:, idx, :] for idx in range(step_gamma)]
        else:
            # First round after prefill: draft[0] is verified by the prefill's last-position logits.
            target_verify_logits = [target_next_logits] + [target_all_logits[:, idx, :] for idx in range(step_gamma - 1)]
        target_bonus_logits = target_all_logits[:, -1, :]

        if device.type == "cuda":
            torch.cuda.synchronize()
        tau_verify_total += time.perf_counter() - t1

        # ──────────────────────────────────────────────────────────────────────
        # 3. Stochastic Acceptance & Positive Residual Sampling
        # ──────────────────────────────────────────────────────────────────────
        t2 = time.perf_counter()
        accepted_in_round: List[int] = []
        rejected = False
        rejection_idx = -1
        round_rec: Optional[Dict[str, Any]] = None
        if trace is not None:
            round_rec = {"round": total_rounds, "prefix_len": prefix_len - initial_len,
                         "proposed": [], "residual": None, "bonus": None}

        for idx, (prop_tok, q_p) in enumerate(zip(draft_tokens, draft_probs_list)):
            total_draft_tokens += 1
            positional_proposals[idx + 1] += 1

            t_logits = target_verify_logits[idx]
            if temperature > 0:
                p_p = F.softmax(t_logits / temperature, dim=-1).squeeze(0)
            else:
                p_p = torch.zeros_like(t_logits).scatter_(
                    -1, t_logits.argmax(dim=-1, keepdim=True), 1.0
                ).squeeze(0)

            acc, res_tok, _ = stochastic_acceptance_and_residual(
                p_dist=p_p,
                q_dist=q_p,
                proposed_token=prop_tok,
                generator=generator,
                negative_control=False,
            )

            if round_rec is not None:
                p_x = float(p_p[prop_tok].item()); q_x = float(q_p[prop_tok].item())
                entry = {"token": int(prop_tok), "p": p_x, "q": q_x,
                         "accept_prob": (min(1.0, p_x / q_x) if q_x > 1e-12 else (1.0 if p_x > 0 else 0.0)),
                         "accepted": bool(acc)}
                if not acc:
                    resid = torch.clamp(p_p.float() - q_p.float(), min=0.0)
                    entry["residual_mass"] = float(resid.sum().item())
                    entry["p_top3"] = [[int(i), float(v)] for v, i in zip(*torch.topk(p_p.float(), 3))]
                    entry["q_top3"] = [[int(i), float(v)] for v, i in zip(*torch.topk(q_p.float(), 3))]
                    round_rec["residual"] = {"token": int(res_tok), "p": float(p_p[res_tok].item()),
                                             "q": float(q_p[res_tok].item())}
                round_rec["proposed"].append(entry)

            if acc:
                accepted_in_round.append(prop_tok)
                positional_accepts[idx + 1] += 1
                total_accepted_tokens += 1
                if eos_token_id is not None and prop_tok == eos_token_id and not ignore_eos:
                    break
            else:
                rejected = True
                rejection_idx = idx
                accepted_in_round.append(res_tok)
                break

        # Bonus token if all step_gamma tokens accepted and not EOS
        bonus_token_sampled = False
        # Skip the bonus when it would exceed max_new_tokens.
        if not rejected and len(accepted_in_round) == step_gamma and step_gamma < remaining:
            if eos_token_id is None or accepted_in_round[-1] != eos_token_id or ignore_eos:
                if temperature > 0:
                    bonus_p = F.softmax(target_bonus_logits / temperature, dim=-1).squeeze(0)
                else:
                    bonus_p = torch.zeros_like(target_bonus_logits).scatter_(
                        -1, target_bonus_logits.argmax(dim=-1, keepdim=True), 1.0
                    ).squeeze(0)
                bonus_tok = sample_token_from_probs(bonus_p, generator=generator)
                accepted_in_round.append(bonus_tok)
                bonus_token_sampled = True
                if round_rec is not None:
                    round_rec["bonus"] = {"token": int(bonus_tok), "p": float(bonus_p[bonus_tok].item())}

        if round_rec is not None:
            round_rec["n_proposed"] = step_gamma
            round_rec["drafted"] = [int(t) for t in draft_tokens]  # incl. tokens never examined after a rejection
            round_rec["emitted"] = [int(t) for t in accepted_in_round]
            trace.append(round_rec)

        if device.type == "cuda":
            torch.cuda.synchronize()
        tau_sample_total += time.perf_counter() - t2

        # ──────────────────────────────────────────────────────────────────────
        # 4. KV Cache Rollback / Advancement
        # ──────────────────────────────────────────────────────────────────────
        t3 = time.perf_counter()
        # New valid total length
        new_total_len = prefix_len + len(accepted_in_round)

        # Append accepted tokens to sequence
        accepted_tensor = torch.tensor([accepted_in_round], device=device)
        current_ids = torch.cat([current_ids, accepted_tensor], dim=1)

        # Roll back the target cache to the valid prefix: everything in current_ids before this
        # round (prefix_len, which includes the previous pending token) plus the ACCEPTED draft
        # tokens. A residual or bonus token was never fed to the target in this round; it becomes
        # the pending token and is verified-in at the start of the next round.
        n_accepted_draft = len(accepted_in_round) - (1 if (rejected or bonus_token_sampled) else 0)
        target_cache.crop(prefix_len + n_accepted_draft)
        if rejected or bonus_token_sampled:
            pending_tok = accepted_in_round[-1]
        else:
            # All accepted, no bonus (length cap or EOS): the next distribution is the last logits.
            pending_tok = None
            target_next_logits = target_bonus_logits

        # Align draft cache: crop to prefix_len, then step through any accepted tokens not yet in draft cache
        # The draft cache holds prefix + draft[:step_gamma-1]; keep the accepted draft tokens it
        # already has and feed only the remainder (last accepted draft token and/or residual/bonus).
        keep = min(n_accepted_draft, step_gamma - 1)
        draft_cache.crop(prefix_len + keep)
        to_feed = accepted_in_round[keep:]
        if len(to_feed) > 0:
            total_draft_passes += 1
            with torch.no_grad():
                d_align = draft_model(torch.tensor([to_feed], device=device), past_key_values=draft_cache, use_cache=True)
            draft_next_logits = d_align.logits[:, -1, :]

        if device.type == "cuda":
            torch.cuda.synchronize()
        tau_rollback_total += time.perf_counter() - t3

        # Check EOS termination
        if eos_token_id is not None and not ignore_eos:
            if eos_token_id in accepted_in_round:
                break

    total_time = time.perf_counter() - t_start
    output_tokens = current_ids.shape[1] - initial_len
    tokens_per_sec = output_tokens / total_time if total_time > 0 else 0.0

    return {
        "output_ids": current_ids[0].tolist(),
        "output_tokens": output_tokens,
        "total_draft_tokens": total_draft_tokens,  # examined proposals
        "total_proposed_tokens": total_proposed_tokens,
        "accepted_over_examined": (total_accepted_tokens / total_draft_tokens) if total_draft_tokens > 0 else 0.0,
        "accepted_over_proposed": (total_accepted_tokens / total_proposed_tokens) if total_proposed_tokens > 0 else 0.0,
        "target_cache_excludes_pending_token": pending_tok is not None,
        "total_accepted_tokens": total_accepted_tokens,
        "total_target_passes": total_target_passes,
        "total_draft_passes": total_draft_passes,
        "final_seq_len": int(current_ids.shape[1]),
        "target_cache_len": int(target_cache.get_seq_length()),
        "draft_cache_len": int(draft_cache.get_seq_length()),
        "total_rounds": total_rounds,
        "acceptance_rate": (total_accepted_tokens / total_draft_tokens) if total_draft_tokens > 0 else 0.0,
        "mean_accepted_prefix": (total_accepted_tokens / total_rounds) if total_rounds > 0 else 0.0,
        "target_passes_per_token": (total_target_passes / output_tokens) if output_tokens > 0 else 0.0,
        "total_time_sec": total_time,
        "tokens_per_sec": tokens_per_sec,
        "latency_decomposition": {
            "tau_draft_ms": tau_draft_total * 1000.0,
            "tau_verify_ms": tau_verify_total * 1000.0,
            "tau_sample_ms": tau_sample_total * 1000.0,
            "tau_rollback_ms": tau_rollback_total * 1000.0,
            "prefill_target_ms": t_prefill_target * 1000.0,
            "prefill_draft_ms": t_prefill_draft * 1000.0,
            # Wall time not covered by prefill or the four synchronized round phases
            # (loop control, EOS checks, Python bookkeeping between timers).
            "host_overhead_ms": (total_time - t_prefill_target - t_prefill_draft - tau_draft_total
                                 - tau_verify_total - tau_sample_total - tau_rollback_total) * 1000.0,
            "total_ms": total_time * 1000.0,
        },
        "positional_stats": {
            "proposals": positional_proposals,
            "accepts": positional_accepts,
        },
    }
