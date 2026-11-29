"""task3/eval_prefixes.py — Distributional alignment evaluation across common prefix banks.

Evaluates Forward KL, Reverse KL, Total Variation (TV), Expected 1-Token Acceptance (1-TV),
and Greedy Next-Token Agreement across 4 prefix banks and stratified domains/positions.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from task3.config import POSITION_BINS, Task3Paths


def compute_distributional_metrics(
    p_logits: torch.Tensor,
    q_logits: torch.Tensor,
    temperature: float = 1.0,
) -> Dict[str, float]:
    """Compute Forward KL, Reverse KL, TV, Expected Acceptance (1-TV), and Greedy Agreement.

    Args:
        p_logits: Target model logits (V,)
        q_logits: Draft model logits (V,)
        temperature: Temperature scaling factor

    Returns:
        Dict with forward_kl, reverse_kl, tv, expected_acc, greedy_match
    """
    p_log = F.log_softmax(p_logits / temperature, dim=-1)
    p_prob = F.softmax(p_logits / temperature, dim=-1)

    q_log = F.log_softmax(q_logits / temperature, dim=-1)
    q_prob = F.softmax(q_logits / temperature, dim=-1)

    # 1. Forward KL: D_KL(p || q) = sum p * (log p - log q)
    fwd_kl = torch.sum(p_prob * (p_log - q_log)).item()

    # 2. Reverse KL: D_KL(q || p) = sum q * (log q - log p)
    rev_kl = torch.sum(q_prob * (q_log - p_log)).item()

    # 3. Total Variation: 0.5 * sum |p - q|
    tv = 0.5 * torch.sum(torch.abs(p_prob - q_prob)).item()

    # 4. Expected Acceptance: 1 - TV = sum min(p, q)
    expected_acc = 1.0 - tv

    # 5. Greedy next-token agreement
    greedy_match = float(torch.argmax(p_logits).item() == torch.argmax(q_logits).item())

    # 6. Target predictive entropy
    entropy = -torch.sum(p_prob * p_log).item()

    return {
        "forward_kl": float(fwd_kl),
        "reverse_kl": float(rev_kl),
        "tv": float(tv),
        "expected_acc": float(expected_acc),
        "greedy_match": greedy_match,
        "target_entropy": float(entropy),
    }


BANK_POSITION_PLAN = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]  # staff setup_data.py plan
PURE_SAMPLING = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0)


def _select_positions(seq_len: int, prompt_id: str, bank: str) -> List[int]:
    """Exactly the staff `scripts/setup_data.py --prefix-banks` position rule: up to 32 positions in
    1-64 (8 + 8 + 16) and 16 long positions in 65-192, sampled with a string-seeded RNG."""
    import random
    rng = random.Random(f"PA4-banks-v1:6304:{prompt_id}:{bank}")
    positions: List[int] = []
    for lo, hi, n in BANK_POSITION_PLAN:
        cands = list(range(lo, min(hi, seq_len) + 1))
        positions.extend(sorted(rng.sample(cands, min(n, len(cands)))))
    return positions


def _chat_ids(tokenizer, prompt: str, device: str) -> torch.Tensor:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(device)


def _entries_from_sequence(item, bank, prompt_ids, seq, generation_seed, producer):
    return [{
        "prompt_id": item["id"], "domain": item["domain"], "split": item.get("split", "standard"),
        "bank": bank, "position": pos, "prompt": item["prompt"], "prompt_ids": prompt_ids,
        "response_prefix_token_ids": seq[: pos - 1], "source_length": len(seq),
        "source_generation_seed": generation_seed, "producing_checkpoint": producer,
    } for pos in _select_positions(len(seq), item["id"], bank)]


@torch.inference_mode()
def generate_policy_bank(model, tokenizer, prompts, bank: str, seed_offset: int, producer: str,
                         device: str = "cuda") -> List[Dict[str, Any]]:
    """Sample one 192-token response per prompt from `model` (pure temperature-1 sampling)."""
    model.eval()
    out: List[Dict[str, Any]] = []
    for j, item in enumerate(prompts):
        ids = _chat_ids(tokenizer, item["prompt"], device)
        g_seed = 6304 + 10007 * j + seed_offset
        torch.manual_seed(g_seed)  # HF generate() takes no generator; seed the global RNG per prompt
        seq = model.generate(ids, max_new_tokens=192, pad_token_id=tokenizer.eos_token_id, **PURE_SAMPLING)[0, ids.shape[1]:].tolist()
        out.extend(_entries_from_sequence(item, bank, ids[0].tolist(), seq, g_seed, producer))
        if (j + 1) % 20 == 0:
            print(f"  [Prefix Banks] {bank}: {j + 1}/{len(prompts)} prompts", flush=True)
    return out


@torch.inference_mode()
def generate_speculative_bank(target_model, draft_model, tokenizer, prompts, gamma: int = 4,
                              device: str = "cuda") -> List[Dict[str, Any]]:
    """Bank (iii): prefixes emitted by the student-written EXACT speculative sampler (original
    draft, gamma=4). Under a correct sampler these follow the target's prefix law (bank i)."""
    from task3.sampler import run_speculative_generation
    out: List[Dict[str, Any]] = []
    for j, item in enumerate(prompts):
        ids = _chat_ids(tokenizer, item["prompt"], device)
        g_seed = 6304 + 10007 * j + 777
        gen = torch.Generator(device=device).manual_seed(g_seed)
        res = run_speculative_generation(
            target_model=target_model, draft_model=draft_model, input_ids=ids, max_new_tokens=192,
            gamma=gamma, temperature=1.0, top_p=1.0, eos_token_id=tokenizer.eos_token_id, generator=gen,
        )
        seq = res["output_ids"][ids.shape[1]:]
        out.extend(_entries_from_sequence(item, "speculative_original_g4", ids[0].tolist(), seq, g_seed,
                                          "original_draft+target (exact speculative, gamma=4)"))
        if (j + 1) % 20 == 0:
            print(f"  [Prefix Banks] speculative: {j + 1}/{len(prompts)} prompts", flush=True)
    return out


def load_or_materialize_prefix_banks(
    teacher_model: Any,
    draft_model: Any,
    tokenizer: Any,
    paths: Task3Paths,
    device: str = "cuda",
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Banks (i) teacher and (ii) original draft. Loads the supplied staff file if present;
    otherwise regenerates it with the identical staff procedure (seeds, positions, top_k=0)."""
    bank_path = paths.prefix_banks_path
    persisted = paths.checkpoint_dir / ("prefix_banks_regenerated_smoke.jsonl.gz" if limit is not None
                                        else "prefix_banks_regenerated.jsonl.gz")
    if not bank_path.exists() and persisted.exists():
        bank_path = persisted  # reuse a bank regenerated by an earlier (resumed) run
    if bank_path.exists():
        print(f"[Prefix Banks] Loading frozen prefix banks from {bank_path}...")
        opener = gzip.open if str(bank_path).endswith(".gz") else open
        with opener(bank_path, "rt", encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]
        return items[:limit] if limit is not None else items

    print("[Prefix Banks] Supplied bank file absent; regenerating with the staff procedure...")
    from task3.eval_speculative import load_held_out_test_prompts
    test_prompts = load_held_out_test_prompts(paths)
    if limit is not None:
        test_prompts = test_prompts[:limit]
    bank_entries = generate_policy_bank(teacher_model, tokenizer, test_prompts, "teacher", 0, "target (frozen)", device)
    bank_entries += generate_policy_bank(draft_model, tokenizer, test_prompts, "original_draft", 123,
                                         "original 0.5B draft (frozen)", device)
    # Persist on the Modal volume (the repo data dir inside the container is ephemeral). Never
    # write a smoke-limited bank to the locked path.
    persisted.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(persisted, "wt", encoding="utf-8") as f:
        for entry in bank_entries:
            f.write(json.dumps(entry) + "\n")
    print(f"[Prefix Banks] ✓ Saved {len(bank_entries)} prefix bank entries to {persisted}.")
    return bank_entries


def compute_distributional_metrics_batch(p_logits: torch.Tensor, q_logits: torch.Tensor) -> List[Dict[str, float]]:
    """Row-wise FP32 version of compute_distributional_metrics for (N, V) logits."""
    p_log, q_log = F.log_softmax(p_logits, -1), F.log_softmax(q_logits, -1)
    p, q = p_log.exp(), q_log.exp()
    fwd = (p * (p_log - q_log)).sum(-1)
    rev = (q * (q_log - p_log)).sum(-1)
    tv = 0.5 * (p - q).abs().sum(-1)
    greedy = (p_logits.argmax(-1) == q_logits.argmax(-1)).float()
    ent = -(p * p_log).sum(-1)
    return [{"forward_kl": float(a), "reverse_kl": float(b), "tv": float(c), "expected_acc": float(1 - c),
             "greedy_match": float(d), "target_entropy": float(e)}
            for a, b, c, d, e in zip(fwd.tolist(), rev.tolist(), tv.tolist(), greedy.tolist(), ent.tolist())]


def evaluate_prefix_bank_distribution(
    teacher_model: Any,
    draft_models_dict: Dict[str, Any],
    prefix_entries: List[Dict[str, Any]],
    device: str = "cuda",
    smoke_test: bool = False,
    tokenizer: Any = None,
) -> Dict[str, Any]:
    """Evaluate all draft models across prefix bank items and stratify by domain and position bins."""
    print("\n" + "=" * 80)
    print("STEP 5: EVALUATING DISTRIBUTIONAL ALIGNMENT ON COMMON PREFIX BANKS")
    print(f"Total Prefixes: {len(prefix_entries)} across {len(draft_models_dict)} draft variants")
    print("=" * 80)

    teacher_model.eval()
    for m in draft_models_dict.values():
        m.eval()

    results_by_model: Dict[str, List[Dict[str, Any]]] = {m_name: [] for m_name in draft_models_dict.keys()}

    entries = prefix_entries[:20] if smoke_test else prefix_entries

    # Group entries that share one generated sequence (same bank + prompt): every position's
    # prefix is a prefix of the longest one, so ONE causal forward pass over prompt + longest
    # prefix yields the next-token distribution at every saved position.
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for e in entries:
        groups.setdefault((e.get("bank", "teacher"), e["prompt_id"]), []).append(e)

    for g_idx, ((bank, _pid), group) in enumerate(groups.items()):
        longest = max(group, key=lambda e: e["position"])
        prompt_ids = longest.get("prompt_ids")
        if prompt_ids is None:
            if tokenizer is None:
                raise ValueError("Bank entries without prompt_ids need a tokenizer")
            prompt_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": longest["prompt"]}], tokenize=True, add_generation_prompt=True)
        full_ids = torch.tensor([list(prompt_ids) + list(longest["response_prefix_token_ids"])], device=device)
        # Distribution for response position `pos` (1-indexed) conditions on pos-1 response tokens.
        idx = torch.tensor([len(prompt_ids) - 1 + (e["position"] - 1) for e in group], device=device)
        for e in group:  # sanity: every entry's prefix must be a prefix of the longest one
            assert longest["response_prefix_token_ids"][: e["position"] - 1] == e["response_prefix_token_ids"]

        with torch.inference_mode():
            t_rows = teacher_model(full_ids).logits[0].index_select(0, idx).float()
            for model_name, draft_m in draft_models_dict.items():
                d_rows = draft_m(full_ids).logits[0].index_select(0, idx).float()
                batch = compute_distributional_metrics_batch(t_rows, d_rows)
                for e, m in zip(group, batch):
                    pos = e["position"]
                    pos_bin_label = next((lab for lo, hi, lab in POSITION_BINS if lo <= pos <= hi), "unknown")
                    m.update({"prompt_id": e["prompt_id"], "domain": e["domain"],
                              "split": e.get("split", "standard"), "bank": bank, "position": pos,
                              "pos_bin": pos_bin_label})
                    results_by_model[model_name].append(m)

        if (g_idx + 1) % 50 == 0 or (g_idx + 1) == len(groups):
            print(f"  [Prefix Bank Eval] {g_idx + 1}/{len(groups)} sequences ({len(entries)} prefixes)", flush=True)

    # Aggregate summaries
    summary: Dict[str, Any] = {}
    for model_name, rows in results_by_model.items():
        if not rows:
            continue
        summary[model_name] = {
            "overall": {
                "mean_forward_kl": float(np.mean([r["forward_kl"] for r in rows])),
                "mean_reverse_kl": float(np.mean([r["reverse_kl"] for r in rows])),
                "mean_tv": float(np.mean([r["tv"] for r in rows])),
                "mean_expected_acc": float(np.mean([r["expected_acc"] for r in rows])),
                "greedy_agreement": float(np.mean([r["greedy_match"] for r in rows])),
                "count": len(rows),
            },
            "by_domain": {},
            "by_position_bin": {},
            "by_bank": {},
        }

        # Stratify by domain (math vs familiar vs shifted)
        domains = set((r["domain"], r.get("split", "standard")) for r in rows)
        for d, s in domains:
            label = f"{d}_{s}" if s in ("familiar", "shifted") else d
            sub = [r for r in rows if r["domain"] == d and r.get("split") == s]
            if sub:
                summary[model_name]["by_domain"][label] = {
                    "forward_kl": float(np.mean([r["forward_kl"] for r in sub])),
                    "reverse_kl": float(np.mean([r["reverse_kl"] for r in sub])),
                    "tv": float(np.mean([r["tv"] for r in sub])),
                    "expected_acc": float(np.mean([r["expected_acc"] for r in sub])),
                    "greedy_agreement": float(np.mean([r["greedy_match"] for r in sub])),
                    "count": len(sub),
                }

        # Stratify by position bin
        for _, _, p_label in POSITION_BINS:
            sub = [r for r in rows if r["pos_bin"] == p_label]
            if sub:
                summary[model_name]["by_position_bin"][p_label] = {
                    "forward_kl": float(np.mean([r["forward_kl"] for r in sub])),
                    "reverse_kl": float(np.mean([r["reverse_kl"] for r in sub])),
                    "tv": float(np.mean([r["tv"] for r in sub])),
                    "expected_acc": float(np.mean([r["expected_acc"] for r in sub])),
                    "count": len(sub),
                }

        # Stratify by bank (teacher vs original_draft vs speculative vs own)
        banks = set(r["bank"] for r in rows)
        for b in banks:
            sub = [r for r in rows if r["bank"] == b]
            if sub:
                def _agg(rows_):
                    return {k: float(np.mean([r[k] for r in rows_])) for k in
                            ("forward_kl", "reverse_kl", "tv", "expected_acc", "greedy_match")} | {"count": len(rows_)}
                summary[model_name]["by_bank"][b] = _agg(sub)
                # bank x domain/split x position-bin breakdown (short vs long positions)
                cells = {}
                for r in sub:
                    dom = f"{r['domain']}_{r['split']}" if r["split"] in ("familiar", "shifted") else r["domain"]
                    cells.setdefault(f"{dom}|{r['pos_bin']}", []).append(r)
                summary[model_name]["by_bank"][b]["by_domain_position"] = {k: _agg(v) for k, v in sorted(cells.items())}

    # Distributional consistency control: exact speculative prefixes (iii) should follow the
    # target prefix law (i). Compare per-prompt means of target entropy and of the original
    # draft's expected acceptance between the two banks (paired by prompt), with bootstrap CIs.
    consistency = {}
    ref_rows = results_by_model.get("original_draft", [])
    if any(r["bank"] == "speculative_original_g4" for r in ref_rows):
        rng = np.random.default_rng(6304)
        for metric in ("target_entropy", "expected_acc"):
            per = {}
            for r in ref_rows:
                if r["bank"] in ("teacher", "speculative_original_g4"):
                    per.setdefault(r["prompt_id"], {}).setdefault(r["bank"], []).append(r[metric])
            diffs = np.array([np.mean(v["speculative_original_g4"]) - np.mean(v["teacher"])
                              for v in per.values() if "teacher" in v and "speculative_original_g4" in v])
            boots = [rng.choice(diffs, diffs.size).mean() for _ in range(2000)] if diffs.size else [0.0]
            consistency[metric] = {"mean_diff_speculative_minus_teacher": float(diffs.mean()) if diffs.size else None,
                                   "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                   "prompts": int(diffs.size)}
        consistency["interpretation"] = ("independent samples of the same law: CIs should cover 0; a systematic "
                                         "gap would indicate a sampler or evaluation bug")

    return {"summary": summary, "distributional_consistency": consistency, "per_prefix_results": results_by_model}
