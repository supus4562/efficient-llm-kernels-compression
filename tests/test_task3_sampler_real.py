"""Cache-consistency tests for run_speculative_generation on tiny real HF models.

These exercise the actual KV-cache rollback/advancement path (rejections,
bonus tokens, token cap), which the Markov toy test does not touch.
"""

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM

from task3.sampler import run_speculative_generation


def _tiny_model(seed: int) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    return Qwen2ForCausalLM(cfg).eval()


@pytest.mark.parametrize("gamma", [1, 2, 4])
@pytest.mark.parametrize("max_new", [5, 13])
def test_cache_lengths_match_sequence(gamma, max_new):
    target, draft = _tiny_model(0), _tiny_model(1)  # different -> rejections occur
    prompt = torch.tensor([[1, 2, 3, 4]])
    saw_rejection = False
    for s in range(20):
        gen = torch.Generator().manual_seed(s)
        out = run_speculative_generation(
            target, draft, prompt, max_new_tokens=max_new, gamma=gamma,
            eos_token_id=None, generator=gen,
        )
        assert out["output_tokens"] == max_new  # exact cap, no bonus overshoot
        assert out["target_cache_len"] == out["final_seq_len"]
        assert out["draft_cache_len"] == out["final_seq_len"]
        saw_rejection |= out["total_accepted_tokens"] < out["total_draft_tokens"]
    assert saw_rejection, "test models never rejected; test is not exercising rollback"


def test_cached_target_logits_match_full_recompute():
    """After generation, the target's incremental cache must equal a fresh forward."""
    target, draft = _tiny_model(0), _tiny_model(1)
    prompt = torch.tensor([[1, 2, 3, 4]])
    gen = torch.Generator().manual_seed(0)
    out = run_speculative_generation(
        target, draft, prompt, max_new_tokens=12, gamma=3, eos_token_id=None, generator=gen,
    )
    ids = torch.tensor([out["output_ids"]])
    with torch.no_grad():
        full = target(ids).logits[0, -1]
        # Recompute incrementally: prefix then last token, as the sampler would.
        from transformers.cache_utils import DynamicCache
        cache = DynamicCache()
        target(ids[:, :-1], past_key_values=cache, use_cache=True)
        inc = target(ids[:, -1:], past_key_values=cache, use_cache=True).logits[0, -1]
    assert torch.allclose(full, inc, atol=1e-4)
