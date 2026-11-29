"""tests/test_task3_adapter.py — Unit test for LoRALinear and weight merging."""

import torch
import torch.nn as nn
from task3.adapter_utils import LoRALinear

def test_lora_linear_forward_and_merge():
    # Linear projection: in=64, out=128
    base = nn.Linear(64, 128, bias=False)
    lora = LoRALinear(base, r=8, alpha=16, dropout=0.0)

    # Standard LoRA initialization: A ~ normal(0, 0.02), B = 0 (or small normal)
    torch.nn.init.normal_(lora.lora_A, std=0.02)
    torch.nn.init.normal_(lora.lora_B, std=0.02)

    x = torch.randn(2, 10, 64)

    # Forward before merge
    out_unmerged = lora(x)

    # Merge
    lora.merge()
    assert lora.merged is True
    out_merged = lora(x)

    diff = torch.max(torch.abs(out_unmerged - out_merged)).item()
    print(f"Max logit diff between unmerged and merged: {diff:.2e}")
    assert diff < 1e-4

    # Unmerge
    lora.unmerge()
    assert lora.merged is False
    out_restored = lora(x)
    diff_restored = torch.max(torch.abs(out_unmerged - out_restored)).item()
    assert diff_restored < 1e-5
