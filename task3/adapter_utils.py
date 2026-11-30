"""task3/adapter_utils.py — Native LoRA adapters and zero-overhead model merging.

Implements rank-r parameter-efficient low-rank adaptation for linear projections:
    h = W_0 x + (alpha / r) * B A x
with frozen FP16 backbone weights, FP32 adapter parameters, and exact weight merging.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from task3.config import LORA_R, LORA_ALPHA, LORA_DROPOUT, LORA_TARGET_MODULES


class LoRALinear(nn.Module):
    """Wraps an existing nn.Linear projection with trainable LoRA adapter matrices."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = LORA_R,
        alpha: float = LORA_ALPHA,
        dropout: float = LORA_DROPOUT,
    ):
        super().__init__()
        self.base_linear = base_linear
        # Freeze base linear layer
        self.base_linear.weight.requires_grad = False
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad = False

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        # LoRA matrices: A ~ N(0, 1/r), B = 0
        # Stored in FP32 for numerical stability during distillation
        dev = base_linear.weight.device  # create adapters next to the frozen weight (resume path never calls .to())
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        base_out = self.base_linear(x)
        if self.merged or self.r == 0:
            return base_out

        # Adapter branch in float32 / autocast
        x_drop = self.dropout(x.float())
        lora_out = (x_drop @ self.lora_A.t()) @ self.lora_B.t() * self.scaling
        return base_out + lora_out.to(orig_dtype)

    def merge(self) -> None:
        """Merge LoRA weight delta into base linear layer."""
        if self.merged:
            return
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        w = self.base_linear.weight.data
        # Add in FP32 and round once to the storage dtype (avoids a second FP16 rounding of the sum).
        w.copy_((w.float() + delta_w.to(w.device)).to(w.dtype))
        self.merged = True

    def unmerge(self) -> None:
        """Subtract LoRA weight delta to restore original weights."""
        if not self.merged:
            return
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        w = self.base_linear.weight.data
        w.copy_((w.float() - delta_w.to(w.device)).to(w.dtype))
        self.merged = False


def apply_lora_to_model(
    model: nn.Module,
    r: int = LORA_R,
    alpha: float = LORA_ALPHA,
    dropout: float = LORA_DROPOUT,
    target_modules: Tuple[str, ...] = tuple(LORA_TARGET_MODULES),
) -> Tuple[nn.Module, Dict[str, LoRALinear]]:
    """Recursively replaces targeted linear projections with LoRALinear modules.

    Args:
        model: HuggingFace model (Qwen2.5-0.5B-Instruct)
        r: LoRA rank
        alpha: Scaling parameter
        dropout: Dropout probability
        target_modules: Module names to adapt (q_proj, k_proj, v_proj, o_proj)

    Returns:
        (adapted_model, lora_module_dict)
    """
    lora_modules: Dict[str, LoRALinear] = {}

    # Freeze the ENTIRE backbone (embeddings, norms, MLPs, lm_head, attention weights); only the
    # LoRA A/B matrices created below are trainable (PA4: frozen backbone, FP32 adapters).
    for p in model.parameters():
        p.requires_grad_(False)

    for name, module in model.named_modules():
        for target_name in target_modules:
            if hasattr(module, target_name):
                submodule = getattr(module, target_name)
                if isinstance(submodule, nn.Linear) and not isinstance(submodule, LoRALinear):
                    wrapped = LoRALinear(submodule, r=r, alpha=alpha, dropout=dropout)
                    setattr(module, target_name, wrapped)
                    full_name = f"{name}.{target_name}" if name else target_name
                    lora_modules[full_name] = wrapped

    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(("lora_A" in n or "lora_B" in n) for n in trainable), trainable[:5]
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
    return model, lora_modules


def merge_lora_into_model(model: nn.Module) -> None:
    """Merge all active LoRA weights in the model in-place."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()


def unmerge_lora_from_model(model: nn.Module) -> None:
    """Unmerge all active LoRA weights in the model in-place."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()


def extract_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract only the trainable LoRA parameters for compact serialization."""
    state_dict = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            state_dict[f"{name}.lora_A"] = module.lora_A.data.cpu()
            state_dict[f"{name}.lora_B"] = module.lora_B.data.cpu()
    return state_dict


def load_lora_state_dict(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    """Load LoRA weights into existing LoRALinear modules."""
    loaded, total = 0, 0
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            total += 1
            key_a = f"{name}.lora_A"
            key_b = f"{name}.lora_B"
            if key_a in state_dict and key_b in state_dict:
                module.lora_A.data.copy_(state_dict[key_a].to(module.lora_A.device))
                module.lora_B.data.copy_(state_dict[key_b].to(module.lora_B.device))
                loaded += 1
    # A silent partial load would evaluate (part of) the ORIGINAL draft under a distilled name.
    assert total > 0 and loaded == total, f"LoRA load mismatch: {loaded}/{total} modules matched the checkpoint"


def verify_logit_discrepancy(
    unmerged_model: nn.Module,
    merged_model: nn.Module,
    sample_input_ids: torch.Tensor,
) -> float:
    """Compute max absolute logit discrepancy between unmerged and merged model paths."""
    unmerged_model.eval()
    merged_model.eval()
    with torch.no_grad():
        out_unmerged = unmerged_model(sample_input_ids).logits
        out_merged = merged_model(sample_input_ids).logits
        max_diff = torch.max(torch.abs(out_unmerged - out_merged)).item()
    return float(max_diff)
