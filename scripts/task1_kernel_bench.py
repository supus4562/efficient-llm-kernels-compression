"""scripts/task1_kernel_bench.py — Measured sparse/low-bit KERNEL execution for selected Task 1 conditions.

Everything in runs/task1_results/all_results.json executes as dense FP16. This script re-measures a few
conditions with real off-the-shelf kernels where they exist on the GPU (A10G, Ampere):

  P_structured_2_4  FP16 2:4 semi-structured sparse GEMM (torch.sparse.to_sparse_semi_structured;
                    cuSPARSELt if available, otherwise CUTLASS)
  Q1_uniform_int4   torchao INT4 weight-only GEMM (tinygemm, group 128, asymmetric; BF16 activations)
  Q2_awq_int4       same INT4 kernel on W*diag(s), with x*diag(1/s) applied before it (unfolded AWQ scales)

Dense FP16 and dense BF16 baselines are re-measured in the same process for a paired comparison.
No kernel exists here for unstructured sparsity (P1/P2/P3), INT3, or Q3's mixed {2,3,4,8} bits.

Compressed weights are rebuilt with the repo's own pruner/quantizer (the run saved only maps), then
converted. Each converted model is checked against its fake-quant/dense-zero reference on the first
WikiText windows (NLL difference) so the speed numbers are for the same function.

Writes runs/task1_results/measured_kernels.json (new file, every field labelled measured_kernel_*).
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from task1.calibration import collect_calibration_statistics, load_c4_calibration_tokens
from task1.config import Task1Config
from task1.evaluate import benchmark_model_latency_and_vram, evaluate_perplexity
from task1.pruners import get_eligible_linear_modules, prune_structured_2_4
from task1.quantizers import quantize_uniform_q1, quantize_weight_asymmetric

CHECK_TOKENS = 8_000  # WikiText tokens for the numerical-agreement check


class AWQInt4Linear(nn.Module):
    """y = Linear_int4(x * inv_s) where the int4 weight quantizes W*diag(s) (AWQ scales not folded)."""

    def __init__(self, linear: nn.Linear, inv_s: torch.Tensor):
        super().__init__()
        self.linear = linear
        self.register_buffer("inv_s", inv_s.to(linear.weight.dtype))

    def forward(self, x):
        return self.linear(x * self.inv_s)


def awq_scaled_weight(w, x, act_mean, bits, group_size, alphas):
    """Same grid search as task1.quantizers.awq_quantize_layer; returns (s, Q(W diag(s)) dequantized)."""
    act_mean = torch.clamp(act_mean.to(w.device).float(), min=1e-6)
    x = x.to(w.device).float()
    y = x @ w.float().t()
    best = (None, None, float("inf"))
    for a in alphas:
        s = torch.ones_like(act_mean) if a == 0.0 else act_mean ** a / torch.mean(act_mean ** a)
        w_hat_s, _, _ = quantize_weight_asymmetric(w.float() * s.unsqueeze(0), bits, group_size)
        err = float(((y - x @ (w_hat_s / s.unsqueeze(0)).t()) ** 2).sum())
        if err < best[2]:
            best = (s, w_hat_s, err)
    return best[0], best[1]


def int4_quantize_(model, filter_fn, group_size):
    from torchao.quantization import quantize_
    try:
        from torchao.quantization import Int4WeightOnlyConfig
        cfg = Int4WeightOnlyConfig(group_size=group_size)
    except ImportError:
        from torchao.quantization import int4_weight_only
        cfg = int4_weight_only(group_size=group_size)
    quantize_(model, cfg, filter_fn=filter_fn)


def gpu_weight_bytes(model) -> int:
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated()


def linear_microbench(module, in_features, dtype, m, reps=100):
    x = torch.randn(m, in_features, device="cuda", dtype=dtype)
    with torch.inference_mode():
        for _ in range(20):
            module(x)
        torch.cuda.synchronize()
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(reps):
            module(x)
        en.record()
        torch.cuda.synchronize()
    return st.elapsed_time(en) / reps  # ms


def run(config: Task1Config, calib_stats_path: Path, out_path: Path | None = None) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM

    torch.manual_seed(config.seed)
    data_dir = config.base_data_dir
    wiki = data_dir / "public_locked/wikitext2_test_windows_locked.jsonl.gz"
    if calib_stats_path.exists():
        stats = torch.load(calib_stats_path, map_location="cpu", weights_only=False).to_host()
        stats_source = str(calib_stats_path)
    else:
        stats = None
        stats_source = "recomputed"
    G = config.quant_group_size
    probe = "model.layers.13.mlp.down_proj"  # microbenchmark layer (8960 -> 1536), and gate_proj below
    probe2 = "model.layers.13.mlp.gate_proj"

    def load(dtype):
        nonlocal stats
        m = AutoModelForCausalLM.from_pretrained(config.model_name_or_path, torch_dtype=dtype, device_map="cuda").eval()
        if stats is None:
            toks = load_c4_calibration_tokens(data_dir / "public_locked/c4_calibration_locked.jsonl.gz",
                                              config.calibration_seq_count, config.calibration_seq_len)
            stats = collect_calibration_statistics(m, toks, config.eligible_projections, device="cuda").to_host()
        return m

    def cleanup(*objs):
        for o in objs:
            del o
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def measure(model, label, ref_nll=None):
        torch.cuda.reset_peak_memory_stats()
        resident = gpu_weight_bytes(model)
        ppl = evaluate_perplexity(model, wiki, target_scored_tokens=CHECK_TOKENS)
        bench = benchmark_model_latency_and_vram(model, repetitions=5)
        mods = dict(model.named_modules())
        micro = {}
        for name in (probe, probe2):
            mod = mods[name]
            in_f = 8960 if name.endswith("down_proj") else 1536
            dt = next(model.parameters()).dtype
            micro[name.split(".")[-1]] = {f"m{m}_ms": linear_microbench(mod, in_f, dt, m) for m in (1, 16, 2048)}
        r = {
            "measured_kernel_label": label,
            "measured_kernel_resident_bytes_after_load": resident,
            "measured_kernel_prefill_512_s": bench["prefill_512"],
            "measured_kernel_prefill_2048_s": bench["prefill_2048"],
            "measured_kernel_decode_64_s": bench["decode_64_tokens"],
            "measured_kernel_peak_vram_mb": bench["peak_vram_mb"],
            "measured_kernel_timing_repetitions": bench["timing_repetitions"],
            "measured_kernel_linear_microbench_ms": micro,
            "check_wikitext_nll_first_tokens": ppl["mean_nll"],
            "check_scored_tokens": ppl["scored_tokens"],
        }
        if ref_nll is not None:
            r["check_nll_minus_reference"] = ppl["mean_nll"] - ref_nll
        print(f"[kernels] {label}: {json.dumps({k: v for k, v in r.items() if k != 'measured_kernel_linear_microbench_ms'})}")
        return r

    out: Dict[str, Any] = {
        "note": ("Measured with real sparse/low-bit kernels; separate from all_results.json (dense FP16 execution). "
                 "INT4 rows use BF16 activations because torchao's tinygemm INT4 kernel requires BF16; compare them "
                 "with dense_bf16. 2:4 rows use FP16; compare with dense_fp16. Latency protocol identical to "
                 "task1/evaluate.benchmark_model_latency_and_vram (2 warmups, 5 reps, batch 1, eager HF). "
                 "check_* fields compare WikiText NLL on the first ~8k tokens with the same condition executed densely."),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "calibration_stats": stats_source,
        "conditions": {},
    }
    try:
        import torchao
        out["torchao_version"] = torchao.__version__
    except Exception as e:  # noqa: BLE001
        out["torchao_version"] = f"unavailable: {e}"

    # ── FP16: dense baseline, 2:4 dense-zeros reference, 2:4 sparse kernel ──────────
    m = load(torch.float16)
    out["conditions"]["dense_fp16"] = measure(m, "dense FP16 (no compression)")
    prune_structured_2_4(m, stats, config.eligible_projections)
    ref = measure(m, "2:4 mask executed dense FP16 (reference)")
    out["conditions"]["P_structured_2_4_dense_reference"] = ref
    try:
        from torch.sparse import SparseSemiStructuredTensor, to_sparse_semi_structured
        backend = "cutlass"
        try:
            SparseSemiStructuredTensor._FORCE_CUTLASS = False
            if torch.backends.cusparselt.is_available():
                backend = "cusparselt"
            else:
                SparseSemiStructuredTensor._FORCE_CUTLASS = True
        except Exception:  # noqa: BLE001
            SparseSemiStructuredTensor._FORCE_CUTLASS = True
        roundtrip_ok = True
        for name, lin in get_eligible_linear_modules(m, config.eligible_projections).items():
            sp = to_sparse_semi_structured(lin.weight.data)
            roundtrip_ok &= bool(torch.equal(sp.to_dense(), lin.weight.data))
            lin.weight = nn.Parameter(sp, requires_grad=False)
        r = measure(m, f"2:4 semi-structured sparse FP16 kernel ({backend})", ref["check_wikitext_nll_first_tokens"])
        r["measured_kernel_backend"] = backend
        r["sparse_roundtrip_exact"] = roundtrip_ok
        out["conditions"]["P_structured_2_4_sparse_kernel"] = r
    except Exception as e:  # noqa: BLE001
        out["conditions"]["P_structured_2_4_sparse_kernel"] = {"error": repr(e)}
        print(f"[kernels] 2:4 kernel failed: {e!r}")
    cleanup(m)

    # ── BF16: dense baseline, Q1 INT4, Q2 INT4 ──────────────────────────────────────
    m = load(torch.bfloat16)
    out["conditions"]["dense_bf16"] = measure(m, "dense BF16 (no compression)")
    cleanup(m)

    for cond in ("Q1_uniform_int4", "Q2_awq_int4"):
        m = load(torch.bfloat16)
        lins = get_eligible_linear_modules(m, config.eligible_projections)
        with torch.no_grad():
            if cond == "Q1_uniform_int4":
                quantize_uniform_q1(m, 4, G, config.eligible_projections)
            else:
                inv = {}
                for name, lin in lins.items():
                    s, w_hat_s = awq_scaled_weight(lin.weight.data, stats.sample_inputs[name],
                                                   stats.get_mean_abs(name), 4, G, config.awq_grid_alphas)
                    lin.weight.data.copy_(w_hat_s.to(lin.weight.dtype))  # on-grid Q(W diag(s))
                    inv[name] = 1.0 / s
                for name, lin in lins.items():
                    parent = m.get_submodule(name.rsplit(".", 1)[0])
                    setattr(parent, name.rsplit(".", 1)[1], AWQInt4Linear(lin, inv[name]))
        ref = measure(m, f"{cond} fake-quant executed dense BF16 (reference)")
        out["conditions"][f"{cond}_dense_reference"] = ref
        try:
            targets = {id(l) for l in lins.values()}
            int4_quantize_(m, lambda mod, fqn: id(mod) in targets, G)
            r = measure(m, f"{cond} torchao INT4 weight-only kernel (tinygemm, g{G})", ref["check_wikitext_nll_first_tokens"])
            out["conditions"][f"{cond}_int4_kernel"] = r
        except Exception as e:  # noqa: BLE001
            out["conditions"][f"{cond}_int4_kernel"] = {"error": repr(e)}
            print(f"[kernels] {cond} INT4 kernel failed: {e!r}")
        cleanup(m)

    out["not_measured"] = {
        "P1/P2/P3 unstructured": "no practical unstructured-sparse GEMM that beats dense at these sparsities",
        "INT3 (Q1/Q2/Q3)": "no 3-bit GEMM kernel in torch/torchao",
        "Q3 mixed {2,3,4,8}": "would need per-layer mixed kernels; 2- and 3-bit layers have no kernel",
        "INT8 g128": "torchao int8 weight-only is per-channel, not group-128, so it would not be the same quantizer",
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    cfg = Task1Config()
    run(cfg, cfg.checkpoint_dir / "calibration_stats_full.pt", Path("runs/task1_results/measured_kernels.json"))
