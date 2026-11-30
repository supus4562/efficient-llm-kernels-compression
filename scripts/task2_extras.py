"""scripts/task2_extras.py — Additive Task 2 diagnostics (does not modify any existing result).

Check 1 (Part A extras): peak allocated vs reserved CUDA memory for forward-only (no_grad and
grad-enabled) and forward+backward, dQ/dK/dV max-abs error vs the dense FP32 reference, per-rep
timings, and an all-masked-query-row edge case for dense / tiled / SDPA.

Check 2 (DGLA gate-1 diagnostic): the DGLA K=16 mixed model trained exactly as in Part B but with
the decay gate fixed at gamma = 1 (decay matrix = causal mask of ones), which is mathematically
ELU+1 linear attention. Includes a forward-equivalence check against LinearAttention.

Run on Modal through modal_task2_extras.py.
"""

from __future__ import annotations

import gc
import warnings
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task2.config import (  # noqa: E402
    PART_A_BATCH,
    PART_A_HEADS,
    PART_A_HEAD_DIM,
    PART_A_LENGTHS,
    PART_A_REPETITIONS,
    PART_A_WARMUP,
)
from task2.operators import (  # noqa: E402
    dense_causal_attention,
    tiled_causal_attention,
    probe_sdpa_backend,
)

MB = 1024.0 * 1024.0
warnings.filterwarnings("ignore", message=".*(kernel not used|runtime disabled|Expected query|does not support|TRITON_DEFAULT).*")


def _env() -> Dict[str, Any]:
    return {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu_total_mb": (torch.cuda.get_device_properties(0).total_memory / MB) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "time_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }


def _clean():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


# ──────────────────────────────────────────────────────────────────────────────
# Check 1: Part A extras
# ──────────────────────────────────────────────────────────────────────────────

def _call(op: str, q, k, v):
    if op == "dense":
        return dense_causal_attention(q, k, v)
    if op == "tiled":
        return tiled_causal_attention(q, k, v, block_size_r=128, block_size_c=128)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def _measure_mem(fn: Callable[[], None]) -> Dict[str, Any]:
    """Peak allocated / reserved for one call of fn, after empty_cache + reset_peak_memory_stats."""
    _clean()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    base_res = torch.cuda.memory_reserved()
    try:
        fn()
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as e:
        _clean()
        return {"status": "OOM", "error": str(e).split("\n")[0][:300]}
    out = {
        "status": "ok",
        "baseline_allocated_mb": base_alloc / MB,
        "baseline_reserved_mb": base_res / MB,
        "peak_allocated_mb": torch.cuda.max_memory_allocated() / MB,
        "peak_reserved_mb": torch.cuda.max_memory_reserved() / MB,
    }
    out["peak_allocated_minus_baseline_mb"] = out["peak_allocated_mb"] - out["baseline_allocated_mb"]
    _clean()
    return out


def _time_reps(fn: Callable[[], None], warmup: int, reps: int) -> Dict[str, Any]:
    """Per-rep CUDA-synchronized wall-clock timings (ms)."""
    try:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    except torch.cuda.OutOfMemoryError as e:
        _clean()
        return {"status": "OOM", "error": str(e).split("\n")[0][:300]}
    _clean()
    return {
        "status": "ok",
        "warmup": warmup,
        "reps": reps,
        "per_rep_ms": times,
        "mean_ms": statistics.mean(times),
        "std_ms": statistics.stdev(times) if len(times) > 1 else 0.0,
    }


def run_part_a_extras(device: str = "cuda", lengths: Optional[List[int]] = None) -> Dict[str, Any]:
    lengths = lengths or PART_A_LENGTHS
    B, H, d = PART_A_BATCH, PART_A_HEADS, PART_A_HEAD_DIM
    dtypes = [("fp32", torch.float32), ("fp16", torch.float16)]
    rows: List[Dict[str, Any]] = []

    for L in lengths:
        # Same inputs as task2/operators_bench.run_operator_grid (seed 6304 + L, FP32 then cast).
        torch.manual_seed(6304 + L)
        q32 = torch.randn(B, H, L, d, device=device, dtype=torch.float32)
        k32 = torch.randn(B, H, L, d, device=device, dtype=torch.float32)
        v32 = torch.randn(B, H, L, d, device=device, dtype=torch.float32)

        # FP32 reference: explicit dense; fall back to FP32 tiled if dense does not fit.
        ref_impl = "dense_fp32"
        qr, kr, vr = (t.clone().requires_grad_(True) for t in (q32, k32, v32))
        try:
            ref_out = dense_causal_attention(qr, kr, vr)
            ref_out.sum().backward()
        except torch.cuda.OutOfMemoryError:
            ref_out = None
            qr.grad = kr.grad = vr.grad = None
            _clean()
            ref_impl = "tiled_fp32"
            ref_out = tiled_causal_attention(qr, kr, vr, block_size_r=128, block_size_c=128)
            ref_out.sum().backward()
        ref = {
            "out": ref_out.detach().cpu(),
            "dq": qr.grad.detach().cpu(),
            "dk": kr.grad.detach().cpu(),
            "dv": vr.grad.detach().cpu(),
        }
        del qr, kr, vr, ref_out
        q_cpu, k_cpu, v_cpu = q32.cpu(), k32.cpu(), v32.cpu()
        del q32, k32, v32
        _clean()

        for dt_name, dt in dtypes:
            qb, kb, vb = (t.to(device=device, dtype=dt) for t in (q_cpu, k_cpu, v_cpu))
            probe = probe_sdpa_backend(qb, kb, vb)
            for op in ("dense", "tiled", "sdpa"):
                row: Dict[str, Any] = {
                    "dtype": dt_name, "length": L, "operator": op,
                    "B": B, "H": H, "d": d,
                    "reference_impl": ref_impl,
                    "sdpa_backend": probe["dispatched"] if op == "sdpa" else "N/A",
                    "sdpa_supported_backends": probe["supported"] if op == "sdpa" else None,
                }

                # --- memory: forward under no_grad
                def f_nograd():
                    with torch.no_grad():
                        o = _call(op, qb, kb, vb)
                    del o
                row["mem_fwd_no_grad"] = _measure_mem(f_nograd)

                # --- memory: forward with grad enabled (graph built, then freed)
                q, k, v = (t.detach().clone().requires_grad_(True) for t in (qb, kb, vb))

                def f_grad():
                    o = _call(op, q, k, v)
                    del o
                row["mem_fwd_grad_enabled"] = _measure_mem(f_grad)

                # --- memory: forward + backward; keep grads for error check
                holder: Dict[str, torch.Tensor] = {}

                def f_fb():
                    q.grad = k.grad = v.grad = None
                    o = _call(op, q, k, v)
                    o.sum().backward()
                    holder["out"] = o.detach()
                row["mem_fwd_bwd"] = _measure_mem(f_fb)

                if row["mem_fwd_bwd"]["status"] == "ok":
                    def err(a, b):
                        return torch.max(torch.abs(a.float().cpu() - b)).item()
                    row["output_err_vs_fp32"] = err(holder["out"], ref["out"])
                    row["dq_err_vs_fp32"] = err(q.grad, ref["dq"])
                    row["dk_err_vs_fp32"] = err(k.grad, ref["dk"])
                    row["dv_err_vs_fp32"] = err(v.grad, ref["dv"])
                    row["grads_finite"] = bool(all(torch.isfinite(g).all().item() for g in (q.grad, k.grad, v.grad)))
                else:
                    for kk in ("output_err_vs_fp32", "dq_err_vs_fp32", "dk_err_vs_fp32", "dv_err_vs_fp32"):
                        row[kk] = "OOM"
                holder.clear()
                q.grad = k.grad = v.grad = None
                _clean()

                # --- timings
                def t_fwd_nograd():
                    with torch.no_grad():
                        _call(op, qb, kb, vb)

                def t_fwd_grad():
                    _call(op, q, k, v)

                def t_fb():
                    q.grad = k.grad = v.grad = None
                    _call(op, q, k, v).sum().backward()

                row["time_fwd_no_grad"] = _time_reps(t_fwd_nograd, PART_A_WARMUP, PART_A_REPETITIONS)
                row["time_fwd_grad_enabled"] = _time_reps(t_fwd_grad, PART_A_WARMUP, PART_A_REPETITIONS)
                row["time_fwd_bwd"] = _time_reps(t_fb, PART_A_WARMUP, PART_A_REPETITIONS)
                del q, k, v
                _clean()

                def fmt(m):
                    return "OOM" if m["status"] != "ok" else f"{m['peak_allocated_mb']:.0f}/{m['peak_reserved_mb']:.0f}"
                print(
                    f"[{dt_name} L={L:<5} {op:<5}] alloc/res MB  nograd {fmt(row['mem_fwd_no_grad'])} | "
                    f"grad {fmt(row['mem_fwd_grad_enabled'])} | fwd+bwd {fmt(row['mem_fwd_bwd'])} | "
                    f"dQ {row['dq_err_vs_fp32']} dK {row['dk_err_vs_fp32']} dV {row['dv_err_vs_fp32']}",
                    flush=True,
                )
                rows.append(row)
            del qb, kb, vb
            _clean()

    return {
        "env": _env(),
        "protocol": {
            "B": B, "H": H, "d": d, "lengths": lengths, "dtypes": ["fp32", "fp16"],
            "operators": {"dense": "task2.operators.dense_causal_attention",
                          "tiled": "task2.operators.tiled_causal_attention (128x128)",
                          "sdpa": "F.scaled_dot_product_attention(is_causal=True), default dispatch"},
            "inputs": "torch.manual_seed(6304 + L); randn FP32 then cast (same as operators_bench)",
            "loss": "out.sum()",
            "reference": "dense FP32 (tiled FP32 if dense FP32 OOMs); errors are max |x - ref|",
            "memory": "torch.cuda.max_memory_allocated / max_memory_reserved after gc + empty_cache + "
                      "reset_peak_memory_stats; absolute values include the resident input tensors "
                      "(baseline_* fields); reference tensors are kept on CPU during measurement",
            "timing": f"{PART_A_WARMUP} warm-ups + {PART_A_REPETITIONS} timed reps, each rep bracketed "
                      "by torch.cuda.synchronize(); perf_counter wall clock",
        },
        "grid": rows,
        "all_masked_row": run_all_masked_row_case(device=device),
    }


# ── all-masked-row edge case ──────────────────────────────────────────────────

def _dense_explicit_softmax(q, k, v, mask):
    """Textbook dense attention: -inf fill + torch.softmax (no special handling)."""
    s = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    s = s.masked_fill(~mask, float("-inf"))
    return torch.matmul(torch.softmax(s, dim=-1), v)


def _dense_repo_recipe(q, k, v, mask):
    """task2.operators.dense_causal_attention's recipe with an explicit mask in place of the
    causal mask: finfo.min fill, max-shift, exp, re-zero masked entries, clamp row sum."""
    s = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    mask_val = torch.finfo(s.dtype).min if s.dtype != torch.float16 else -65504.0
    s = s.masked_fill(~mask, mask_val)
    m = torch.nan_to_num(torch.amax(s, dim=-1, keepdim=True), nan=0.0)
    e = torch.exp(s - m).masked_fill(~mask, 0.0)
    return torch.matmul(e / e.sum(-1, keepdim=True).clamp_min(1e-12), v)


def _tiled_repo_recipe(q, k, v, mask, br=16, bc=16):
    """task2.operators.tiled_causal_attention's online-softmax recipe (same fill value, same
    accumulators, same causal tile skipping) with the explicit mask applied in every tile."""
    B, H, L, d = q.shape
    scale = 1.0 / math.sqrt(d)
    neg_inf = -65504.0 if q.dtype == torch.float16 else -1e9
    outs = []
    for r0 in range(0, L, br):
        r1 = min(r0 + br, L)
        qt = q[:, :, r0:r1]
        m = torch.full((B, H, r1 - r0, 1), neg_inf, device=q.device, dtype=torch.float32)
        l = torch.zeros((B, H, r1 - r0, 1), device=q.device, dtype=torch.float32)
        o = torch.zeros((B, H, r1 - r0, d), device=q.device, dtype=torch.float32)
        for c0 in range(0, L, bc):
            c1 = min(c0 + bc, L)
            if c0 >= r1:
                break
            st = torch.matmul(qt, k[:, :, c0:c1].transpose(-2, -1)) * scale
            st = st.masked_fill(~mask[r0:r1, c0:c1], neg_inf).float()
            m_new = torch.maximum(m, st.amax(-1, keepdim=True))
            alpha = torch.exp(m - m_new)
            p = torch.nan_to_num(torch.exp(st - m_new), nan=0.0)
            l = alpha * l + p.sum(-1, keepdim=True)
            o = alpha * o + torch.matmul(p, v[:, :, c0:c1].float())
            m = m_new
        outs.append((o / l.clamp_min(1e-12)).to(q.dtype))
    return torch.cat(outs, dim=2)


def _sdpa_masked(q, k, v, mask, backend=None):
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    from torch.nn.attention import sdpa_kernel
    with sdpa_kernel([backend]):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def _row_summary(t: torch.Tensor, row: int) -> Dict[str, Any]:
    r = t[:, :, row].float()
    nan = bool(torch.isnan(r).any().item())
    inf = bool(torch.isinf(r).any().item())
    finite = bool(torch.isfinite(r).all().item())
    zeros = bool(finite and (r == 0).all().item())
    if nan:
        verdict = "NaN"
    elif inf:
        verdict = "Inf"
    elif zeros:
        verdict = "zeros"
    else:
        verdict = "finite_nonzero"
    return {"verdict": verdict, "any_nan": nan, "any_inf": inf, "all_finite": finite, "all_zero": zeros,
            "max_abs": (r.abs().max().item() if finite else None)}


def run_all_masked_row_case(device: str = "cuda") -> Dict[str, Any]:
    B, H, L, d = PART_A_BATCH, PART_A_HEADS, 64, PART_A_HEAD_DIM
    masked_row = 10
    mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device=device))
    mask[masked_row, :] = False  # query row 10 may attend to nothing

    torch.manual_seed(6304)
    q0 = torch.randn(B, H, L, d, device=device)
    k0 = torch.randn(B, H, L, d, device=device)
    v0 = torch.randn(B, H, L, d, device=device)

    # Reference for the other rows: explicit softmax in FP32 (row 10 excluded from comparison).
    with torch.no_grad():
        ref = _dense_explicit_softmax(q0, k0, v0, mask)
    keep = torch.ones(L, dtype=torch.bool, device=device)
    keep[masked_row] = False

    from torch.nn.attention import SDPBackend
    variants: Dict[str, Callable] = {
        "dense_explicit_softmax": _dense_explicit_softmax,
        "dense_repo_recipe": _dense_repo_recipe,
        "tiled_repo_recipe_16x16": _tiled_repo_recipe,
        "sdpa_attn_mask_default": lambda q, k, v, m: _sdpa_masked(q, k, v, m),
    }
    for name in ("MATH", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "FLASH_ATTENTION"):
        if hasattr(SDPBackend, name):
            variants[f"sdpa_attn_mask_forced_{name}"] = (
                lambda q, k, v, m, be=getattr(SDPBackend, name): _sdpa_masked(q, k, v, m, be))

    results: Dict[str, Any] = {}
    for dt_name, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        per = {}
        for name, fn in variants.items():
            q, k, v = (t.to(dt).clone().requires_grad_(True) for t in (q0, k0, v0))
            try:
                out = fn(q, k, v, mask)
                out.sum().backward()
            except RuntimeError as e:  # e.g. backend refuses an arbitrary boolean mask
                per[name] = {"status": "unsupported", "error": str(e).split("\n")[0][:300]}
                continue
            other = out[:, :, keep].float()
            per[name] = {
                "status": "ok",
                "masked_row_output": _row_summary(out.detach(), masked_row),
                "other_rows_max_err_vs_fp32_explicit": (torch.max(torch.abs(other - ref[:, :, keep])).item()
                                                          if torch.isfinite(other).all() else "non-finite"),
                "grads_finite": {n: bool(torch.isfinite(g).all().item())
                                 for n, g in (("dq", q.grad), ("dk", k.grad), ("dv", v.grad))},
                "masked_row_dq": _row_summary(q.grad.detach(), masked_row),
            }
            print(f"[all-masked row {dt_name}] {name:<38} out={per[name]['masked_row_output']['verdict']:<15} "
                  f"grads_finite={per[name]['grads_finite']}", flush=True)
        results[dt_name] = per

    # Backend that default SDPA dispatch picks with this explicit mask.
    from torch.nn.attention import sdpa_kernel
    supported = []
    with torch.no_grad():
        for name in ("CUDNN_ATTENTION", "FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH"):
            if not hasattr(SDPBackend, name):
                continue
            try:
                with sdpa_kernel([getattr(SDPBackend, name)]):
                    F.scaled_dot_product_attention(q0, k0, v0, attn_mask=mask)
                supported.append(name)
            except RuntimeError:
                pass
    return {
        "setup": {"B": B, "H": H, "L": L, "d": d, "masked_query_row": masked_row,
                  "mask": "boolean, True = may attend; causal lower triangle with row 10 set all-False",
                  "loss": "out.sum()", "seed": 6304},
        "sdpa_backends_accepting_bool_mask_fp32": supported,
        "results": results,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Check 2: DGLA with the decay gate fixed at gamma = 1
# ──────────────────────────────────────────────────────────────────────────────

from task2.mqar_models import DGLAAttention, LinearAttention, MQARTransformer  # noqa: E402


class DGLAGate1Attention(DGLAAttention):
    """DGLA parallel form with gamma_t = 1 everywhere: the decay matrix is the causal mask of
    ones, so out_t = sum_{tau<=t} (q_t.k_tau) v_tau / sum_{tau<=t} q_t.k_tau == ELU+1 linear
    attention. Built by DGLAAttention.__init__ (identical RNG consumption / initial q,k,v,out
    weights as the DGLA runs for the same seed), then the unused gate_proj is removed."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        del self.gate_proj

    @classmethod
    def from_dgla(cls, m: DGLAAttention) -> "DGLAGate1Attention":
        del m.gate_proj
        m.__class__ = cls
        return m

    def forward(self, x: torch.Tensor, mask_override: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        q = self.feature_map(self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2))
        k = self.feature_map(self.k_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2))
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        decay = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.float32)).unsqueeze(0).unsqueeze(0)
        q32, k32, v32 = q.float(), k.float(), v.float()
        qk = torch.matmul(q32, k32.transpose(-2, -1)) * decay
        out = torch.matmul(qk, v32)
        den = qk.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        out = (out / den).to(x.dtype)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


def build_model(attn_type: str = "dgla", **kw) -> MQARTransformer:
    """Factory passed in place of MQARTransformer: 'dgla_gate1' builds the DGLA model (same init
    as the DGLA runs) and converts each attention module to the gate-1 variant."""
    if attn_type != "dgla_gate1":
        return MQARTransformer(attn_type=attn_type, **kw)
    model = MQARTransformer(attn_type="dgla", **kw)
    for blk in model.blocks:
        DGLAGate1Attention.from_dgla(blk.attn)
    model.attn_type = "dgla_gate1"
    return model


def gate1_equivalence_check(device: str = "cuda") -> Dict[str, Any]:
    torch.manual_seed(6304)
    lin = LinearAttention().to(device)
    g1 = DGLAGate1Attention().to(device)
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        getattr(g1, name).weight.data.copy_(getattr(lin, name).weight.data)
    out = {}
    for dt_name, dt in (("fp32", torch.float32), ("fp64", torch.float64)):
        lin_d, g1_d = lin.to(dt), g1.to(dt)
        x = torch.randn(8, 256, 128, device=device, dtype=dt, generator=torch.Generator(device).manual_seed(1))
        x.requires_grad_(True)
        y_lin = lin_d(x)
        gx_lin, = torch.autograd.grad(y_lin.sum(), x)
        y_g1 = g1_d(x)
        gx_g1, = torch.autograd.grad(y_g1.sum(), x)
        diff = (y_lin - y_g1).abs().max().item()
        out[dt_name] = {
            "max_abs_diff_forward": diff,
            "max_abs_forward": y_lin.abs().max().item(),
            "max_rel_diff_forward": diff / max(1e-30, y_lin.abs().max().item()),
            "max_abs_diff_grad_x": (gx_lin - gx_g1).abs().max().item(),
        }
    lin.float(); g1.float()
    out["input"] = "x ~ N(0,1), shape (8, 256, 128); identical q/k/v/out projection weights"
    out["note"] = ("LinearAttention normalises by (q.z + eps); DGLA by clamp_min(q.z, eps), "
                   "so tiny differences at the eps level are expected")
    out["passed"] = bool(out["fp32"]["max_rel_diff_forward"] < 1e-4)
    return out


def train_gate1_seed(seed: int, device: str = "cuda") -> Dict[str, Any]:
    import task2.mqar_train as mt
    from task2.mqar_dataset import load_frozen_mqar_test, load_mqar_development
    from task2.mqar_eval import evaluate_mqar_model

    check = gate1_equivalence_check(device)
    print(f"[gate1 seed {seed}] equivalence check: {check['fp32']} passed={check['passed']}", flush=True)

    test_examples = load_frozen_mqar_test()
    dev_examples = load_mqar_development()
    k = 16

    orig = mt.MQARTransformer
    mt.MQARTransformer = build_model  # train_mqar_model builds MQARTransformer(attn_type=...)
    try:
        model, summary = mt.train_mqar_model(
            attn_type="dgla_gate1", k=k, regime="mixed", seed=seed, device=device,
            total_updates=4500,
            checkpoint_eval=lambda m: {
                reg: evaluate_mqar_model(m, dev_examples, k=k, regime=reg, device=device)["overall_accuracy"]
                for reg in ("near", "far", "mixed")
            },
        )
    finally:
        mt.MQARTransformer = orig

    assert all(isinstance(b.attn, DGLAGate1Attention) and not hasattr(b.attn, "gate_proj") for b in model.blocks)
    evals = {}
    for reg in ("near", "far", "mixed"):
        r = evaluate_mqar_model(model=model, test_examples=test_examples, k=k, regime=reg, device=device)
        r["num_test_sequences"] = r["total_queries"] // k
        evals[reg] = r
        print(f"  [dgla_gate1 seed {seed}] test {reg:<5}: {r['overall_accuracy']*100:.2f}% "
              f"({r['num_test_sequences']} seqs)", flush=True)
    return {
        "seed": seed,
        "equivalence_check": check,
        "train_summary": summary,
        "eval_metrics": evals,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "env": _env(),
    }
