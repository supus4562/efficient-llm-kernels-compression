#!/usr/bin/env python3
"""scripts/task1_rq_extras.py — Extra Task 1 analyses computed from saved results only (no GPU, no weights).

Outputs (new files; nothing existing is overwritten):
  runs/task1_results/bits_per_eligible_weight.json   nominal and packed bits per eligible weight per condition
  runs/task1_results/bits_per_eligible_weight.md     the same as a Markdown table
  runs/task1_results/sensitivity_allocation.json     sensitivity-vs-allocation rank correlations (RQ2)
  figures/task1_sensitivity_vs_allocation.png        scatter/strip plots of the same

Definitions
  eligible weights        the 7 projections x 28 blocks (1,310,195,712 weights)
  nominal bits / elig. w  value bits only: b for quantized (numel-weighted mean of b for Q3),
                          16 * (nonzeros / eligible) for sparse, 16 for the baseline
  packed bits / elig. w   (packed_bytes - FP16 bytes of non-eligible params) * 8 / eligible weights;
                          includes the sparse mask bit, group scale/zero metadata, AWQ channel scales
  avg bits / param        existing field: total packed bits over ALL parameters (tied counted once)

Usage:  python scripts/task1_rq_extras.py
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

RESULTS_DIR = Path("runs/task1_results")
FIGURES_DIR = Path("figures")

# Qwen2.5-1.5B eligible projection shapes [out, in]
HIDDEN, INTER, KV, N_LAYERS = 1536, 8960, 256, 28
PROJ_SHAPES = {
    "q_proj": (HIDDEN, HIDDEN),
    "k_proj": (KV, HIDDEN),
    "v_proj": (KV, HIDDEN),
    "o_proj": (HIDDEN, HIDDEN),
    "gate_proj": (INTER, HIDDEN),
    "up_proj": (INTER, HIDDEN),
    "down_proj": (HIDDEN, INTER),
}
PROJS = list(PROJ_SHAPES)


def numel(name: str) -> int:
    o, i = PROJ_SHAPES[name.split(".")[-1]]
    return o * i


def block_of(name: str) -> int:
    return int(name.split(".")[2])


def proj_of(name: str) -> str:
    return name.split(".")[-1]


def load(name: str):
    with open(RESULTS_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def rank_corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"spearman_rho": None, "spearman_p": None, "kendall_tau": None, "kendall_p": None,
                "n": int(len(x)), "note": "undefined: one variable is constant"}
    rho, p = spearmanr(x, y)
    tau, pt = kendalltau(x, y)
    return {"spearman_rho": float(rho), "spearman_p": float(p),
            "kendall_tau": float(tau), "kendall_p": float(pt), "n": int(len(x))}


# ──────────────────────────────────────────────────────────────────────────────
# 1. Bits per eligible weight
# ──────────────────────────────────────────────────────────────────────────────

def bits_per_eligible_weight(res):
    names = [f"model.layers.{l}.self_attn.{p}" if p in ("q_proj", "k_proj", "v_proj", "o_proj")
             else f"model.layers.{l}.mlp.{p}" for l in range(N_LAYERS) for p in PROJS]
    n_elig = sum(numel(n) for n in names)
    base = res["baseline_fp16"]
    non_eligible_bytes = base["packed_bytes"] - 2 * n_elig
    assert non_eligible_bytes > 0

    bit_of = {"int8": 8, "int4": 4, "int3": 3}
    rows = []
    for cond, r in res.items():
        packed_elig_bytes = r["packed_bytes"] - non_eligible_bytes
        packed_bits = 8 * packed_elig_bytes / n_elig
        if cond == "baseline_fp16":
            kind, nominal = "dense", 16.0
        elif cond.startswith("P"):
            kind = "sparse"
            nominal = 16.0 * r["total_nonzeros"] / n_elig
        elif cond.startswith("Q3"):
            kind = "mixed"
            bmap = r["bit_allocation_map"]
            nominal = sum(numel(n) * b for n, b in bmap.items()) / n_elig
        else:
            kind = "quantized"
            nominal = float(bit_of[cond.split("_")[-1]])
        rows.append({
            "condition": cond,
            "kind": kind,
            "effective_sparsity": r["effective_sparsity"],
            "nominal_bits_per_eligible_weight": nominal,
            "packed_bits_per_eligible_weight": packed_bits,
            "overhead_bits_per_eligible_weight": packed_bits - nominal,
            "eligible_packed_bytes": packed_elig_bytes,
            "eligible_metadata_bytes": r.get("eligible_metadata_bytes", 0),
            "packed_bytes_total": r["packed_bytes"],
            "avg_bits_per_param_all_params": r["avg_bits_per_param"],
        })
    out = {
        "eligible_weight_count": n_elig,
        "non_eligible_fp16_bytes": non_eligible_bytes,
        "definitions": {
            "nominal_bits_per_eligible_weight": "value bits only (b, numel-weighted mean b for Q3, 16*density for sparse)",
            "packed_bits_per_eligible_weight": "(packed_bytes - non-eligible FP16 bytes)*8 / eligible weights; "
                                               "includes mask bits, group scale/zero-point metadata, AWQ channel scales",
            "overhead_bits_per_eligible_weight": "packed minus nominal",
            "avg_bits_per_param_all_params": "existing field: total packed bits / all parameters (tied counted once)",
        },
        "rows": rows,
    }
    md = ["| Condition | Sparsity | Nominal bits/elig. w | Packed bits/elig. w | Overhead | Avg bits/param (all) | Packed MB |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['condition']} | {r['effective_sparsity']:.3f} | {r['nominal_bits_per_eligible_weight']:.3f} | "
                  f"{r['packed_bits_per_eligible_weight']:.3f} | {r['overhead_bits_per_eligible_weight']:.3f} | "
                  f"{r['avg_bits_per_param_all_params']:.3f} | {r['packed_bytes_total'] / 2**20:.1f} |")
    return out, "\n".join(md) + "\n"


# ──────────────────────────────────────────────────────────────────────────────
# 2. Sensitivity vs allocation (RQ2)
# ──────────────────────────────────────────────────────────────────────────────

def group_mean(values: dict, key):
    acc = defaultdict(list)
    for n, v in values.items():
        acc[key(n)].append(v)
    return {k: float(np.mean(v)) for k, v in sorted(acc.items())}


def numel_weighted_group_mean(values: dict, key):
    num, den = defaultdict(float), defaultdict(float)
    for n, v in values.items():
        num[key(n)] += numel(n) * v
        den[key(n)] += numel(n)
    return {k: num[k] / den[k] for k in sorted(num)}


def top_k(values: dict, k=8):
    return [[n, float(v)] for n, v in sorted(values.items(), key=lambda t: -t[1])[:k]]


def sensitivity_allocation(res):
    ps = load("pruning_sensitivity_full.json")
    qs = load("quant_sensitivity_full.json")
    p3sel = load("p3_dev_selection.json")
    q3sel = load("q3_dev_selection.json")
    out = {"notes": [
        "All sensitivities are isolated single-projection probes on the 128x512 C4 calibration activations "
        "(one projection compressed, all others FP16). They do not capture cross-layer interactions.",
        "P3 assigns s_l = s - alpha*z_l + lambda with z_l the z-scored log sensitivity, then clamps to [0.10, 0.85]; "
        "a strong negative rank correlation between sensitivity and sparsity is therefore expected by construction "
        "and mainly checks how much the clamp and the integer rounding distort it.",
        "Q3 is a greedy knapsack on error reduction per extra byte, so bits follow marginal utility rather than "
        "raw sensitivity; both correlations are reported.",
    ]}

    # Which components are most sensitive (probe summaries)
    probes = {
        "prune_relative_at_0.50": ps["relative"],
        "prune_absolute_at_0.50": ps["absolute"],
        "awq_quant_relative_at_3bit": {n: v["3"] for n, v in qs["relative"].items()},
        "awq_quant_relative_at_4bit": {n: v["4"] for n, v in qs["relative"].items()},
        "awq_quant_absolute_at_3bit": {n: v["3"] for n, v in qs["absolute"].items()},
        "awq_quant_absolute_at_4bit": {n: v["4"] for n, v in qs["absolute"].items()},
    }
    out["probe_summaries"] = {
        k: {
            "median_by_projection": {p: float(np.median([v for n, v in d.items() if proj_of(n) == p])) for p in PROJS},
            "geomean_by_block": {b: float(np.exp(np.mean([math.log(max(v, 1e-12)) for n, v in d.items() if block_of(n) == b])))
                                 for b in range(N_LAYERS)},
            "top8_units": top_k(d),
        }
        for k, d in probes.items()
    }
    # Do pruning and quantization probes agree on what is sensitive?
    out["probe_agreement"] = {
        "prune_rel50_vs_quant_rel4": rank_corr(
            [ps["relative"][n] for n in ps["relative"]], [qs["relative"][n]["4"] for n in ps["relative"]]),
        "prune_abs50_vs_quant_abs4": rank_corr(
            [ps["absolute"][n] for n in ps["absolute"]], [qs["absolute"][n]["4"] for n in ps["absolute"]]),
        "prune_rel50_vs_prune_abs50": rank_corr(
            [ps["relative"][n] for n in ps["relative"]], [ps["absolute"][n] for n in ps["relative"]]),
    }

    # P3
    out["P3"] = {}
    for cond, key in (("P3_nonuniform_s50", "s50"), ("P3_nonuniform_s75", "s75")):
        sel = p3sel[key]["selected"]
        alloc = res[cond]["allocation_map"]
        sens = ps[sel["measure"]]
        names = list(alloc)
        lo = sum(1 for n in names if abs(alloc[n] - 0.10) < 1e-3)
        hi = sum(1 for n in names if abs(alloc[n] - 0.85) < 1e-3)
        out["P3"][cond] = {
            "selected_design": sel,
            "corr_sensitivity_vs_sparsity": rank_corr([sens[n] for n in names], [alloc[n] for n in names]),
            "sparsity_min": float(min(alloc.values())), "sparsity_max": float(max(alloc.values())),
            "units_at_lower_bound_0.10": lo, "units_at_upper_bound_0.85": hi,
            "sparsity_by_projection_numel_weighted": numel_weighted_group_mean(alloc, proj_of),
            "sparsity_by_block_numel_weighted": numel_weighted_group_mean(alloc, block_of),
            "corr_block_index_vs_block_sparsity": rank_corr(
                list(range(N_LAYERS)), list(numel_weighted_group_mean(alloc, block_of).values())),
        }

    # Q3
    out["Q3"] = {}
    for cond in ("Q3_mixed_match_int4", "Q3_mixed_match_int3"):
        sel = q3sel[cond]["selected"]
        bmap = res[cond]["bit_allocation_map"]
        sens = qs[sel["measure"]]
        names = list(bmap)
        util_34 = {n: (sens[n]["3"] - sens[n]["4"]) / (numel(n) / 8) for n in names}
        util_48 = {n: (sens[n]["4"] - sens[n]["8"]) / (numel(n) * 4 / 8) for n in names}
        out["Q3"][cond] = {
            "selected_design": sel,
            "corr_sensitivity_at_3bit_vs_bits": rank_corr([sens[n]["3"] for n in names], [bmap[n] for n in names]),
            "corr_sensitivity_at_4bit_vs_bits": rank_corr([sens[n]["4"] for n in names], [bmap[n] for n in names]),
            "corr_marginal_gain_per_byte_3to4_vs_bits": rank_corr([util_34[n] for n in names], [bmap[n] for n in names]),
            "corr_marginal_gain_per_byte_4to8_vs_bits": rank_corr([util_48[n] for n in names], [bmap[n] for n in names]),
            "bits_by_projection_numel_weighted": numel_weighted_group_mean(bmap, proj_of),
            "bits_by_block_numel_weighted": numel_weighted_group_mean(bmap, block_of),
            "corr_block_index_vs_block_bits": rank_corr(
                list(range(N_LAYERS)), list(numel_weighted_group_mean(bmap, block_of).values())),
            "bit_histogram_units": {str(b): sum(1 for v in bmap.values() if v == b) for b in (2, 3, 4, 8)},
            "bit_histogram_weight_share": {
                str(b): sum(numel(n) for n, v in bmap.items() if v == b) / sum(numel(n) for n in names)
                for b in (2, 3, 4, 8)},
        }

    # Uniform vs layer-dependent: where did the calibration error move? (mean relative layer-output error)
    def by_proj(c):
        return res[c]["calibration_layer_output_error"]["by_projection_mean"]

    def mean_err(c):
        return res[c]["calibration_layer_output_error"]["mean_relative_layer_output_error"]

    out["calibration_error_uniform_vs_allocated"] = {
        f"{u}__vs__{a}": {"uniform_mean": mean_err(u), "allocated_mean": mean_err(a),
                          "uniform_by_projection": by_proj(u), "allocated_by_projection": by_proj(a)}
        for u, a in (("P2_wanda_s50", "P3_nonuniform_s50"), ("P2_wanda_s75", "P3_nonuniform_s75"),
                     ("Q2_awq_int4", "Q3_mixed_match_int4"), ("Q2_awq_int3", "Q3_mixed_match_int3"))
    }
    return out, ps, qs, p3sel, q3sel


def plot(res, ps, qs, p3sel, q3sel, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(PROJS, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#17becf"]))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    rng = np.random.default_rng(6304)

    # (a) P3 75%
    sel = p3sel["s75"]["selected"]
    alloc = res["P3_nonuniform_s75"]["allocation_map"]
    sens = ps[sel["measure"]]
    ax = axes[0]
    for p in PROJS:
        ns = [n for n in alloc if proj_of(n) == p]
        ax.scatter([sens[n] for n in ns], [alloc[n] for n in ns], s=18, color=colors[p], label=p, alpha=0.85)
    ax.set_xscale("log")
    ax.axhline(0.75, color="grey", lw=1, ls=":")
    ax.set_xlabel(f"Pruning sensitivity ({sel['measure']}, Wanda @50%)")
    ax.set_ylabel("Allocated sparsity")
    ax.set_title(f"P3 75%  (alpha={sel['alpha']})")
    ax.grid(True)

    # (b), (c) Q3
    for ax, cond in zip(axes[1:], ("Q3_mixed_match_int4", "Q3_mixed_match_int3")):
        sel = q3sel[cond]["selected"]
        bmap = res[cond]["bit_allocation_map"]
        sens = qs[sel["measure"]]
        for p in PROJS:
            ns = [n for n in bmap if proj_of(n) == p]
            y = np.array([bmap[n] for n in ns], float) + rng.uniform(-0.18, 0.18, len(ns))
            ax.scatter([sens[n]["4"] for n in ns], y, s=18, color=colors[p], alpha=0.85)
        ax.set_xscale("log")
        ax.set_yticks([2, 3, 4, 8])
        ax.set_xlabel(f"AWQ INT4 sensitivity ({sel['measure']})")
        ax.set_ylabel("Assigned bits (jittered)")
        ax.set_title(cond.replace("_", " "))
        ax.grid(True)
    axes[0].legend(loc="lower left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    res = load("all_results.json")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    bits, md = bits_per_eligible_weight(res)
    (RESULTS_DIR / "bits_per_eligible_weight.json").write_text(json.dumps(bits, indent=2))
    (RESULTS_DIR / "bits_per_eligible_weight.md").write_text(md)
    print(md)

    sa, ps, qs, p3sel, q3sel = sensitivity_allocation(res)
    (RESULTS_DIR / "sensitivity_allocation.json").write_text(json.dumps(sa, indent=2))
    plot(res, ps, qs, p3sel, q3sel, FIGURES_DIR / "task1_sensitivity_vs_allocation.png")

    for cond, d in sa["P3"].items():
        c = d["corr_sensitivity_vs_sparsity"]
        print(f"{cond}: rho={c['spearman_rho']}  range=[{d['sparsity_min']:.3f},{d['sparsity_max']:.3f}] "
              f"at bounds lo/hi={d['units_at_lower_bound_0.10']}/{d['units_at_upper_bound_0.85']}")
    for cond, d in sa["Q3"].items():
        print(f"{cond}: rho(sens4,bits)={d['corr_sensitivity_at_4bit_vs_bits']['spearman_rho']:.3f} "
              f"rho(gain3to4/byte,bits)={d['corr_marginal_gain_per_byte_3to4_vs_bits']['spearman_rho']:.3f}")
    print("probe agreement:", {k: round(v["spearman_rho"], 3) for k, v in sa["probe_agreement"].items()})


if __name__ == "__main__":
    main()
