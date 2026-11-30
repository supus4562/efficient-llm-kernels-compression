#!/usr/bin/env python3
"""scripts/plot_task1_figures.py — Generate publication-ready figures for Task 1 report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Styling configuration for NeurIPS-style figures
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

RESULTS_DIR = Path("runs/task1_results")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_results():
    with open(RESULTS_DIR / "all_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    with open(RESULTS_DIR / "bootstrap_ci.json", "r", encoding="utf-8") as f:
        ci = json.load(f)
    return res, ci


def hs_delta(res, cond):
    """Paired change in acc_norm (percentage points) vs the FP16 baseline on the SAME HellaSwag IDs.

    Conditions evaluated on the 512-ID diagnostic subset are compared with the baseline's first
    512 IDs, so full-2,000 and 512-ID conditions are never mixed on one absolute axis.
    """
    ex = res[cond]["_per_example_hs"]
    base = res["baseline_fp16"]["_per_example_hs"][: len(ex)]
    return 100.0 * (sum(x["norm"] for x in ex) - sum(x["norm"] for x in base)) / len(ex)


B_RESAMPLES = 2000
BOOT_SEED = 6304


def hs_delta_ci(res, cond):
    """Paired Δ acc_norm (pp) vs FP16 on the same IDs with a 95% paired bootstrap CI.

    Returns (mean, ci_low, ci_high, n). Resamples example IDs jointly for both models.
    """
    ex = res[cond]["_per_example_hs"]
    base = res["baseline_fp16"]["_per_example_hs"][: len(ex)]
    d = np.array([a["norm"] - b["norm"] for a, b in zip(ex, base)], dtype=float) * 100.0
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(d), size=(B_RESAMPLES, len(d)))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(d)


def ppl_ci(res, cond, key="_per_window_wiki"):
    """WikiText-2 PPL = exp(token-pooled NLL) with a 95% bootstrap CI over evaluation windows."""
    w = res[cond][key]
    nll = np.array([x["nll"] * x["tokens"] for x in w], dtype=float)
    tok = np.array([x["tokens"] for x in w], dtype=float)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(w), size=(B_RESAMPLES, len(w)))
    boots = np.exp(nll[idx].sum(axis=1) / tok[idx].sum(axis=1))
    return float(np.exp(nll.sum() / tok.sum())), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _err(vals):
    """[(mean, lo, hi, ...)] -> (means, yerr) for matplotlib errorbar."""
    m = np.array([v[0] for v in vals])
    return m, np.vstack([m - np.array([v[1] for v in vals]), np.array([v[2] for v in vals]) - m])


def _series(ax, xs, vals, ns, color, marker, label, ls="-", ms=7):
    """Line + 95% CI bars; markers filled for HellaSwag n=2,000 points and hollow for n=512 points."""
    m, yerr = _err(vals)
    ax.errorbar(xs, m, yerr=yerr, color=color, linestyle=ls, marker=None, capsize=3, elinewidth=1.2, label=label)
    for x, y, n in zip(xs, m, ns):
        ax.plot([x], [y], marker=marker, markersize=ms, color=color,
                markerfacecolor=color if n != 512 else "white", markeredgewidth=1.6, linestyle="none", zorder=4)


def _n_legend_handles():
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker="o", color="black", markerfacecolor="black", linestyle="none", label="filled: HellaSwag n = 2,000 IDs"),
            Line2D([], [], marker="o", color="black", markerfacecolor="white", linestyle="none", label="hollow: HellaSwag n = 512 IDs (first 512)")]


def _n(res, cond):
    return len(res[cond]["_per_example_hs"])


def plot_sparsity_tradeoff(res):
    """Figure 1: Quality vs. global eligible-weight sparsity, with 95% bootstrap CIs and HellaSwag n."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    dx = 0.012  # horizontal offset so coincident points stay visible

    groups = [
        ("P1: Magnitude", ["P1_magnitude_s25", "P1_magnitude_s50", "P1_magnitude_s75"], [0.25, 0.50, 0.75], "#d62728", "o", "-", -dx),
        ("P2: Wanda", ["P2_wanda_s25", "P2_wanda_s50", "P2_wanda_s75"], [0.25, 0.50, 0.75], "#1f77b4", "s", "-", 0.0),
        ("P3: Non-uniform Wanda", ["P3_nonuniform_s50", "P3_nonuniform_s75"], [0.50, 0.75], "#2ca02c", "^", "--", dx),
    ]
    base_ppl = ppl_ci(res, "baseline_fp16")
    for label, conds, xs, color, marker, ls, off in groups:
        x = [0.0 + off] + [v + off for v in xs]
        _series(ax1, x, [base_ppl] + [ppl_ci(res, c) for c in conds], [2000] + [_n(res, c) for c in conds], color, marker, label, ls)
        _series(ax2, x, [(0.0, 0.0, 0.0)] + [hs_delta_ci(res, c) for c in conds], [2000] + [_n(res, c) for c in conds], color, marker, label, ls)

    for ax, val in ((ax1, ppl_ci(res, "P_structured_2_4")), (ax2, hs_delta_ci(res, "P_structured_2_4"))):
        m, yerr = _err([val])
        ax.errorbar([0.50 + 2 * dx], m, yerr=yerr, fmt="*", color="#9467bd", markersize=14, capsize=3, zorder=5,
                    label="Wanda 2:4 structured (50%)")

    note = "P3 50% coincides with P2 50%:\nα = 0 (uniform) was selected on the dev split"
    ax1.annotate(note, xy=(0.50 + dx, ppl_ci(res, "P3_nonuniform_s50")[0]), xytext=(0.05, 300),
                 fontsize=9, arrowprops=dict(arrowstyle="->", color="#2ca02c"), color="#2ca02c")
    ax2.annotate(note, xy=(0.50 + dx, hs_delta_ci(res, "P3_nonuniform_s50")[0]), xytext=(0.03, -30),
                 fontsize=9, arrowprops=dict(arrowstyle="->", color="#2ca02c"), color="#2ca02c")

    ax1.set_yscale("log")
    ax1.set_xlabel("Global eligible-weight sparsity (fraction of eligible weights zeroed)")
    ax1.set_ylabel("WikiText-2 perplexity (log scale; 50k tokens, 95% CI)")
    ax1.set_title("Perplexity vs. sparsity (lower is better)")
    ax1.grid(True)
    h, l = ax1.get_legend_handles_labels()
    ax1.legend(h + _n_legend_handles(), l + [x.get_label() for x in _n_legend_handles()], loc="upper left", fontsize=8.5)

    ax2.axhline(0, color="grey", lw=1, ls=":")
    ax2.set_xlabel("Global eligible-weight sparsity (fraction of eligible weights zeroed)")
    ax2.set_ylabel("Δ HellaSwag acc_norm vs FP16, same IDs (pp, paired 95% CI)")
    ax2.set_title("Downstream accuracy vs. sparsity (higher is better)")
    ax2.grid(True)
    ax2.legend(loc="lower left", fontsize=8.5)
    for ax in (ax1, ax2):
        ax.set_xticks([0.0, 0.25, 0.50, 0.75])

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "task1_sparsity_tradeoff.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "task1_sparsity_tradeoff.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Saved task1_sparsity_tradeoff.pdf & .png")


def plot_quantization_tradeoff(res):
    """Figure 2: Quality vs. packed model storage (MiB, estimated), with 95% bootstrap CIs and HellaSwag n."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    mib = lambda c: res[c]["packed_bytes"] / 2 ** 20  # noqa: E731

    groups = [
        ("Q1: Uniform PTQ (g128)", ["Q1_uniform_int8", "Q1_uniform_int4", "Q1_uniform_int3"], "#e377c2", "o", "-", -8),
        ("Q2: AWQ-style (g128)", ["Q2_awq_int8", "Q2_awq_int4", "Q2_awq_int3"], "#17becf", "s", "-", 0),
    ]
    base_ppl = ppl_ci(res, "baseline_fp16")
    for label, conds, color, marker, ls, off in groups:
        x = [mib("baseline_fp16")] + [mib(c) + off for c in conds]
        ns = [2000] + [_n(res, c) for c in conds]
        _series(ax1, x, [base_ppl] + [ppl_ci(res, c) for c in conds], ns, color, marker, label, ls)
        _series(ax2, x, [(0.0, 0.0, 0.0)] + [hs_delta_ci(res, c) for c in conds], ns, color, marker, label, ls)
    q3 = ["Q3_mixed_match_int4", "Q3_mixed_match_int3"]
    x3 = [mib(c) + 8 for c in q3]
    for ax, vals in ((ax1, [ppl_ci(res, c) for c in q3]), (ax2, [hs_delta_ci(res, c) for c in q3])):
        m, yerr = _err(vals)
        ax.errorbar(x3, m, yerr=yerr, fmt="D", color="#ff7f0e", markersize=8, capsize=3, zorder=5,
                    label="Q3: Mixed {2,3,4,8} at Q2 INT4/INT3 budgets")

    ax1.set_xlabel("Estimated packed storage incl. metadata and FP16 non-eligible params (MiB)")
    ax1.set_ylabel("WikiText-2 perplexity (50k tokens, 95% CI)")
    ax1.set_title("Perplexity vs. packed storage (lower is better)")
    ax1.grid(True)
    h, l = ax1.get_legend_handles_labels()
    ax1.legend(h + _n_legend_handles(), l + [x.get_label() for x in _n_legend_handles()], loc="upper right", fontsize=8.5)

    ax2.axhline(0, color="grey", lw=1, ls=":")
    ax2.set_xlabel("Estimated packed storage incl. metadata and FP16 non-eligible params (MiB)")
    ax2.set_ylabel("Δ HellaSwag acc_norm vs FP16, same IDs (pp, paired 95% CI)")
    ax2.set_title("Downstream accuracy vs. packed storage (higher is better)")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "task1_quantization_tradeoff.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "task1_quantization_tradeoff.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Saved task1_quantization_tradeoff.pdf & .png")


def plot_bootstrap_ci(ci):
    """Figure 3: Forest plot of 95% Paired Bootstrap Confidence Intervals."""
    comparisons = [
        ("Q3 vs Q2 (INT4 Budget)", "Q3_vs_Q2_int4_hellaswag_acc_norm", "% acc_norm"),
        ("Q3 vs Q2 (INT3 Budget)", "Q3_vs_Q2_int3_hellaswag_acc_norm", "% acc_norm"),
        ("P3 vs P2 (50% Sparsity)", "P3_vs_P2_50_hellaswag_acc_norm", "% acc_norm"),
        ("P3 vs P2 (75% Sparsity)", "P3_vs_P2_75_hellaswag_acc_norm", "% acc_norm"),
    ]

    labels = []
    means = []
    ci_lows = []
    ci_highs = []

    for label, key, _ in comparisons:
        item = ci.get(key)
        if item is not None:
            labels.append(label)
            # Convert to percentage points
            means.append(item["mean_diff"] * 100)
            ci_lows.append(item["ci_low"] * 100)
            ci_highs.append(item["ci_high"] * 100)

    fig, ax = plt.subplots(figsize=(8, 4))
    y_pos = np.arange(len(labels))

    err_low = np.array(means) - np.array(ci_lows)
    err_high = np.array(ci_highs) - np.array(means)

    ax.errorbar(means, y_pos, xerr=[err_low, err_high], fmt="o", color="#1f77b4",
                ecolor="#1f77b4", elinewidth=2.5, capsize=6, capthick=2, markersize=8)

    ax.axvline(0, color="gray", linestyle="--", alpha=0.7, linewidth=1.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Difference in Zero-Shot HellaSwag acc_norm (Percentage Points, 95% CI)")
    ax.set_title("Statistical Paired Bootstrap Analysis (B = 2,000 Resamples)")
    ax.grid(True, axis="x")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "task1_bootstrap_ci.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "task1_bootstrap_ci.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Saved task1_bootstrap_ci.pdf & .png")


PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _layer_proj_matrix(values: dict) -> np.ndarray:
    """{'model.layers.{i}.{mlp|self_attn}.{proj}': v} -> (n_layers, 7) matrix."""
    n_layers = 1 + max(int(k.split(".")[2]) for k in values)
    mat = np.full((n_layers, len(PROJS)), np.nan)
    for k, v in values.items():
        mat[int(k.split(".")[2]), PROJS.index(k.split(".")[-1])] = v
    return mat


def _heat(ax, mat, title, cbar_label, log=False, cmap="viridis"):
    from matplotlib.colors import LogNorm
    im = ax.imshow(mat.T, aspect="auto", cmap=cmap,
                   norm=LogNorm(vmin=np.nanmin(mat[mat > 0]), vmax=np.nanmax(mat)) if log else None)
    ax.set_yticks(range(len(PROJS)))
    ax.set_yticklabels(PROJS)
    ax.set_xlabel("Transformer block")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label=cbar_label)


def plot_sensitivity_and_allocations(res):
    """Required evidence: sensitivity visualization per adaptive method + final sparsity/bit maps."""
    p_sens_path = RESULTS_DIR / "pruning_sensitivity_full.json"
    q_sens_path = RESULTS_DIR / "quant_sensitivity_full.json"
    if not (p_sens_path.exists() and q_sens_path.exists()):
        print("! sensitivity files missing; skipping sensitivity/allocation figure")
        return
    p_sens = json.loads(p_sens_path.read_text())
    q_sens = json.loads(q_sens_path.read_text())
    p_sel = json.loads((RESULTS_DIR / "p3_dev_selection.json").read_text()) if (RESULTS_DIR / "p3_dev_selection.json").exists() else {}
    q_sel = json.loads((RESULTS_DIR / "q3_dev_selection.json").read_text()) if (RESULTS_DIR / "q3_dev_selection.json").exists() else {}

    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    _heat(axes[0, 0], _layer_proj_matrix(p_sens["relative"]), "P3 sensitivity: relative output error (Wanda 50%)", "rel. error", log=True)
    _heat(axes[0, 1], _layer_proj_matrix(p_sens["absolute"]), "P3 sensitivity: absolute output error (Wanda 50%)", "MSE per token", log=True)
    for j, s in enumerate((50, 75)):
        cond = f"P3_nonuniform_s{s}"
        if cond in res and "allocation_map" in res[cond]:
            sel = p_sel.get(f"s{s}", {}).get("selected", {})
            _heat(axes[1, j], _layer_proj_matrix(res[cond]["allocation_map"]),
                  f"P3 sparsity map, global {s}% (measure={sel.get('measure')}, alpha={sel.get('alpha')})",
                  "assigned sparsity", cmap="magma")
    q4 = {k: v["4"] for k, v in q_sens["absolute"].items()}
    _heat(axes[2, 0], _layer_proj_matrix(q4), "Q3 sensitivity: AWQ INT4 absolute output error", "error per token", log=True)
    for cond, ax in (("Q3_mixed_match_int3", axes[2, 1]),):
        if cond in res and "bit_allocation_map" in res[cond]:
            sel = q_sel.get(cond, {}).get("selected", {})
            _heat(ax, _layer_proj_matrix(res[cond]["bit_allocation_map"]),
                  f"Q3 bit map at INT3 budget (measure={sel.get('measure')})", "bits", cmap="cividis")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "task1_sensitivity_allocations.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "task1_sensitivity_allocations.png", dpi=200, bbox_inches="tight")
    plt.close()

    if "Q3_mixed_match_int4" in res and "bit_allocation_map" in res["Q3_mixed_match_int4"]:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        _heat(ax, _layer_proj_matrix(res["Q3_mixed_match_int4"]["bit_allocation_map"]),
              "Q3 bit map at INT4 budget", "bits", cmap="cividis")
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "task1_q3_int4_bitmap.png", dpi=200, bbox_inches="tight")
        plt.close()
    print("✓ Saved task1_sensitivity_allocations + task1_q3_int4_bitmap")


def plot_calibration_vs_heldout(res):
    """Diagnostic: calibration layer-output error vs held-out WikiText NLL change."""
    pts = [(c, m["calibration_layer_output_error"]["mean_relative_layer_output_error"], m["wikitext_nll"] - res["baseline_fp16"]["wikitext_nll"])
           for c, m in res.items() if isinstance(m, dict) and "calibration_layer_output_error" in m]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c, x, y in pts:
        ax.scatter(x, y, s=50)
        ax.annotate(c.replace("_", " "), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel("Mean relative layer-output error on calibration inputs")
    ax.set_ylabel("Δ WikiText-2 mean NLL vs FP16 (nats)")
    ax.set_title("Calibration criterion vs held-out quality")
    ax.grid(True)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "task1_calibration_vs_heldout.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("✓ Saved task1_calibration_vs_heldout.png")


def main():
    print("=" * 80)
    print("Generating Task 1 Report Figures...")
    print("=" * 80)
    res, ci = load_results()
    plot_sparsity_tradeoff(res)
    plot_quantization_tradeoff(res)
    plot_bootstrap_ci(ci)
    plot_sensitivity_and_allocations(res)
    plot_calibration_vs_heldout(res)
    print("\n✓ All Task 1 figures successfully generated into figures/.")


if __name__ == "__main__":
    main()
