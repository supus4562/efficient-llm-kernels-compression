#!/usr/bin/env python3
"""scripts/plot_task1_sensitivity_figures.py — Report figures for Task 1 sensitivity and allocation (P3, Q3).

No GPU; reads runs/task1_results/*.json only. Writes, as PDF and PNG:
  figures/task1_p3_sensitivity_allocation.{pdf,png}   (2x3 panels)
  figures/task1_q3_sensitivity_allocation.{pdf,png}   (2x3 panels)

Usage: python scripts/plot_task1_sensitivity_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

R = Path("runs/task1_results")
F = Path("figures")
PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SHAPES = {"q_proj": 1536 * 1536, "k_proj": 256 * 1536, "v_proj": 256 * 1536, "o_proj": 1536 * 1536,
          "gate_proj": 8960 * 1536, "up_proj": 8960 * 1536, "down_proj": 1536 * 8960}
NL = 28
BITS = (2, 3, 4, 8)
BIT_COLORS = ["#b2182b", "#ef8a62", "#67a9cf", "#2166ac"]

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.titleweight": "bold"})


def load(n):
    return json.loads((R / n).read_text())


def mat(d):
    m = np.full((len(PROJS), NL), np.nan)
    for k, v in d.items():
        m[PROJS.index(k.split(".")[-1]), int(k.split(".")[2])] = v
    return m


def numel(k):
    return SHAPES[k.split(".")[-1]]


def heat(ax, m, title, clabel, fig, norm=None, cmap="viridis", ticks=None):
    im = ax.imshow(m, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_yticks(range(len(PROJS)), PROJS)
    ax.set_xticks(range(0, NL, 3))
    ax.set_xlabel("Transformer block")
    ax.set_title(title, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, ticks=ticks)
    cb.set_label(clabel)
    return cb


def block_mean(d):
    num, den = np.zeros(NL), np.zeros(NL)
    for k, v in d.items():
        b = int(k.split(".")[2])
        num[b] += numel(k) * v
        den[b] += numel(k)
    return num / den


def save(fig, name):
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(F / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}.pdf/.png")


def p3_figure(res, ps, sel):
    fig, ax = plt.subplots(2, 3, figsize=(18, 9.5), constrained_layout=True)
    rel, ab = mat(ps["relative"]), mat(ps["absolute"])
    heat(ax[0, 0], rel, "(a) Probe 1: relative output error, Wanda 50%", "‖Y−Ŷ‖²/‖Y‖² (log)", fig,
         LogNorm(np.nanmin(rel), np.nanmax(rel)))
    heat(ax[0, 1], ab, "(b) Probe 2: absolute output error, Wanda 50%", "‖Y−Ŷ‖²/N tokens (log)", fig,
         LogNorm(np.nanmin(ab), np.nanmax(ab)))

    # (c) dev selection
    a = ax[0, 2]
    styles = {"s50": ("50% target", "-"), "s75": ("75% target", "--")}
    colors = {"relative": "#1f77b4", "absolute": "#d62728"}
    for key, (lab, ls) in styles.items():
        cands = sel[key]["candidates"]
        alpha0 = [c for c in cands if c["alpha"] == 0.0]
        for meas in ("relative", "absolute"):
            pts = sorted([c for c in cands if c["measure"] == meas] +
                         ([dict(alpha0[0], measure=meas)] if alpha0 and meas == "absolute" else []),
                         key=lambda c: c["alpha"])
            a.plot([c["alpha"] for c in pts], [c["dev_nll"] for c in pts], ls=ls, marker="o", ms=4,
                   color=colors[meas], label=f"{meas} probe, {lab}")
        s = sel[key]["selected"]
        a.plot(s["alpha"], s["dev_nll"], marker="*", ms=17, color="gold", mec="black", zorder=5,
               label="selected (argmin dev NLL)" if key == "s50" else None)
    a.set_yscale("log")
    a.set_xlabel("Responsiveness α  (s_ℓ = s − α·z_ℓ + λ)")
    a.set_ylabel("Dev-split NLL (32×512 C4, log)")
    a.set_title("(c) Allocation design chosen on dev split", loc="left")
    a.grid(True, alpha=0.3)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8, frameon=False)
    a.annotate("α = 0 ⇒ uniform 50%\n(identical to P2 50%)", xy=(0, sel["s50"]["selected"]["dev_nll"]),
               xytext=(0.03, 4.6), fontsize=8.5, arrowprops=dict(arrowstyle="->"))

    # (d) P3 75 heatmap
    alloc = res["P3_nonuniform_s75"]["allocation_map"]
    s75 = sel["s75"]["selected"]
    heat(ax[1, 0], mat(alloc), f"(d) P3 75% sparsity map ({s75['measure']} probe, α={s75['alpha']})",
         "assigned sparsity s_ℓ", fig, plt.Normalize(0.10, 0.85), cmap="magma")

    # (e) per-block mean sparsity
    a = ax[1, 1]
    x = np.arange(NL)
    for cond, c, lab in (("P3_nonuniform_s75", "#7b3294", "P3 75%"), ("P3_nonuniform_s50", "#008837", "P3 50% (α=0)")):
        a.plot(x, block_mean(res[cond]["allocation_map"]), marker="o", ms=4, color=c, label=lab)
    for t, c in ((0.75, "#7b3294"), (0.50, "#008837")):
        a.axhline(t, color=c, ls=":", lw=1.2)
    a.axhspan(0.85, 0.9, color="grey", alpha=0.2)
    a.axhspan(0.0, 0.10, color="grey", alpha=0.2, label="outside bounds [0.10, 0.85]")
    a.set_ylim(0.0, 0.9)
    a.set_xlabel("Transformer block")
    a.set_ylabel("Mean sparsity in block (weight-weighted)")
    a.set_title("(e) Per-block sparsity vs. global target (dotted)", loc="left")
    a.grid(True, alpha=0.3)
    a.legend(loc="lower right")

    # (f) scatter
    a = ax[1, 2]
    sens = ps[s75["measure"]]
    cm = plt.get_cmap("tab10")
    for i, p in enumerate(PROJS):
        ks = [k for k in alloc if k.endswith(p)]
        a.scatter([sens[k] for k in ks], [alloc[k] for k in ks], s=20, color=cm(i), label=p)
    ks = list(alloc)
    rho = spearmanr([sens[k] for k in ks], [alloc[k] for k in ks])[0]
    rho_other = spearmanr([ps["absolute" if s75["measure"] == "relative" else "relative"][k] for k in ks],
                          [alloc[k] for k in ks])[0]
    a.set_xscale("log")
    a.axhline(0.85, color="grey", ls="--", lw=1)
    a.text(0.02, 0.04, f"selected probe ({s75['measure']}): Spearman ρ = {rho:.2f}\n"
                       f"other probe vs same map: ρ = {rho_other:.2f}\n"
                       f"{sum(1 for v in alloc.values() if v >= 0.849)} units at the 0.85 cap",
           transform=a.transAxes, fontsize=8.5, bbox=dict(fc="white", ec="0.7"))
    a.set_xlabel(f"Sensitivity, {s75['measure']} probe (log)")
    a.set_ylabel("Assigned sparsity (P3 75%)")
    a.set_title("(f) Sensitivity → allocation, per projection", loc="left")
    a.grid(True, alpha=0.3)
    a.legend(ncol=2, loc="upper right", fontsize=7.5)
    save(fig, "task1_p3_sensitivity_allocation")


def q3_figure(res, qs, sel):
    fig, ax = plt.subplots(2, 3, figsize=(18, 9.5), constrained_layout=True)
    ab = mat({k: v["4"] for k, v in qs["absolute"].items()})
    rel = mat({k: v["4"] for k, v in qs["relative"].items()})
    heat(ax[0, 0], ab, "(a) Probe 1: AWQ INT4 absolute output error", "error per token (log)", fig,
         LogNorm(np.nanmin(ab), np.nanmax(ab)))
    heat(ax[0, 1], rel, "(b) Probe 2: AWQ INT4 relative output error", "‖Y−Ŷ‖²/‖Y‖² (log)", fig,
         LogNorm(np.nanmin(rel), np.nanmax(rel)))

    # (c) dev selection: both probes at both budgets
    a = ax[0, 2]
    budgets = [("Q3_mixed_match_int4", "INT4 budget"), ("Q3_mixed_match_int3", "INT3 budget")]
    w = 0.36
    for j, meas in enumerate(("absolute", "relative")):
        vals, labels = [], []
        for i, (c, lab) in enumerate(budgets):
            cand = next(x for x in sel[c]["candidates"] if x["measure"] == meas)
            chosen = sel[c]["selected"]["measure"] == meas
            bar = a.bar(i + (j - 0.5) * w, cand["dev_nll"], w, color=["#d62728", "#1f77b4"][j],
                        edgecolor="black" if chosen else "none", linewidth=2 if chosen else 0,
                        label=f"{meas} probe" if i == 0 else None)
            h = cand["bit_histogram"]
            a.text(bar[0].get_x() + w / 2, cand["dev_nll"] + 0.04,
                   ("✓ selected\n" if chosen else "") + "/".join(str(h.get(str(b), 0)) for b in BITS),
                   ha="center", va="bottom", fontsize=7.5)
    a.set_xticks([0, 1], [b[1] for b in budgets])
    a.set_ylabel("Dev-split NLL (32×512 C4)")
    a.set_ylim(2.0, 5.0)
    a.set_title("(c) Probe chosen per budget (labels: #units at 2/3/4/8 bits)", loc="left")
    a.legend(loc="upper left")
    a.grid(True, axis="y", alpha=0.3)

    cmap = ListedColormap(BIT_COLORS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    for a, (c, lab) in zip((ax[1, 0], ax[1, 1]), budgets):
        m = sel[c]["selected"]["measure"]
        idx = {k: BITS.index(v) for k, v in res[c]["bit_allocation_map"].items()}
        heat(a, mat(idx), f"({'d' if a is ax[1, 0] else 'e'}) Q3 bit map, {lab} ({m} probe)",
             "assigned bits", fig, norm, cmap=cmap, ticks=[0, 1, 2, 3]).set_ticklabels(["2", "3", "4", "8"])

    # (f) byte share per bit width
    a = ax[1, 2]
    rows = [("Q2 INT4 (uniform)", {4: 1.0}), ("Q3 @ INT4 budget", None), ("Q2 INT3 (uniform)", {3: 1.0}),
            ("Q3 @ INT3 budget", None)]
    conds = iter(["Q3_mixed_match_int4", "Q3_mixed_match_int3"])
    for i, (lab, share) in enumerate(rows):
        if share is None:
            bm = res[next(conds)]["bit_allocation_map"]
            tot = sum(numel(k) * b for k, b in bm.items())
            share = {b: sum(numel(k) * b for k, v in bm.items() if v == b) / tot for b in BITS}
        left = 0.0
        for b, col in zip(BITS, BIT_COLORS):
            v = share.get(b, 0.0)
            a.barh(i, v * 100, left=left, color=col, label=f"{b}-bit" if i == 1 else None)
            if v > 0.06:
                a.text(left + v * 50, i, f"{v * 100:.0f}%", ha="center", va="center", fontsize=8, color="white")
            left += v * 100
    a.set_yticks(range(len(rows)), [r[0] for r in rows])
    a.invert_yaxis()
    a.set_xlabel("Share of eligible-weight payload bytes (%)")
    sa = load("sensitivity_allocation.json")["Q3"] if (R / "sensitivity_allocation.json").exists() else None
    if sa:
        a.text(0.0, -0.17, "Spearman ρ(bits, gain per byte 3→4): "
               f"INT4 {sa['Q3_mixed_match_int4']['corr_marginal_gain_per_byte_3to4_vs_bits']['spearman_rho']:.2f}, "
               f"INT3 {sa['Q3_mixed_match_int3']['corr_marginal_gain_per_byte_3to4_vs_bits']['spearman_rho']:.2f};  "
               "ρ(bits, INT4 sensitivity): "
               f"{sa['Q3_mixed_match_int4']['corr_sensitivity_at_4bit_vs_bits']['spearman_rho']:.2f}, "
               f"{sa['Q3_mixed_match_int3']['corr_sensitivity_at_4bit_vs_bits']['spearman_rho']:.2f}",
               transform=a.transAxes, fontsize=8)
    a.set_title("(f) Where the byte budget goes (same total bytes as Q2)", loc="left")
    a.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.24))
    save(fig, "task1_q3_sensitivity_allocation")


def main():
    F.mkdir(exist_ok=True)
    res = load("all_results.json")
    p3_figure(res, load("pruning_sensitivity_full.json"), load("p3_dev_selection.json"))
    q3_figure(res, load("quant_sensitivity_full.json"), load("q3_dev_selection.json"))




def compact_figure():
    """One-row summary for report 3.5-3.6: where adaptive allocation puts the budget, and whether it helps."""
    res = load("all_results.json")
    ps = load("pruning_sensitivity_full.json")
    ci = load("bootstrap_ci.json")
    p3sel = load("p3_dev_selection.json")["s75"]["selected"]
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.3), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1.25, 1.1, 1, 1]})
    cm = plt.get_cmap("tab10")

    # (a) P3 75% allocation
    a = ax[0]
    alloc = res["P3_nonuniform_s75"]["allocation_map"]
    sens = ps[p3sel["measure"]]
    for i, p in enumerate(PROJS):
        ks = [k for k in alloc if k.endswith(p)]
        a.scatter([sens[k] for k in ks], [alloc[k] for k in ks], s=16, color=cm(i), label=p)
    a.axhline(0.75, color="black", ls="--", lw=1.2, label="P2 uniform 75%")
    a.axhline(0.85, color="grey", ls=":", lw=1, label="upper bound 0.85")
    rho = spearmanr([sens[k] for k in alloc], [alloc[k] for k in alloc])[0]
    a.set_xscale("log")
    a.set_xlabel(f"Pruning sensitivity ({p3sel['measure']} probe, log)")
    a.set_ylabel("Assigned sparsity")
    a.set_title(f"(a) P3 75%: sensitivity → sparsity (ρ = {rho:.2f})", loc="left")
    a.grid(True, alpha=0.3)
    a.legend(ncol=2, fontsize=7.5, loc="lower left")

    # (b) Q3 mean bits by projection
    a = ax[1]
    x = np.arange(len(PROJS))
    for j, (c, lab, col, ref) in enumerate((("Q3_mixed_match_int4", "Q3 @ INT4 budget", "#2166ac", 4),
                                             ("Q3_mixed_match_int3", "Q3 @ INT3 budget", "#ef8a62", 3))):
        bm = res[c]["bit_allocation_map"]
        means = [np.mean([v for k, v in bm.items() if k.endswith(p)]) for p in PROJS]
        a.bar(x + (j - 0.5) * 0.38, means, 0.38, color=col, label=lab)
        a.axhline(ref, color=col, ls="--", lw=1.2, label=f"Q2 uniform {ref}-bit")
    a.set_xticks(x, [p.replace("_proj", "") for p in PROJS])
    a.set_ylabel("Mean assigned bits (over 28 blocks)")
    a.set_ylim(0, 10)
    a.set_yticks([0, 2, 3, 4, 6, 8])
    a.set_title("(b) Q3: bits by projection type", loc="left")
    a.grid(True, axis="y", alpha=0.3)
    a.legend(fontsize=7.5, ncol=2, loc="upper left")

    pairs = [("P3_vs_P2_75", "P3−P2\n75%"), ("Q3_vs_Q2_int4", "Q3−Q2\nINT4"), ("Q3_vs_Q2_int3", "Q3−Q2\nINT3")]
    # (c) NLL differences
    a = ax[2]
    for j, (suite, col, mk) in enumerate((("wikitext", "#1b9e77", "o"), ("c4", "#7570b3", "s"))):
        for i, (k, _) in enumerate(pairs):
            d = ci[f"{k}_{suite}_ppl"]
            m, lo, hi = d["mean_diff_pooled_nll"], d["ci_low_pooled_nll"], d["ci_high_pooled_nll"]
            a.errorbar(i + (j - 0.5) * 0.25, m, yerr=[[m - lo], [hi - m]], fmt=mk, color=col, capsize=4, ms=7,
                       label=("WikiText-2" if suite == "wikitext" else "C4") if i == 0 else None)
    a.axhline(0, color="black", lw=1)
    a.set_xticks(range(3), [p[1] for p in pairs])
    a.set_xlim(-0.5, 2.5)
    a.set_ylabel("Δ pooled NLL (nats/token, 95% CI)\n< 0: adaptive better")
    a.set_title("(c) Likelihood: adaptive − uniform", loc="left")
    a.grid(True, axis="y", alpha=0.3)
    a.legend(fontsize=8)

    # (d) HellaSwag
    a = ax[3]
    for i, (k, _) in enumerate(pairs):
        d = ci[f"{k}_hellaswag_acc_norm"]
        m, lo, hi = 100 * d["mean_diff"], 100 * d["ci_low"], 100 * d["ci_high"]
        a.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color="#d95f02", capsize=4, ms=7,
                   mfc="white" if d["samples"] == 512 else "#d95f02")
        a.annotate(f"n = {d['samples']:,}", (i, hi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8)
    a.axhline(0, color="black", lw=1)
    a.set_xticks(range(3), [p[1] for p in pairs])
    a.set_xlim(-0.5, 2.5)
    a.set_ylabel("Δ HellaSwag acc_norm (pp, paired 95% CI)\n> 0: adaptive better")
    a.set_ylim(a.get_ylim()[0], a.get_ylim()[1] + 1.2)
    a.set_title("(d) Downstream: adaptive − uniform", loc="left")
    a.grid(True, axis="y", alpha=0.3)
    save(fig, "task1_adaptive_vs_uniform")


if __name__ == "__main__":
    main()
    compact_figure()
