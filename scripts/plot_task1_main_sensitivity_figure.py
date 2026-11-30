#!/usr/bin/env python3
"""scripts/plot_task1_main_sensitivity_figure.py — compact main-text sensitivity/allocation figure for Task 1.

One row, four columns (no GPU; reads runs/task1_results/*.json only):
  (a) P3 sensitivity: the probe selected on dev for P3 75% (Wanda 50% isolated-projection probe)
  (b) P3 75% final per-projection sparsity map
  (c) Q3 sensitivity: the probe selected on dev for each budget (INT4 budget: 4-bit score; INT3 budget: 3-bit score)
  (d) Q3 final bit maps at the INT4 and INT3 budgets
Columns (c) and (d) hold the two budgets stacked (top: INT4 budget, bottom: INT3 budget).

Writes figures/task1_sensitivity_maps_main.{pdf,png}.
Usage: python scripts/plot_task1_main_sensitivity_figure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm  # noqa: E402

from plot_task1_sensitivity_figures import BIT_COLORS, BITS, NL, PROJS, F, load, mat, save  # noqa: E402

SHORT = [p.replace("_proj", "") for p in PROJS]


def _heat(fig, ax, m, title, clabel, norm, cmap, ticks=None, ticklabels=None, xlabel=True):
    im = ax.imshow(m, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_yticks(range(len(PROJS)), SHORT)
    ax.set_xticks(range(0, NL, 6))
    if xlabel:
        ax.set_xlabel("Transformer block")
    else:
        ax.set_xticklabels([])
    ax.set_title(title, loc="left", fontsize=9.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, ticks=ticks)
    cb.set_label(clabel, fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    if ticklabels is not None:
        cb.set_ticklabels(ticklabels)
    return cb


def main():
    F.mkdir(exist_ok=True)
    res = load("all_results.json")
    ps = load("pruning_sensitivity_full.json")
    qs = load("quant_sensitivity_full.json")
    p3 = load("p3_dev_selection.json")["s75"]["selected"]
    q3 = load("q3_dev_selection.json")

    fig = plt.figure(figsize=(16, 3.9), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1])

    # (a) P3 probe
    a = fig.add_subplot(gs[:, 0])
    m = mat(ps[p3["measure"]])
    _heat(fig, a, m, f"(a) P3 sensitivity ({p3['measure']} probe,\nWanda 50%, one projection at a time)",
          "probe score (log)", LogNorm(m[m > 0].min(), m.max()), "viridis")

    # (b) P3 75% sparsity map
    a = fig.add_subplot(gs[:, 1])
    _heat(fig, a, mat(res["P3_nonuniform_s75"]["allocation_map"]),
          f"(b) P3 75% sparsity map (α = {p3['alpha']};\nbounds [0.10, 0.85])", "assigned sparsity",
          plt.Normalize(0.10, 0.85), "magma")

    # (c)/(d) Q3 probes and bit maps, one row per budget
    bit_cmap = ListedColormap(BIT_COLORS)
    bit_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], bit_cmap.N)
    for row, (cond, budget, bits) in enumerate((("Q3_mixed_match_int4", "INT4", "4"),
                                                ("Q3_mixed_match_int3", "INT3", "3"))):
        meas = q3[cond]["selected"]["measure"]
        last = row == 1
        a = fig.add_subplot(gs[row, 2])
        m = mat({k: v[bits] for k, v in qs[meas].items()})
        _heat(fig, a, m, f"({'c' if row == 0 else 'c′'}) Q3 sensitivity, {budget} budget\n({meas} probe, AWQ {bits}-bit)",
              "score (log)", LogNorm(m[m > 0].min(), m.max()), "viridis", xlabel=last)
        a = fig.add_subplot(gs[row, 3])
        idx = {k: BITS.index(v) for k, v in res[cond]["bit_allocation_map"].items()}
        _heat(fig, a, mat(idx), f"({'d' if row == 0 else 'd′'}) Q3 bit map, {budget} budget", "bits", bit_norm,
              bit_cmap, ticks=[0, 1, 2, 3], ticklabels=[str(b) for b in BITS], xlabel=last)

    save(fig, "task1_sensitivity_maps_main")


if __name__ == "__main__":
    main()
