#!/usr/bin/env python3
"""scripts/make_task1_appendix_extras.py — data-only appendix tables for the Task 1 report (no GPU, no prose).

Writes docs/task1_appendix_extras.tex with:
  tab:task1-app-quantizer      Q1/Q2/Q3 quantizer and storage conventions (task1/quantizers.py, packed_storage.py,
                               allocation.py; AWQ rescaling error and scale storage from all_results.json)
  tab:task1-app-p3-map         P3 75% numel-weighted sparsity by projection and by block (sensitivity_allocation.json)
  tab:task1-app-jaccard        P1/P2 pruned-set Jaccard by projection at 25/50/75% (mask_overlap.json)
  tab:task1-app-p3-dev         P3 dev-split candidates: probe x alpha -> dev NLL (p3_dev_selection.json)
  tab:task1-app-q3-dev         Q3 dev-split candidates: probe x budget -> dev NLL and units at 2/3/4/8 bits
                               (q3_dev_selection.json)
  tab:task1-app-timing         calibration, dev-selection and per-condition compression time
                               (calibration_time.json, p3/q3_dev_selection.json, all_results.json)
Usage: python scripts/make_task1_appendix_extras.py
"""

from __future__ import annotations

import json
from pathlib import Path

R = Path("runs/task1_results")
OUT = Path("docs/task1_appendix_extras.tex")
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def tt(name: str) -> str:
    return name.replace("_", "\\_")


def load(name: str):
    return json.loads((R / name).read_text())


def quantizer_table(res) -> str:
    err = res["Q2_awq_int4"]["awq_fp_rescaling_max_rel_output_error"]
    rows = [
        ("Group size", "128 along input columns", "same", "same"),
        ("Bit widths", "8, 4, 3", "8, 4, 3", "per projection from $\\{2,3,4,8\\}$"),
        ("Rounding", "round to nearest", "same", "same"),
        ("Scale", "$s=(w_{\\max}-w_{\\min})/(2^b-1)$, FP16 per group", "same", "same"),
        ("Zero-point", "$z=\\mathrm{round}(-w_{\\min}/s)$, not clamped, FP16 per group", "same", "same"),
        ("Codes", "$\\mathrm{clip}(\\mathrm{round}(w/s)+z,\\,0,\\,2^b-1)$", "same", "same"),
        ("Packed bytes", "$\\lceil n b/8\\rceil$ payload + 4\\,B per group", "+ 2\\,B per input channel", "same as Q2"),
        ("Channel scales", "---", "$s_x=\\overline{|X|}^{\\alpha}$, normalised to mean 1", "same as Q2"),
        ("$\\alpha$ grid", "---", "$\\{0,0.2,0.4,0.6,0.8,1.0\\}$ per projection, min.\\ calib.\\ error", "same as Q2"),
        ("Inverse scales", "---", "not folded; FP16 per input channel, counted", "same as Q2"),
        ("FP rescaling check", "---", f"max rel.\\ output error {err:.2e}", "---"),
        ("Allocation", "uniform", "uniform", "greedy from 2 bits, max error drop per added byte, $\\le$ Q2 bytes"),
        ("Not reproduced", "---", "clip search, scale folding, shared scales for q/k/v and gate/up, fused kernels", "---"),
    ]
    body = "\n".join(f"{a} & {b} & {c} & {d} \\\\" for a, b, c, d in rows)
    return f"""\\begin{{table}}[H]
\\centering\\small
\\caption{{Task 1 quantizer and storage conventions.}}
\\label{{tab:task1-app-quantizer}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{p{{0.16\\linewidth}}p{{0.26\\linewidth}}p{{0.26\\linewidth}}p{{0.24\\linewidth}}}}
\\toprule
Setting & Q1 & Q2 & Q3 \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def p3_map_table(alloc) -> str:
    p = alloc["P3"]["P3_nonuniform_s75"]
    proj = p["sparsity_by_projection_numel_weighted"]
    blk = p["sparsity_by_block_numel_weighted"]
    head = " & ".join(tt(x) for x in PROJ)
    prow = " & ".join(f"{proj[x]:.3f}" for x in PROJ)
    n = len(blk)
    half = (n + 1) // 2
    brows = []
    for lo in (0, half):
        ids = [str(i) for i in range(lo, min(lo + half, n))]
        brows.append(("Block & " + " & ".join(ids) + " \\\\", "Sparsity & " + " & ".join(f"{blk[i]:.3f}" for i in ids) + " \\\\"))
    btab = "\n\\midrule\n".join(a + "\n" + b for a, b in brows)
    return f"""\\begin{{table}}[H]
\\centering\\small
\\caption{{P3 at 75\\% sparsity (relative probe, $\\alpha=0.05$): numel-weighted sparsity by projection and by block.
Range {p['sparsity_min']:.3f}--{p['sparsity_max']:.3f}; {p['units_at_upper_bound_0.85']} of 196 units at the 0.85 cap, {p['units_at_lower_bound_0.10']} at 0.10.}}
\\label{{tab:task1-app-p3-map}}
\\begin{{tabular}}{{lrrrrrrr}}
\\toprule
Projection & {head} \\\\
\\midrule
Sparsity & {prow} \\\\
\\bottomrule
\\end{{tabular}}

\\vspace{{4pt}}
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{l{'r' * half}}}
\\toprule
{btab}
\\bottomrule
\\end{{tabular}}}}
\\end{{table}}
"""


def jaccard_table(mo) -> str:
    s = mo["summary_by_sparsity"]
    keys = sorted(s, key=float)
    head = " & ".join(f"{float(k) * 100:.0f}\\%" for k in keys)
    rows = [f"{tt(p)} & " + " & ".join(f"{s[k]['by_projection'][p]['mean_jaccard']:.2f}" for k in keys) + " \\\\" for p in PROJ]
    rows.append("\\midrule\nAll & " + " & ".join(f"{s[k]['mean_jaccard_all']:.2f}" for k in keys) + " \\\\")
    body = "\n".join(rows)
    return f"""\\begin{{table}}[H]
\\centering\\small
\\caption{{Jaccard overlap of P1 (magnitude) and P2 (Wanda) pruned sets, mean over blocks.}}
\\label{{tab:task1-app-jaccard}}
\\begin{{tabular}}{{lrrr}}
\\toprule
Projection & {head} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def p3_dev_table(p3) -> str:
    alphas = sorted({c["alpha"] for t in p3.values() for c in t["candidates"]})
    head = " & ".join(f"$\\alpha={a:g}$" for a in alphas)
    rows = []
    for tgt, lab in (("s50", "50\\%"), ("s75", "75\\%")):
        sel = p3[tgt]["selected"]
        for m in ("relative", "absolute"):
            cells = []
            for a in alphas:
                c = [x for x in p3[tgt]["candidates"] if x["measure"] == m and x["alpha"] == a]
                if not c and a == 0.0:
                    cells.append("(= rel.)")
                elif not c:
                    cells.append("---")
                else:
                    v = f"{c[0]['dev_nll']:.3f}"
                    if m == sel["measure"] and a == sel["alpha"]:
                        v = f"\\textbf{{{v}}}"
                    cells.append(v)
            rows.append(f"{lab} & {m} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    body = "\n".join(rows[:-1])
    return f"""\\begin{{table}}[H]
\\centering\\small
\\caption{{P3 candidates on the C4 development split: mean token NLL; bold = selected.}}
\\label{{tab:task1-app-p3-dev}}
\\begin{{tabular}}{{ll{'r' * len(alphas)}}}
\\toprule
Target & Probe & {head} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def q3_dev_table(q3) -> str:
    rows = []
    for key, lab in (("Q3_mixed_match_int4", "INT4"), ("Q3_mixed_match_int3", "INT3")):
        sel = q3[key]["selected"]["measure"]
        for c in q3[key]["candidates"]:
            h = c["bit_histogram"]
            v = f"{c['dev_nll']:.3f}"
            if c["measure"] == sel:
                v = f"\\textbf{{{v}}}"
            rows.append(f"{lab} & {c['measure']} & {v} & " + " & ".join(str(h.get(str(b), h.get(b, 0))) for b in (2, 3, 4, 8)) + " \\\\")
    body = "\n".join(rows)
    return f"""\\begin{{table}}[H]
\\centering\\small
\\caption{{Q3 candidates on the C4 development split: mean token NLL and number of the 196 units at each bit width; bold = selected.}}
\\label{{tab:task1-app-q3-dev}}
\\begin{{tabular}}{{llrrrrr}}
\\toprule
Budget & Probe & Dev NLL & 2-bit & 3-bit & 4-bit & 8-bit \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def timing_table(res, p3, q3, cal) -> str:
    one_off = [
        ("Calibration pass (shared)", cal["calibration_seconds"]),
        ("P3 dev selection, 50\\%", p3["s50"]["selection_seconds"]),
        ("P3 dev selection, 75\\%", p3["s75"]["selection_seconds"]),
        ("Q3 dev selection, INT4", q3["Q3_mixed_match_int4"]["selection_seconds"]),
        ("Q3 dev selection, INT3", q3["Q3_mixed_match_int3"]["selection_seconds"]),
    ]
    comp = [(k, v["compression_seconds"]) for k, v in res.items() if "compression_seconds" in v]
    left = "\n".join(f"{a} & {b:.1f} \\\\" for a, b in one_off)
    right = "\n".join(f"{tt(a)} & {b:.2f} \\\\" for a, b in comp)
    return f"""\\begin{{table}}[H]
\\centering\\small
\\caption{{Task 1 wall-clock times (s) on the A10G: one-off calibration and dev selection (left), compression per condition (right).}}
\\label{{tab:task1-app-timing}}
\\begin{{tabular}}{{lr}}
\\toprule
Step & Time (s) \\\\
\\midrule
{left}
\\bottomrule
\\end{{tabular}}\\hfill
\\begin{{tabular}}{{lr}}
\\toprule
Condition & Compress (s) \\\\
\\midrule
{right}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def main():
    res = load("all_results.json")
    alloc = load("sensitivity_allocation.json")
    mo = load("mask_overlap.json")
    p3 = load("p3_dev_selection.json")
    q3 = load("q3_dev_selection.json")
    cal = load("calibration_time.json")
    parts = [
        "% Generated by scripts/make_task1_appendix_extras.py from runs/task1_results/*.json.\n",
        "\\subsection{Task 1: Quantizer Conventions}\n\\label{app:task1-quantizer}\n" + quantizer_table(res),
        "\\subsection{Task 1: P3 Sparsity Map}\n\\label{app:task1-p3-map}\n" + p3_map_table(alloc),
        "\\subsection{Task 1: Magnitude vs.\\ Wanda Overlap}\n\\label{app:task1-jaccard}\n" + jaccard_table(mo),
        "\\subsection{Task 1: Development-Split Selection}\n\\label{app:task1-dev}\n" + p3_dev_table(p3) + "\n" + q3_dev_table(q3),
        "\\subsection{Task 1: Timing}\n\\label{app:task1-timing}\n" + timing_table(res, p3, q3, cal),
    ]
    OUT.write_text("\n".join(parts))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
