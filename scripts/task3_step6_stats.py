#!/usr/bin/env python3
"""Offline (no-GPU) statistics for the Task 3 Step 6 rerun.

Reads runs/task3_results/step6_rerun_results.json (written by task3/step6_rerun.py) and writes
runs/task3_results/step6_rerun_stats.json plus flat CSV tables under runs/task3_results/step6_rerun_tables/.

Per-prompt values are first averaged over the two paired repetitions, then paired bootstrap 95%
intervals are taken by resampling the 120 prompts (10,000 resamples, seed 6304).

Usage:
    python scripts/task3_step6_stats.py [--in PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
N_BOOT = 10_000
SEED = 6304
LEN_BINS = [(1, 16, "1-16"), (17, 32, "17-32"), (33, 63, "33-63"), (64, 64, "64 (cap)")]
WORKLOADS = {"math": "math", "familiar": "familiar extraction", "shifted": "shifted extraction"}


def boot_ci(x, n_boot=N_BOOT, seed=SEED):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)), "n": int(len(x))}


def ratio_boot_ci(num, den, n_boot=N_BOOT, seed=SEED):
    """CI for sum(num)/sum(den), resampling prompts (pairs)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    r = num[idx].sum(1) / den[idx].sum(1)
    return {"value": float(num.sum() / den.sum()), "ci_low": float(np.percentile(r, 2.5)),
            "ci_high": float(np.percentile(r, 97.5)), "n": int(len(num))}


def workload(rec):
    return "math" if rec["domain"] == "math" else rec["split"]


def len_bin(n):
    for lo, hi, name in LEN_BINS:
        if lo <= n <= hi:
            return name
    return "other"


def s_hat(alpha, g, c, v):
    return (1 + sum(alpha ** j for j in range(1, g + 1))) / (g * c + v)


def break_even(g, c, v):
    a = np.linspace(0, 1, 100_001)
    num = 1 + sum(a ** j for j in range(1, g + 1))
    ok = a[num > g * c + v]
    return float(ok[0]) if len(ok) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(ROOT / "runs/task3_results/step6_rerun_results.json"))
    ap.add_argument("--out", default=str(ROOT / "runs/task3_results/step6_rerun_stats.json"))
    args = ap.parse_args()
    d = json.loads(Path(args.inp).read_text())
    out_path = Path(args.out)
    tab_dir = out_path.parent / (out_path.stem.replace("_stats", "") + "_tables")
    tab_dir.mkdir(parents=True, exist_ok=True)

    drafts, gammas, n_reps = d["config"]["drafts"], d["config"]["gammas"], d["config"]["repetitions"]
    blocks = d["blocks"]

    # spec[(draft, g)][rep] = {prompt_id: record}; tgt[(draft, g)][rep] = {prompt_id: record}
    spec, tgt = defaultdict(dict), defaultdict(dict)
    for b in blocks:
        key = (b["draft"], b["gamma"])
        spec[key][b["rep"]] = {r["id"]: r for r in b["speculative"]["per_prompt"]}
        tgt[key][b["rep"]] = {r["id"]: r for r in b["target_only"]["per_prompt"]}
    ids = [r["id"] for r in blocks[0]["speculative"]["per_prompt"]]
    meta = {r["id"]: r for r in blocks[0]["speculative"]["per_prompt"]}

    def per_prompt_mean(key, field, source=spec):
        """Per-prompt value averaged over reps, in prompt order."""
        return [float(np.mean([source[key][rep][i][field] for rep in source[key]])) for i in ids]

    stats = {"source": str(Path(args.inp).relative_to(ROOT)) if Path(args.inp).is_relative_to(ROOT) else args.inp,
             "bootstrap": {"resamples": N_BOOT, "seed": SEED, "unit": "prompt (values averaged over the paired reps first)"},
             "conditions": {}, "draft_vs_draft": {}, "by_workload": {}, "by_output_length": {},
             "acceptance_by_position": {}, "cost_model": {}, "rep_agreement": {}, "target_only_drift": {},
             "unmerged_vs_merged": {}, "merge_discrepancy": d.get("merge_discrepancy"),
             "param_counts": d.get("param_counts"), "weight_bytes_gb": d.get("weight_bytes_gb"),
             "load_and_merge_sec": d.get("load_and_merge_sec")}

    cond_rows = []
    for name in drafts:
        for g in gammas:
            key = (name, g)
            if key not in spec:
                continue
            all_spec = [r for rep in spec[key] for r in spec[key][rep].values()]
            all_tgt = [r for rep in tgt[key] for r in tgt[key][rep].values()]
            dec = defaultdict(list)
            for r in all_spec:
                for k, v in r["latency_decomposition"].items():
                    dec[k].append(v / max(r["output_tokens"], 1))
            c = {
                "n_prompts": len(ids), "n_reps": len(spec[key]),
                "spec_tokens_per_sec": boot_ci(per_prompt_mean(key, "tokens_per_sec")),
                "target_tokens_per_sec_adjacent": boot_ci(per_prompt_mean(key, "tokens_per_sec", tgt)),
                "throughput_ratio_per_prompt": boot_ci(per_prompt_mean(key, "throughput_ratio")),
                "accepted_over_examined": boot_ci(per_prompt_mean(key, "accepted_over_examined")),
                "accepted_over_proposed": boot_ci(per_prompt_mean(key, "accepted_over_proposed")),
                "pooled_accepted_over_examined": ratio_boot_ci(per_prompt_mean(key, "accepted"), per_prompt_mean(key, "examined")),
                "pooled_accepted_over_proposed": ratio_boot_ci(per_prompt_mean(key, "accepted"), per_prompt_mean(key, "proposed")),
                "mean_accepted_prefix_per_round": boot_ci(per_prompt_mean(key, "mean_accepted_prefix")),
                "target_passes_per_token": boot_ci(per_prompt_mean(key, "target_passes_per_token")),
                "draft_passes_per_token": boot_ci(per_prompt_mean(key, "draft_passes_per_token")),
                "output_tokens": boot_ci(per_prompt_mean(key, "output_tokens")),
                "target_only_output_tokens": boot_ci(per_prompt_mean(key, "new_tokens", tgt)),
                "spec_latency_sec": boot_ci(per_prompt_mean(key, "elapsed_sec")),
                "target_latency_sec": boot_ci(per_prompt_mean(key, "elapsed_sec", tgt)),
                "ms_per_output_token": {k: float(np.mean(v)) for k, v in dec.items()},
                "ms_per_prompt": {k: float(np.mean([r["latency_decomposition"][k] for r in all_spec]))
                                  for k in all_spec[0]["latency_decomposition"]},
                "eos_rate_spec": float(np.mean([r["eos_emitted"] for r in all_spec])),
                "truncated_rate_spec": float(np.mean([r["truncated_at_cap"] for r in all_spec])),
                "eos_rate_target": float(np.mean([r["eos_emitted"] for r in all_tgt])),
                "truncated_rate_target": float(np.mean([r["truncated_at_cap"] for r in all_tgt])),
                "peak_alloc_gb_all_resident": max(r["peak_alloc_gb"] for r in all_spec),
                "peak_increment_gb_spec": max(r.get("peak_increment_gb", float("nan")) for r in all_spec),
                "peak_increment_gb_target": max(r.get("peak_increment_gb", float("nan")) for r in all_tgt),
            }
            # Aggregate throughput ratio: (sum spec tokens / sum spec time) / (sum tgt tokens / sum tgt time)
            st = np.array([sum(spec[key][rp][i]["output_tokens"] for rp in spec[key]) for i in ids], float)
            ss = np.array([sum(spec[key][rp][i]["elapsed_sec"] for rp in spec[key]) for i in ids], float)
            tt = np.array([sum(tgt[key][rp][i]["new_tokens"] for rp in tgt[key]) for i in ids], float)
            ts = np.array([sum(tgt[key][rp][i]["elapsed_sec"] for rp in tgt[key]) for i in ids], float)
            rng = np.random.default_rng(SEED)
            bi = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
            agg = (st[bi].sum(1) / ss[bi].sum(1)) / (tt[bi].sum(1) / ts[bi].sum(1))
            c["aggregate_throughput_ratio"] = {"value": float((st.sum() / ss.sum()) / (tt.sum() / ts.sum())),
                                               "ci_low": float(np.percentile(agg, 2.5)),
                                               "ci_high": float(np.percentile(agg, 97.5))}
            wb = d.get("weight_bytes_gb", {})
            if "target" in wb and name in wb:
                c["standalone_peak_gb_spec"] = wb["target"] + wb[name] + c["peak_increment_gb_spec"]
                c["standalone_peak_gb_target_only"] = wb["target"] + c["peak_increment_gb_target"]
            stats["conditions"][f"{name}|gamma_{g}"] = c

            # Rep-to-rep agreement (per-prompt correlation and mean per rep)
            if len(spec[key]) >= 2:
                r0 = [spec[key][0][i]["tokens_per_sec"] for i in ids]
                r1 = [spec[key][1][i]["tokens_per_sec"] for i in ids]
                a0 = [spec[key][0][i]["accepted_over_examined"] for i in ids]
                a1 = [spec[key][1][i]["accepted_over_examined"] for i in ids]
                q0 = [spec[key][0][i]["throughput_ratio"] for i in ids]
                q1 = [spec[key][1][i]["throughput_ratio"] for i in ids]
                stats["rep_agreement"][f"{name}|gamma_{g}"] = {
                    "spec_tps_rep_means": [float(np.mean(r0)), float(np.mean(r1))],
                    "throughput_ratio_rep_means": [float(np.mean(q0)), float(np.mean(q1))],
                    "acceptance_rep_means": [float(np.mean(a0)), float(np.mean(a1))],
                    "rep1_minus_rep0_ratio": boot_ci(np.array(q1) - np.array(q0)),
                    "per_prompt_tps_corr": float(np.corrcoef(r0, r1)[0, 1]),
                }

            cond_rows.append({"draft": name, "gamma": g,
                              "spec_tps": c["spec_tokens_per_sec"]["mean"],
                              "target_tps": c["target_tokens_per_sec_adjacent"]["mean"],
                              "ratio_mean": c["throughput_ratio_per_prompt"]["mean"],
                              "ratio_lo": c["throughput_ratio_per_prompt"]["ci_low"],
                              "ratio_hi": c["throughput_ratio_per_prompt"]["ci_high"],
                              "agg_ratio": c["aggregate_throughput_ratio"]["value"],
                              "acc_examined": c["accepted_over_examined"]["mean"],
                              "acc_examined_lo": c["accepted_over_examined"]["ci_low"],
                              "acc_examined_hi": c["accepted_over_examined"]["ci_high"],
                              "acc_proposed": c["accepted_over_proposed"]["mean"],
                              "accepted_prefix": c["mean_accepted_prefix_per_round"]["mean"],
                              "target_passes_per_tok": c["target_passes_per_token"]["mean"],
                              "draft_passes_per_tok": c["draft_passes_per_token"]["mean"],
                              "out_tokens_spec": c["output_tokens"]["mean"],
                              "out_tokens_target": c["target_only_output_tokens"]["mean"],
                              **{f"ms_tok_{k}": v for k, v in c["ms_per_output_token"].items()},
                              "eos_spec": c["eos_rate_spec"], "trunc_spec": c["truncated_rate_spec"],
                              "eos_target": c["eos_rate_target"], "trunc_target": c["truncated_rate_target"],
                              "peak_gb_spec_standalone": c.get("standalone_peak_gb_spec"),
                              "peak_gb_target_standalone": c.get("standalone_peak_gb_target_only")})

            # Workload and output-length breakdowns (each run is one observation; length = its own output length)
            for group_fn, store, label in ((lambda r: WORKLOADS[workload(r)], stats["by_workload"], "workload"),
                                           (lambda r: len_bin(r["output_tokens"]), stats["by_output_length"], "bin")):
                groups = defaultdict(list)
                for r in all_spec:
                    groups[group_fn(r)].append(r)
                store[f"{name}|gamma_{g}"] = {
                    k: {"n_runs": len(v),
                        "accepted_over_examined": float(np.mean([r["accepted_over_examined"] for r in v])),
                        "accepted_over_proposed": float(np.mean([r["accepted_over_proposed"] for r in v])),
                        "pooled_accepted_over_examined": float(sum(r["accepted"] for r in v) / max(sum(r["examined"] for r in v), 1)),
                        "mean_accepted_prefix": float(np.mean([r["mean_accepted_prefix"] for r in v])),
                        "target_passes_per_token": float(np.mean([r["target_passes_per_token"] for r in v])),
                        "throughput_ratio": float(np.mean([r["throughput_ratio"] for r in v])),
                        "spec_tokens_per_sec": float(np.mean([r["tokens_per_sec"] for r in v])),
                        "mean_output_tokens": float(np.mean([r["output_tokens"] for r in v])),
                        "eos_rate": float(np.mean([r["eos_emitted"] for r in v]))}
                    for k, v in sorted(groups.items())}
            # Workload with prompt-level bootstrap CIs (reps averaged)
            for wl in WORKLOADS:
                sel = [j for j, i in enumerate(ids) if workload(meta[i]) == wl]
                acc = np.array(per_prompt_mean(key, "accepted_over_examined"))[sel]
                rat = np.array(per_prompt_mean(key, "throughput_ratio"))[sel]
                stats["by_workload"][f"{name}|gamma_{g}"][WORKLOADS[wl]].update(
                    {"acceptance_ci": boot_ci(acc), "throughput_ratio_ci": boot_ci(rat)})

            # Acceptance by proposal position (pooled counts)
            props = np.sum([r["positional_stats"]["proposals"] for r in all_spec], axis=0)
            accs = np.sum([r["positional_stats"]["accepts"] for r in all_spec], axis=0)
            stats["acceptance_by_position"][f"{name}|gamma_{g}"] = {
                f"pos_{p}": {"examined": int(props[p]), "accepted": int(accs[p]),
                             "rate": float(accs[p] / props[p]) if props[p] else None}
                for p in range(1, len(props))}

            # Cost model with this draft's measured c, v_gamma and acceptance
            cm = d.get("cost_model", {}).get(name)
            if cm:
                cc, v = cm["c"], cm["v_gamma"][f"gamma_{g}"]
                alpha = c["pooled_accepted_over_examined"]["value"]
                stats["cost_model"][f"{name}|gamma_{g}"] = {
                    "tau_d_ms": cm["tau_d_ms"], "tau_t_ms": cm["tau_t_ms"], "c": cc, "v_gamma": v,
                    "alpha_measured_pooled": alpha, "S_hat": s_hat(alpha, g, cc, v),
                    "S_measured_per_prompt_ratio": c["throughput_ratio_per_prompt"]["mean"],
                    "S_measured_aggregate": c["aggregate_throughput_ratio"]["value"],
                    "break_even_alpha": break_even(g, cc, v),
                    "S_hat_at_alpha_1": s_hat(1.0, g, cc, v)}

    # Draft-vs-draft paired comparisons (per prompt, reps averaged)
    metrics = {"spec_tokens_per_sec": "tokens_per_sec", "throughput_ratio": "throughput_ratio",
               "accepted_over_examined": "accepted_over_examined", "accepted_over_proposed": "accepted_over_proposed",
               "target_passes_per_token": "target_passes_per_token"}
    pairs = [(n, "original_draft") for n in drafts if n != "original_draft"]
    pairs += [("off_policy_seed6304", "on_policy_seed6304"), ("off_policy_seed6305", "on_policy_seed6305")]
    dvd_rows = []
    for g in gammas:
        for a, b in pairs:
            if (a, g) not in spec or (b, g) not in spec:
                continue
            res = {}
            for mname, f in metrics.items():
                diff = np.array(per_prompt_mean((a, g), f)) - np.array(per_prompt_mean((b, g), f))
                res[mname] = boot_ci(diff)
                dvd_rows.append({"gamma": g, "a": a, "b": b, "metric": mname, **res[mname]})
            stats["draft_vs_draft"][f"{a}_minus_{b}|gamma_{g}"] = res
        # Seed-averaged method comparisons
        groups = {"off_policy": ["off_policy_seed6304", "off_policy_seed6305"],
                  "on_policy": ["on_policy_seed6304", "on_policy_seed6305"], "original": ["original_draft"]}
        for a, b in (("off_policy", "original"), ("on_policy", "original"), ("off_policy", "on_policy")):
            if not all((n, g) in spec for n in groups[a] + groups[b]):
                continue
            res = {}
            for mname, f in metrics.items():
                va = np.mean([per_prompt_mean((n, g), f) for n in groups[a]], axis=0)
                vb = np.mean([per_prompt_mean((n, g), f) for n in groups[b]], axis=0)
                res[mname] = boot_ci(va - vb)
                dvd_rows.append({"gamma": g, "a": a + " (seed mean)", "b": b + (" (seed mean)" if b != "original" else ""),
                                 "metric": mname, **res[mname]})
            stats["draft_vs_draft"][f"{a}_seedmean_minus_{b}|gamma_{g}"] = res

    # Target-only drift across all blocks
    tps = [(b["rep"], b["order_index"], b["draft"], b["gamma"], b["target_first"], b["target_only"]["mean_tokens_per_sec"])
           for b in blocks]
    vals = np.array([t[-1] for t in tps])
    stats["target_only_drift"] = {"n_blocks": len(tps), "mean_tps": float(vals.mean()), "sd_tps": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                                  "cv": float(vals.std(ddof=1) / vals.mean()) if len(vals) > 1 else 0.0,
                                  "min_tps": float(vals.min()), "max_tps": float(vals.max()),
                                  "blocks": [dict(zip(["rep", "order_index", "draft", "gamma", "target_first", "mean_tps"], t)) for t in tps]}

    # Unmerged vs merged (same adapter, adjacent, ABBA)
    um = d.get("unmerged_timing", [])
    for g in gammas:
        rows = [u for u in um if u["gamma"] == g]
        if not rows:
            continue
        uids = [r["id"] for r in rows[0]["unmerged"]["per_prompt"]]

        def pm(kind, f):
            return np.array([np.mean([{r["id"]: r for r in u[kind]["per_prompt"]}[i][f] for u in rows]) for i in uids])

        def draft_ms_per_pass(kind):
            return np.array([np.mean([(lambda r: (r["latency_decomposition"]["tau_draft_ms"] + r["latency_decomposition"]["tau_rollback_ms"]) / max(r["draft_passes"] - 1, 1))(
                {r["id"]: r for r in u[kind]["per_prompt"]}[i]) for u in rows]) for i in uids])
        stats["unmerged_vs_merged"][f"gamma_{g}"] = {
            "adapter": rows[0]["adapter"], "n_reps": len(rows),
            "unmerged_tps": boot_ci(pm("unmerged", "tokens_per_sec")),
            "merged_tps": boot_ci(pm("merged", "tokens_per_sec")),
            "unmerged_minus_merged_tps": boot_ci(pm("unmerged", "tokens_per_sec") - pm("merged", "tokens_per_sec")),
            "unmerged_over_merged_tps": float(pm("unmerged", "tokens_per_sec").mean() / pm("merged", "tokens_per_sec").mean()),
            "draft_ms_per_decode_pass_unmerged": float(draft_ms_per_pass("unmerged").mean()),
            "draft_ms_per_decode_pass_merged": float(draft_ms_per_pass("merged").mean()),
            "acceptance_unmerged": float(pm("unmerged", "accepted_over_examined").mean()),
            "acceptance_merged": float(pm("merged", "accepted_over_examined").mean()),
        }
    if d.get("cost_model"):
        un = d["cost_model"].get(d["config"]["unmerged_adapter"] + "_unmerged")
        me = d["cost_model"].get(d["config"]["unmerged_adapter"])
        if un and me:
            stats["unmerged_vs_merged"]["single_step_tau_d_ms"] = {"unmerged": un["tau_d_ms"], "merged": me["tau_d_ms"],
                                                                   "c_unmerged": un["c"], "c_merged": me["c"]}

    out_path.write_text(json.dumps(stats, indent=1))

    def write_csv(name, rows):
        if not rows:
            return
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(tab_dir / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    write_csv("conditions.csv", cond_rows)
    write_csv("draft_vs_draft.csv", dvd_rows)
    write_csv("by_workload.csv", [{"condition": k, "workload": w, **{m: v for m, v in s.items() if not isinstance(v, dict)}}
                                  for k, ws in stats["by_workload"].items() for w, s in ws.items()])
    write_csv("by_output_length.csv", [{"condition": k, "length_bin": b, **s}
                                       for k, bs in stats["by_output_length"].items() for b, s in bs.items()])
    write_csv("acceptance_by_position.csv", [{"condition": k, "position": p, **s}
                                             for k, ps in stats["acceptance_by_position"].items() for p, s in ps.items()])
    write_csv("cost_model.csv", [{"condition": k, **s} for k, s in stats["cost_model"].items()])
    write_csv("param_counts.csv", [{"model": k, **s} for k, s in (stats["param_counts"] or {}).items()])
    write_csv("merge_discrepancy.csv", [{"adapter": k, **{m: v for m, v in s.items() if m != "prompt_ids"}}
                                        for k, s in (stats["merge_discrepancy"] or {}).items()])
    print(f"wrote {out_path} and {tab_dir}/")


if __name__ == "__main__":
    main()
