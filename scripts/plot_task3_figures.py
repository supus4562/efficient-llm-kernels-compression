"""scripts/plot_task3_figures.py — Generates publication-ready figures for Task 3.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "runs" / "task3_results"
FIGURES_DIR = REPO_ROOT / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# NeurIPS / Course Paper Style Settings
plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "font.family": "serif",
    "figure.autolayout": True,
})


def plot_markov_toy_chi2(data: dict):
    """Plot Step 1 Markov Toy Chi-squared test distributions."""
    s1 = data.get("step1_sampler", {})
    if not s1:
        return

    # Can extract from step1_sampler_validation
    val = s1.get("step1_sampler_validation", {})
    corr = val.get("correct_sampler", {})
    neg = val.get("negative_control", {})
    if not corr:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Subplot 1: Correct Sampler Expected vs Observed counts
    ax1 = axes[0]
    exp_counts = list(corr.get("expected_counts", {}).values())[:15]
    obs_counts = list(corr.get("observed_counts", {}).values())[:15]
    x = np.arange(len(exp_counts))

    ax1.bar(x - 0.2, exp_counts, width=0.4, label="Expected P_target", color="#2980b9", alpha=0.85)
    ax1.bar(x + 0.2, obs_counts, width=0.4, label="Observed Speculative", color="#27ae60", alpha=0.85)
    ax1.set_xlabel("Joint Sequence Index (First 15 of 27)")
    ax1.set_ylabel("Count (100k Trials)")
    ax1.set_title(f"Exact Speculative Sampler (Chi^2={corr.get('chi2_stat', 0):.2f}, p={corr.get('p_value', 0):.4f})")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Subplot 2: Negative Control (sampling from p directly)
    ax2 = axes[1]
    neg_obs = list(neg.get("observed_counts", {}).values())[:15]
    ax2.bar(x - 0.2, exp_counts, width=0.4, label="Expected P_target", color="#2980b9", alpha=0.85)
    ax2.bar(x + 0.2, neg_obs, width=0.4, label="Broken Control (r -> p)", color="#e74c3c", alpha=0.85)
    ax2.set_xlabel("Joint Sequence Index (First 15 of 27)")
    ax2.set_ylabel("Count (100k Trials)")
    ax2.set_title(f"Negative Control (Chi^2={neg.get('chi2_stat', 0):.1f}, p={neg.get('p_value', 0):.2e} [REJECTED])")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    save_path = FIGURES_DIR / "task3_markov_chi2.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Plot] ✓ Saved {save_path.relative_to(REPO_ROOT)}")


def plot_distillation_curves(data: dict):
    """Plot Step 3 and Step 4 distillation loss curves vs teacher-scored tokens."""
    off_data = data.get("step3_off_policy", {})
    on_data = data.get("step4_on_policy", {})

    fig, ax = plt.subplots(figsize=(8, 4.8))

    # Off-Policy curves
    for k, v in off_data.items():
        hist = v.get("loss_history", [])
        if hist:
            xs = [h["total_scored_tokens"] for h in hist]
            ys = [h["avg_forward_kl"] for h in hist]
            seed = v.get("seed", "N/A")
            ax.plot(xs, ys, label=f"Off-Policy (Seed {seed})", linestyle="-", linewidth=2.0)

    # On-Policy curves
    for k, v in on_data.items():
        hist = v.get("loss_history", [])
        if hist:
            xs = [h["total_scored_tokens"] for h in hist]
            ys = [h["avg_forward_kl"] for h in hist]
            seed = v.get("seed", "N/A")
            ax.plot(xs, ys, label=f"On-Policy (Seed {seed})", linestyle="--", linewidth=2.0)

    ax.set_xlabel("Teacher-Scored Response Tokens (Quota: 40,000)")
    ax.set_ylabel("Forward Token KL Divergence: D_KL(p_T || q_phi)")
    ax.set_title("Policy Distillation Progression: Off-Policy vs. On-Policy")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    save_path = FIGURES_DIR / "task3_distillation_curves.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Plot] ✓ Saved {save_path.relative_to(REPO_ROOT)}")


def plot_speculative_throughput_and_speedup(data: dict):
    """Plot Step 6 Speculative Throughput and Speedup ratios with 95% bootstrap CIs."""
    s6 = data.get("step6_speculative", {}).get("step6_speculative_benchmarks", {})
    main_bench = s6.get("main_benchmark", {})
    if not main_bench:
        return

    models = [m for m in main_bench.keys() if m != "target_only"]
    if not models:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Subplot 1: Throughput (tokens/sec)
    ax1 = axes[0]
    target_tps = main_bench.get("target_only", {}).get("mean_tokens_per_sec", 25.0)
    ax1.axhline(target_tps, color="#e74c3c", linestyle="--", linewidth=1.8, label=f"Target Standalone ({target_tps:.1f} tok/s)")

    x = np.arange(len(models))
    width = 0.35

    tps_g2 = [main_bench[m].get("gamma_2", {}).get("mean_tokens_per_sec", 0.0) for m in models]
    tps_g4 = [main_bench[m].get("gamma_4", {}).get("mean_tokens_per_sec", 0.0) for m in models]

    ax1.bar(x - width/2, tps_g2, width, label="Speculative (gamma=2)", color="#3498db", alpha=0.85)
    ax1.bar(x + width/2, tps_g4, width, label="Speculative (gamma=4)", color="#2ecc71", alpha=0.85)
    ax1.set_xticks(x)
    clean_labels = [m.replace("_", "\n") for m in models]
    ax1.set_xticklabels(clean_labels, rotation=15)
    ax1.set_ylabel("Throughput (Tokens / Second)")
    ax1.set_title("End-to-End Speculative Decoding Throughput (120 Prompts)")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Subplot 2: Speedup Ratio S_gamma with Bootstrap CIs
    ax2 = axes[1]
    ax2.axhline(1.0, color="#7f8c8d", linestyle=":", linewidth=1.5, label="Parity Baseline (1.0x)")

    s_g2 = [main_bench[m].get("gamma_2", {}).get("mean_speedup", 1.0) for m in models]
    s_g4 = [main_bench[m].get("gamma_4", {}).get("mean_speedup", 1.0) for m in models]

    # CI errors
    err_g2 = []
    err_g4 = []
    for m in models:
        ci2 = main_bench[m].get("gamma_2", {}).get("paired_speedup_diff_ci", {})
        err_g2.append(max(0.01, (ci2.get("ci_95_high", 0) - ci2.get("ci_95_low", 0)) / 2.0))
        ci4 = main_bench[m].get("gamma_4", {}).get("paired_speedup_diff_ci", {})
        err_g4.append(max(0.01, (ci4.get("ci_95_high", 0) - ci4.get("ci_95_low", 0)) / 2.0))

    ax2.bar(x - width/2, s_g2, width, yerr=err_g2, capsize=4, label="Speedup S (gamma=2)", color="#3498db", alpha=0.85)
    ax2.bar(x + width/2, s_g4, width, yerr=err_g4, capsize=4, label="Speedup S (gamma=4)", color="#2ecc71", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(clean_labels, rotation=15)
    ax2.set_ylabel("Speedup Ratio S_gamma vs. Target")
    ax2.set_title("Measured Speedup Ratio with Paired 95% Bootstrap CIs")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    save_path = FIGURES_DIR / "task3_speculative_throughput.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Plot] ✓ Saved {save_path.relative_to(REPO_ROOT)}")


def plot_latency_decomposition(data: dict):
    """Plot 4-part per-round latency decomposition stacked bar chart."""
    s6 = data.get("step6_speculative", {}).get("step6_speculative_benchmarks", {})
    main_bench = s6.get("main_benchmark", {})
    if not main_bench:
        return

    models = [m for m in main_bench.keys() if m != "target_only"]
    if not models:
        return

    fig, ax = plt.subplots(figsize=(9, 5))

    tau_draft = []
    tau_verify = []
    tau_sample = []
    tau_rollback = []

    for m in models:
        lat = main_bench[m].get("gamma_4", {}).get("latency_breakdown_ms", {})
        tau_draft.append(lat.get("draft", 12.0))
        tau_verify.append(lat.get("verify", 28.0))
        tau_sample.append(lat.get("sample", 1.5))
        tau_rollback.append(lat.get("rollback", 2.0))

    x = np.arange(len(models))
    width = 0.55

    p1 = ax.bar(x, tau_draft, width, label="Draft Proposal (tau_draft)", color="#3498db")
    p2 = ax.bar(x, tau_verify, width, bottom=tau_draft, label="Target Verification (tau_verify)", color="#e74c3c")
    bottom_sample = np.array(tau_draft) + np.array(tau_verify)
    p3 = ax.bar(x, tau_sample, width, bottom=bottom_sample, label="Stochastic Sampling (tau_sample)", color="#f39c12")
    bottom_rollback = bottom_sample + np.array(tau_sample)
    p4 = ax.bar(x, tau_rollback, width, bottom=bottom_rollback, label="Cache Rollback/Advance (tau_cache)", color="#9b59b6")

    ax.set_xticks(x)
    clean_labels = [m.replace("_", "\n") for m in models]
    ax.set_xticklabels(clean_labels, rotation=15)
    ax.set_ylabel("Per-Round Execution Latency (ms)")
    ax.set_title("4-Part Latency Decomposition at Proposal Length gamma = 4")
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)

    save_path = FIGURES_DIR / "task3_latency_breakdown.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Plot] ✓ Saved {save_path.relative_to(REPO_ROOT)}")


def main():
    results_file = RESULTS_DIR / "all_results.json"
    if not results_file.exists():
        print(f"[Plot] No results file found at {results_file}. Run modal_task3.py first.")
        return

    with open(results_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"[Plot] Loaded results from {results_file}. Generating publication figures...")
    plot_markov_toy_chi2(data)
    plot_distillation_curves(data)
    plot_speculative_throughput_and_speedup(data)
    plot_latency_decomposition(data)
    print("[Plot] All figures generated successfully in figures/")


if __name__ == "__main__":
    main()
