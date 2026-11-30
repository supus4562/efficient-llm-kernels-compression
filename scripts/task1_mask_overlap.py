"""scripts/task1_mask_overlap.py — RQ1: how magnitude (P1) and Wanda (P2) masks differ across sparsity and components.

For each eligible projection and s in {0.25, 0.50, 0.75}, using the SAME per-row exact top-k convention as
task1/pruners.py and the cached calibration statistics:
  jaccard_pruned            |pruned_P1 ∩ pruned_P2| / |pruned_P1 ∪ pruned_P2|
  frac_p2_pruned_also_p1    share of Wanda-pruned weights that magnitude pruning would also remove
  rel_err_p1, rel_err_p2    relative layer-output error of each mask on the calibration sample inputs
  err_ratio_p1_over_p2      how much worse the magnitude mask is for that projection
Also per projection: Spearman between |W| and |W|*||X_j|| (flattened, sub-sampled) and the
activation-norm dispersion max_j ||X_j|| / median_j ||X_j||, which is what makes the two rankings diverge.

Writes runs/task1_results/mask_overlap.json and figures/task1_mask_overlap.png. Needs the model weights
and GPU (runs in ~1-2 minutes on an A10G).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

# torch / task1 imports live inside the GPU functions so plot() runs without torch.

SPARSITIES = (0.25, 0.50, 0.75)


def spearman_flat(a, b, n: int = 200_000, seed: int = 6304) -> float:
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, a.numel(), (min(n, a.numel()),), generator=g).to(a.device)
    ra = a.flatten()[idx].float().argsort().argsort().float()
    rb = b.flatten()[idx].float().argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()))


def run(config, calib_stats_path: Path, out_path: Path | None = None) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM

    from task1.calibration import collect_calibration_statistics, load_c4_calibration_tokens
    from task1.pruners import get_eligible_linear_modules, per_row_keep_mask

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path, torch_dtype=torch.float16, device_map="cuda").eval()
    if calib_stats_path.exists():
        stats = torch.load(calib_stats_path, map_location="cpu", weights_only=False).to_host()
    else:
        toks = load_c4_calibration_tokens(config.base_data_dir / "public_locked/c4_calibration_locked.jsonl.gz",
                                          config.calibration_seq_count, config.calibration_seq_len)
        stats = collect_calibration_statistics(model, toks, config.eligible_projections, device="cuda").to_host()

    per_layer: Dict[str, Any] = {}
    with torch.no_grad():
        for name, lin in get_eligible_linear_modules(model, config.eligible_projections).items():
            w = lin.weight.data
            n_in = w.shape[1]
            xnorm = stats.get_l2_norm(name).to(w.device).float()
            mag = w.abs().float()
            wanda = mag * xnorm.unsqueeze(0)
            x = stats.sample_inputs[name].to(w.device).float()
            y = x @ w.float().t()
            yn = (y ** 2).sum().clamp_min(1e-12)
            rec: Dict[str, Any] = {
                "spearman_absW_vs_wanda": spearman_flat(mag, wanda),
                "act_norm_max_over_median": float(xnorm.max() / xnorm.median().clamp_min(1e-12)),
            }
            for s in SPARSITIES:
                k = int(round(s * n_in))
                keep1 = per_row_keep_mask(mag, k)
                keep2 = per_row_keep_mask(wanda, k)
                p1, p2 = ~keep1, ~keep2
                inter = (p1 & p2).sum().item()
                union = (p1 | p2).sum().item()
                e1 = float((((y - x @ (w.float() * keep1).t()) ** 2).sum() / yn).item())
                e2 = float((((y - x @ (w.float() * keep2).t()) ** 2).sum() / yn).item())
                rec[str(s)] = {
                    "jaccard_pruned": inter / max(1, union),
                    "frac_p2_pruned_also_p1": inter / max(1, p2.sum().item()),
                    "rel_err_p1": e1, "rel_err_p2": e2,
                    "err_ratio_p1_over_p2": e1 / max(e2, 1e-12),
                }
            per_layer[name] = rec

    projs = list(config.eligible_projections)
    summary: Dict[str, Any] = {}
    for s in SPARSITIES:
        summary[str(s)] = {
            "mean_jaccard_all": sum(r[str(s)]["jaccard_pruned"] for r in per_layer.values()) / len(per_layer),
            "by_projection": {
                p: {
                    "mean_jaccard": _mean([r[str(s)]["jaccard_pruned"] for n, r in per_layer.items() if n.endswith(p)]),
                    "mean_frac_p2_pruned_also_p1": _mean([r[str(s)]["frac_p2_pruned_also_p1"] for n, r in per_layer.items() if n.endswith(p)]),
                    "median_err_ratio_p1_over_p2": _median([r[str(s)]["err_ratio_p1_over_p2"] for n, r in per_layer.items() if n.endswith(p)]),
                }
                for p in projs
            },
        }
    out = {
        "description": __doc__,
        "summary_by_sparsity": summary,
        "by_projection_static": {
            p: {
                "mean_spearman_absW_vs_wanda": _mean([r["spearman_absW_vs_wanda"] for n, r in per_layer.items() if n.endswith(p)]),
                "median_act_norm_max_over_median": _median([r["act_norm_max_over_median"] for n, r in per_layer.items() if n.endswith(p)]),
            }
            for p in projs
        },
        "per_layer": per_layer,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2))
    return out


def _mean(v):
    return float(sum(v) / max(1, len(v)))


def _median(v):
    v = sorted(v)
    return float(v[len(v) // 2]) if v else float("nan")


def plot(out: Dict[str, Any], path: Path) -> None:
    """Jaccard overlap by projection and depth at each sparsity (runs locally from the JSON)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    projs = list(out["by_projection_static"])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for ax, s in zip(axes, SPARSITIES):
        grid = np.full((len(projs), 28), np.nan)
        for n, r in out["per_layer"].items():
            grid[projs.index(n.split(".")[-1]), int(n.split(".")[2])] = r[str(s)]["jaccard_pruned"]
        im = ax.imshow(grid, aspect="auto", vmin=0, vmax=1, cmap="viridis")
        ax.set_title(f"P1 vs P2 pruned-set Jaccard, s={s:.2f}")
        ax.set_xlabel("Block")
        ax.set_yticks(range(len(projs)), projs)
    fig.colorbar(im, ax=axes, shrink=0.85)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    from task1.config import Task1Config

    cfg = Task1Config()
    res = run(cfg, cfg.checkpoint_dir / "calibration_stats_full.pt", Path("runs/task1_results/mask_overlap.json"))
    plot(res, Path("figures/task1_mask_overlap.png"))
