#!/usr/bin/env python3
"""modal_task1_extras.py — Extra Task 1 GPU jobs on Modal (A10G): measured kernels and P1/P2 mask overlap.

Reuses the atml-pa4-volume (cached calibration statistics, locked data) and the HF cache volume.
Results are returned to the local machine and written as NEW files; all_results.json is not touched.

    modal run modal_task1_extras.py --job kernels   # -> runs/task1_results/measured_kernels.json
    modal run modal_task1_extras.py --job overlap   # -> runs/task1_results/mask_overlap.json + figures/task1_mask_overlap.png
    modal run modal_task1_extras.py --job all
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("atml-pa4-task1-extras")
volume = modal.Volume.from_name("atml-pa4-volume", create_if_missing=True)
hf_cache_volume = modal.Volume.from_name("atml-pa4-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "torchao==0.9.0",
        "transformers==4.57.1",
        "huggingface_hub==0.36.2",
        "accelerate>=0.34.0",
        "numpy>=1.26.0",
        "scipy>=1.11.0",
        "safetensors>=0.4.0",
    )
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(
        ".",
        remote_path="/root/ATML-PA4",
        ignore=["*.pt", "*.bin", "*.safetensors", ".git", ".venv", "venv", "checkpoints", "runs",
                "**/__pycache__", "*.pyc"],
    )
)


def _config():
    import sys
    sys.path.insert(0, "/root/ATML-PA4")
    from task1.config import Task1Config

    cfg = Task1Config()
    if (Path("/root/volume/data") / "public_locked/c4_calibration_locked.jsonl.gz").exists():
        cfg.base_data_dir = Path("/root/volume/data")
    return cfg


@app.function(image=image, gpu="A10G", timeout=3600,
              volumes={"/root/volume": volume, "/root/.cache/huggingface": hf_cache_volume})
def kernels_job() -> dict:
    cfg = _config()
    from scripts.task1_kernel_bench import run
    return run(cfg, cfg.checkpoint_dir / "calibration_stats_full.pt")


@app.function(image=image, gpu="A10G", timeout=3600,
              volumes={"/root/volume": volume, "/root/.cache/huggingface": hf_cache_volume})
def overlap_job() -> dict:
    cfg = _config()
    from scripts.task1_mask_overlap import run
    return run(cfg, cfg.checkpoint_dir / "calibration_stats_full.pt")


@app.local_entrypoint()
def main(job: str = "all"):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    out_dir = Path("runs/task1_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    calls = {}
    if job in ("kernels", "all"):
        calls["kernels"] = kernels_job.spawn()
    if job in ("overlap", "all"):
        calls["overlap"] = overlap_job.spawn()
    for name, call in calls.items():
        res = call.get()
        if name == "kernels":
            (out_dir / "measured_kernels.json").write_text(json.dumps(res, indent=2))
            print(f"[local] wrote {out_dir / 'measured_kernels.json'}")
        else:
            (out_dir / "mask_overlap.json").write_text(json.dumps(res, indent=2))
            from scripts.task1_mask_overlap import plot
            Path("figures").mkdir(exist_ok=True)
            plot(res, Path("figures/task1_mask_overlap.png"))
            print(f"[local] wrote {out_dir / 'mask_overlap.json'} and figures/task1_mask_overlap.png")
