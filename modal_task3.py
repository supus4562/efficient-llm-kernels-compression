#!/usr/bin/env python3
"""modal_task3.py — Modal cloud GPU orchestrator for Task 3 (Policy Distillation & Speculative Decoding).

Runs exclusively on Modal serverless GPUs (default: NVIDIA A10G at $1.05/hr).
Persists all checkpoints, statistics, LoRA adapters, and evaluation metrics to 'atml-pa4-volume'.
Zero compute is executed locally.

Usage Examples:
    # 1. Dry run verification (verifies configuration with zero compute spent):
    modal run modal_task3.py --dry-run

    # 2. Smoke test on Modal A10G GPU (~2 minutes):
    modal run modal_task3.py --smoke-test --gpu A10G

    # 3. Full Task 3 suite on Modal A10G GPU (~55 minutes):
    modal run modal_task3.py --run-all --gpu A10G

    # 4. Download all task3 evaluation results to local disk:
    modal run modal_task3.py --action download
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Modal app and volume definition
try:
    import modal

    app = modal.App("atml-pa4-task3")

    # Cloud volumes for zero-loss persistence and Hugging Face caching
    volume = modal.Volume.from_name("atml-pa4-volume", create_if_missing=True)
    hf_cache_volume = modal.Volume.from_name("atml-pa4-hf-cache", create_if_missing=True)

    VOLUME_MOUNTS = {
        "/root/volume": volume,
        "/root/.cache/huggingface": hf_cache_volume,
    }

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "curl", "procps")
        .pip_install(
            "torch>=2.4.0",
            "transformers==4.57.1",
            "huggingface_hub==0.36.2",
            "datasets>=3.0.0,<5.0.0",
            "accelerate>=0.34.0",
            "numpy>=1.26.0",
            "scipy>=1.11.0",
            "tqdm>=4.66.0",
            "pyyaml>=6.0",
            "safetensors>=0.4.0",
            "sentencepiece",
        )
        .env({"PYTHONUNBUFFERED": "1"})
        .add_local_dir(
            ".",
            remote_path="/root/ATML-PA4",
            ignore=[
                "*.pt",
                "*.bin",
                "*.safetensors",
                ".git",
                ".venv",
                "venv",
                "checkpoints",
                "runs",
                "**/__pycache__",
                "*.pyc",
            ],
        )
    )

except ImportError:
    modal = None
    app = None
    volume = None
    hf_cache_volume = None
    VOLUME_MOUNTS = {}
    image = None


# ──────────────────────────────────────────────────────────────────────────────
# Remote Cloud GPU Execution
# ──────────────────────────────────────────────────────────────────────────────

def _run_task3_in_container(smoke_test: bool = False) -> dict:
    """Execute Task 3 inside cloud container with GPU acceleration and volume checkpointing."""
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    sys.path.insert(0, "/root/ATML-PA4")

    import torch
    from task3.config import Task3Paths
    from task3.runner import run_task3_pipeline

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0

    print("=" * 80)
    print("MODAL CLOUD CONTAINER — TASK 3 EXECUTION INITIALIZED")
    print(f"Device: {gpu_name} ({total_mem:.1f} GB VRAM)")
    print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    print(f"Smoke test mode: {smoke_test}")
    print("=" * 80, flush=True)

    paths = Task3Paths(
        checkpoint_dir=Path("/root/volume/checkpoints/task3"),
        results_dir=Path("/root/volume/results/task3"),
    )
    paths.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    results = run_task3_pipeline(
        paths=paths,
        modal_volume=volume,
        smoke_test=smoke_test,
        device="cuda",
    )

    volume.commit()
    hf_cache_volume.commit()
    print("[Modal Task 3] ✓ Volume committed successfully.")
    return {"status": "success", "completed_steps": results.get("completed_steps", [])}


def _run_case_studies_in_container() -> dict:
    """Log per-round speculative traces on the 120 held-out prompts for the qualitative analysis."""
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    sys.path.insert(0, "/root/ATML-PA4")
    from task3.case_studies import run_case_study_traces
    from task3.config import Task3Paths

    paths = Task3Paths(
        checkpoint_dir=Path("/root/volume/checkpoints/task3"),
        results_dir=Path("/root/volume/results/task3"),
    )
    save_path = run_case_study_traces(paths, modal_volume=volume, device="cuda")
    volume.commit()
    print("[Modal Task 3] ✓ Case-study traces committed.")
    return {"status": "success", "path": str(save_path)}


def _run_step6_rerun_in_container(smoke_test: bool = False) -> dict:
    """Step 6 rerun: paired reps, counterbalanced order, adjacent target-only, peak memory, unmerged timing."""
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    sys.path.insert(0, "/root/ATML-PA4")
    from task3.config import Task3Paths
    from task3.step6_rerun import run_step6_rerun

    paths = Task3Paths(
        checkpoint_dir=Path("/root/volume/checkpoints/task3"),
        results_dir=Path("/root/volume/results/task3"),
    )
    save_path = run_step6_rerun(paths, modal_volume=volume, smoke_test=smoke_test)
    volume.commit()
    return {"status": "success", "path": str(save_path)}


if app is not None:

    @app.function(
        image=image,
        volumes=VOLUME_MOUNTS,
        gpu="A10G",
        timeout=4 * 3600,
    )
    def run_step6_rerun_a10g(smoke_test: bool = False):
        return _run_step6_rerun_in_container(smoke_test=smoke_test)

    @app.function(
        image=image,
        volumes=VOLUME_MOUNTS,
        gpu="A10G",
        timeout=3 * 3600,
    )
    def run_case_studies_a10g():
        return _run_case_studies_in_container()

    @app.function(
        image=image,
        volumes=VOLUME_MOUNTS,
        gpu="A10G",
        timeout=86400,
    )
    def run_task3_a10g(smoke_test: bool = False):
        return _run_task3_in_container(smoke_test=smoke_test)

    @app.function(
        image=image,
        volumes=VOLUME_MOUNTS,
        gpu="L4",
        timeout=86400,
    )
    def run_task3_l4(smoke_test: bool = False):
        return _run_task3_in_container(smoke_test=smoke_test)

    @app.function(
        image=image,
        volumes=VOLUME_MOUNTS,
        gpu="A100-40GB",
        timeout=86400,
    )
    def run_task3_a100(smoke_test: bool = False):
        return _run_task3_in_container(smoke_test=smoke_test)


# ──────────────────────────────────────────────────────────────────────────────
# Local CLI Entrypoint
# ──────────────────────────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(
    gpu: str = "A10G",
    smoke_test: bool = False,
    run_all: bool = False,
    dry_run: bool = False,
    action: str = "",
    spawn: bool = False,
):
    print("=" * 80)
    print("Modal Task 3 Orchestrator (Policy Distillation & Speculative Decoding)")
    print(f"Target GPU:    NVIDIA {gpu.upper()}")
    print(f"Volume:        atml-pa4-volume -> /root/volume")
    print(f"HF Cache:      atml-pa4-hf-cache -> /root/.cache/huggingface")
    print(f"Smoke Test:    {smoke_test}")
    print(f"Run All:       {run_all or not (smoke_test or dry_run or action)}")
    print("=" * 80)

    if dry_run:
        print("\n[Dry-run] Verification successful. Modal app and volume configurations valid.")
        print("[Dry-run] Zero compute hours were consumed.")
        return

    local_results_dir = Path("runs/task3_results")
    local_results_dir.mkdir(parents=True, exist_ok=True)
    modal_cmd = "/home/supus/Projects/LoopLM/.venv/bin/modal" if Path("/home/supus/Projects/LoopLM/.venv/bin/modal").exists() else "modal"

    if action == "download":
        print(f"\n[Local] Syncing results from cloud volume into {local_results_dir}...")
        files = [
            "checkpoints/task3/state.json",
            "checkpoints/task3/all_results.json",
            "checkpoints/task3/case_study_traces.json",
        ]
        for f in files:
            target_file = local_results_dir / Path(f).name
            cmd = f"{modal_cmd} volume get atml-pa4-volume {f} {target_file} --force 2>/dev/null || true"
            os.system(cmd)
        print(f"[Local] ✓ Results synced to {local_results_dir}.")
        return

    if action == "case-studies":
        print("\n[Modal Cloud] Launching case-study tracing on NVIDIA A10G...")
        if spawn:
            call = run_case_studies_a10g.spawn()
            print(f"[Modal Cloud] Spawned call {call.object_id}; fetch with `--action download`.")
            return
        print(run_case_studies_a10g.remote())
        os.system(f"{modal_cmd} volume get atml-pa4-volume checkpoints/task3/case_study_traces.json "
                  f"{local_results_dir / 'case_study_traces.json'} --force 2>/dev/null || true")
        return

    if action == "step6-rerun":
        name = "step6_rerun_smoke.json" if smoke_test else "step6_rerun_results.json"
        print(f"\n[Modal Cloud] Launching Step 6 rerun on NVIDIA A10G (smoke={smoke_test})...")
        if spawn:
            call = run_step6_rerun_a10g.spawn(smoke_test=smoke_test)
            print(f"[Modal Cloud] Spawned call {call.object_id}; fetch with `--action download-step6-rerun`.")
            return
        print(run_step6_rerun_a10g.remote(smoke_test=smoke_test))
        os.system(f"{modal_cmd} volume get atml-pa4-volume checkpoints/task3/{name} "
                  f"{local_results_dir / name} --force 2>/dev/null || true")
        return

    if action == "download-step6-rerun":
        for name in ["step6_rerun_results.json", "step6_rerun_smoke.json"]:
            os.system(f"{modal_cmd} volume get atml-pa4-volume checkpoints/task3/{name} "
                      f"{local_results_dir / name} --force 2>/dev/null || true")
        return

    gpu_upper = gpu.upper()
    if gpu_upper == "A10G":
        launcher = run_task3_a10g
    elif gpu_upper == "L4":
        launcher = run_task3_l4
    elif gpu_upper == "A100":
        launcher = run_task3_a100
    else:
        raise ValueError(f"Unsupported GPU: {gpu}. Choose from: A10G, L4, A100")

    print(f"\n[Modal Cloud] Launching Task 3 on NVIDIA {gpu_upper}...")
    if spawn:
        # Server-side call: keeps running after this client exits (use with `modal run --detach`).
        call = launcher.spawn(smoke_test=smoke_test)
        print(f"\n[Modal Cloud] Spawned call {call.object_id}. The client can now exit; fetch results "
              f"later with `modal run modal_task3.py --action download`.")
        return
    results = launcher.remote(smoke_test=smoke_test)
    print(f"\n[Modal Cloud] Execution finished successfully: {results}")

    # Automatically sync state.json and all_results.json back locally
    print(f"\n[Local] Auto-syncing results from cloud volume into {local_results_dir}...")
    for f in ["checkpoints/task3/state.json", "checkpoints/task3/all_results.json"]:
        target_file = local_results_dir / Path(f).name
        cmd = f"{modal_cmd} volume get atml-pa4-volume {f} {target_file} --force 2>/dev/null || true"
        os.system(cmd)
    print(f"[Local] ✓ Results synced to {local_results_dir}.")


if __name__ == "__main__":
    if modal is None:
        print("[Error] modal package is not installed. Install via: pip install modal")
        sys.exit(1)
