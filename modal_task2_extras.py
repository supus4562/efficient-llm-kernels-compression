#!/usr/bin/env python3
"""modal_task2_extras.py — Modal entry for the additive Task 2 checks in scripts/task2_extras.py.

Writes NEW files only (never touches all_results.json / state.json):
    runs/task2_results/part_a_extras.json
    runs/task2_results/dgla_gate1_diagnostic.json
Copies are also kept on the volume under checkpoints/task2_extras/.

Usage:
    modal run modal_task2_extras.py                 # both checks, in parallel containers (A10G)
    modal run modal_task2_extras.py --only part-a
    modal run modal_task2_extras.py --only gate1
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("atml-pa4-task2-extras")
volume = modal.Volume.from_name("atml-pa4-volume", create_if_missing=True)

# Same image as modal_task2.py.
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
        ignore=["*.pt", "*.bin", "*.safetensors", ".git", ".venv", "venv", "checkpoints", "runs",
                "report", "research_papers", "**/__pycache__", "*.pyc"],
    )
)

OUT_DIR = "/root/volume/checkpoints/task2_extras"


def _save_volume(name: str, obj: dict) -> str:
    """Save to the volume and return a JSON string (the local client has no torch to unpickle)."""
    text = json.dumps(obj, indent=2, default=str)
    p = Path(OUT_DIR)
    p.mkdir(parents=True, exist_ok=True)
    (p / name).write_text(text)
    volume.commit()
    return text


@app.function(image=image, gpu="A10G", volumes={"/root/volume": volume}, timeout=40 * 60)
def part_a_extras() -> str:
    import sys
    sys.path.insert(0, "/root/ATML-PA4")
    from scripts.task2_extras import run_part_a_extras
    res = run_part_a_extras(device="cuda")
    return _save_volume("part_a_extras.json", res)


@app.function(image=image, gpu="A10G", volumes={"/root/volume": volume}, timeout=40 * 60)
def gate1_seed(seed: int) -> str:
    import sys
    sys.path.insert(0, "/root/ATML-PA4")
    from scripts.task2_extras import train_gate1_seed
    res = train_gate1_seed(seed, device="cuda")
    return _save_volume(f"dgla_gate1_seed{seed}.json", res)


@app.function(image=image, gpu="A10G", volumes={"/root/volume": volume}, timeout=15 * 60)
def smoke() -> str:
    """Fast end-to-end check of every code path (L=256 grid row, masked row, gate-1 check, 30 updates)."""
    import sys
    sys.path.insert(0, "/root/ATML-PA4")
    import task2.mqar_train as mt
    from scripts.task2_extras import run_part_a_extras, gate1_equivalence_check, build_model
    a = run_part_a_extras(device="cuda", lengths=[256])
    chk = gate1_equivalence_check("cuda")
    orig = mt.MQARTransformer
    mt.MQARTransformer = build_model
    try:
        _, summ = mt.train_mqar_model("dgla_gate1", 16, "mixed", 6304, device="cuda", total_updates=30)
    finally:
        mt.MQARTransformer = orig
    return json.dumps({"part_a_rows": a["grid"], "check": chk, "loss": summ["final_loss"],
                       "env": a["env"]}, indent=1, default=str)


@app.local_entrypoint()
def main(only: str = ""):
    out_dir = Path("runs/task2_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    if only == "smoke":
        print(smoke.remote()[:8000])
        return
    calls = {}
    if only in ("", "part-a"):
        calls["part_a"] = part_a_extras.spawn()
    if only in ("", "gate1"):
        for s in (6304, 6305, 6306):
            calls[f"gate1_{s}"] = gate1_seed.spawn(s)

    if "part_a" in calls:
        (out_dir / "part_a_extras.json").write_text(calls["part_a"].get())
        print(f"[local] wrote {out_dir / 'part_a_extras.json'}")

    seeds = [json.loads(calls[k].get()) for k in sorted(calls) if k.startswith("gate1_")]
    if seeds:
        diag = {
            "description": "DGLA K=16 mixed, trained exactly as the Part B DGLA runs (same data, "
                           "4,500 updates, AdamW + warmup/linear-decay schedule, seeds 6304-6306) but "
                           "with the decay gate fixed at gamma = 1 (decay matrix = causal mask of ones), "
                           "i.e. mathematically ELU+1 linear attention. attn_type 'dgla_gate1' "
                           "(scripts/task2_extras.py); the original DGLA class is unchanged.",
            "init": "built through DGLAAttention.__init__ so q/k/v/out weights match the DGLA run of the "
                    "same seed; unused gate_proj removed (trainable params == linear attention)",
            "equivalence_check": seeds[0]["equivalence_check"],
            "runs": {f"dgla_gate1_k16_mixed_seed{r['seed']}": r for r in seeds},
            "summary": {
                f"seed{r['seed']}": {
                    "near": r["eval_metrics"]["near"]["overall_accuracy"],
                    "far": r["eval_metrics"]["far"]["overall_accuracy"],
                    "mixed": r["eval_metrics"]["mixed"]["overall_accuracy"],
                    "final_loss": r["train_summary"]["final_loss"],
                    "trainable_params": r["trainable_params"],
                } for r in seeds
            },
        }
        (out_dir / "dgla_gate1_diagnostic.json").write_text(json.dumps(diag, indent=2))
        print(f"[local] wrote {out_dir / 'dgla_gate1_diagnostic.json'}")
        print(json.dumps(diag["summary"], indent=2))
