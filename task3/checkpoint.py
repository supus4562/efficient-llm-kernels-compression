"""task3/checkpoint.py — State manager for persistent volume checkpointing & auto-resume in Task 3.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch


def _json_default(o):
    """Serialize NumPy / torch scalars and arrays that appear in result dicts."""
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, torch.Tensor):
        return o.item() if o.numel() == 1 else o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


class Task3StateManager:
    """Tracks completed Task 3 steps (Distillation, Validation, Speculation) and enables zero-overhead auto-resume."""

    def __init__(self, checkpoint_dir: Path | str, modal_volume: Optional[Any] = None):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = self.checkpoint_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.rollouts_dir = self.checkpoint_dir / "rollouts"
        self.rollouts_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.checkpoint_dir / "state.json"
        self.results_file = self.checkpoint_dir / "all_results.json"
        self.modal_volume = modal_volume
        self.state: Dict[str, Any] = self._load_state()

    def _load_state(self) -> Dict[str, Any]:
        if self.state_file.exists():
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"[Task3StateManager] Warning: could not parse {self.state_file}: {e}")
        return {
            "completed_steps": [],
            "in_progress": None,
            "step1_sampler": {},
            "step2_baseline": {},
            "step3_off_policy": {},
            "step4_on_policy": {},
            "step5_prefix_analysis": {},
            "step6_speculative": {},
            "step7_task_accuracy": {},
            "quality_ablations": {},
        }

    def _save_state(self) -> None:
        temp_file = self.state_file.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, default=_json_default)
        temp_file.replace(self.state_file)

        # Consolidate results file
        consolidated = {
            "step1_sampler": self.state.get("step1_sampler", {}),
            "step2_baseline": self.state.get("step2_baseline", {}),
            "step3_off_policy": self.state.get("step3_off_policy", {}),
            "step4_on_policy": self.state.get("step4_on_policy", {}),
            "step5_prefix_analysis": self.state.get("step5_prefix_analysis", {}),
            "step6_speculative": self.state.get("step6_speculative", {}),
            "step7_task_accuracy": self.state.get("step7_task_accuracy", {}),
            "quality_ablations": self.state.get("quality_ablations", {}),
        }
        with open(self.results_file, "w", encoding="utf-8") as f:
            json.dump(consolidated, f, indent=2, default=_json_default)

        self.commit_volume()

    def commit_volume(self) -> None:
        """Commit modal volume changes to durable cloud storage."""
        if self.modal_volume is not None:
            try:
                self.modal_volume.commit()
            except Exception as e:
                print(f"[Task3StateManager] Volume commit warning: {e}")

    def is_completed(self, step_name: str) -> bool:
        return step_name in self.state.get("completed_steps", [])

    def mark_in_progress(self, step_name: str) -> None:
        self.state["in_progress"] = step_name
        self._save_state()

    def record_step(self, section: str, step_name: str, results: Dict[str, Any]) -> None:
        if section not in self.state:
            self.state[section] = {}
        self.state[section][step_name] = results
        if step_name not in self.state["completed_steps"]:
            self.state["completed_steps"].append(step_name)
        self.state["in_progress"] = None
        self._save_state()
        print(f"\n[Task3StateManager] ✓ Checkpointed step '{step_name}' successfully.")

    def save_adapter_weights(self, name: str, adapter_state_dict: Dict[str, torch.Tensor]) -> Path:
        save_path = self.models_dir / f"{name}_lora.pt"
        torch.save(adapter_state_dict, save_path)
        self.commit_volume()
        return save_path

    def load_adapter_weights(self, name: str, device: str = "cpu") -> Optional[Dict[str, torch.Tensor]]:
        save_path = self.models_dir / f"{name}_lora.pt"
        if save_path.exists():
            return torch.load(save_path, map_location=device)
        return None

    def save_rollouts(self, name: str, rollouts: List[Dict[str, Any]]) -> Path:
        save_path = self.rollouts_dir / f"{name}.json"
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(rollouts, f, indent=2, default=_json_default)
        self.commit_volume()
        return save_path

    def load_rollouts(self, name: str) -> Optional[List[Dict[str, Any]]]:
        save_path = self.rollouts_dir / f"{name}.json"
        if save_path.exists():
            with open(save_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None
