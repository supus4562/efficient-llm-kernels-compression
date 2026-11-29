"""task3/config.py — Central configuration, hyperparameter definitions, and paths for Task 3.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

# Base repository paths
REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_RESULTS_DIR = REPO_ROOT / "runs" / "task3_results"
LOCAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Cloud volume directories
CLOUD_VOLUME_ROOT = Path(os.environ.get("MODAL_VOLUME_DIR", "/root/volume"))
CLOUD_CHECKPOINT_DIR = CLOUD_VOLUME_ROOT / "checkpoints" / "task3"
CLOUD_DATA_DIR = CLOUD_VOLUME_ROOT / "data"

# Master Seeds
MASTER_SEED = 6304
TRAIN_SEEDS = [6304, 6305]

# Model Identifiers
TEACHER_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
STUDENT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# LoRA Adapter Configuration
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

# Distillation Hyperparameters
DISTILL_LR = 3e-4
DISTILL_WEIGHT_DECAY = 0.01
DISTILL_GRAD_CLIP = 1.0
DISTILL_UPDATE_INTERVAL_TOKENS = 256  # 1 update per 256 teacher-scored response tokens

# Scored-Token Quotas
MATH_TOKEN_QUOTA = 30_000
SHORT_TOKEN_QUOTA = 10_000
TOTAL_TOKEN_QUOTA = MATH_TOKEN_QUOTA + SHORT_TOKEN_QUOTA  # 40,000

# Rollout Response Caps & Sampling Settings
MATH_RESPONSE_CAP = 192
SHORT_RESPONSE_CAP = 32
DISTILL_TEMPERATURE = 1.0
DISTILL_TOP_P = 1.0

# Held-Out Benchmark Specifications
TEST_GAMMA_VALUES = [2, 4]
ABLATION_GAMMA_VALUES = [1, 2, 3, 4, 5, 6]
SPEED_TEST_NEW_TOKEN_CAP = 64
STANDALONE_MATH_CAP = 512
STANDALONE_SHORT_CAP = 32
BENCHMARK_REPETITIONS = 2
BOOTSTRAP_RESAMPLES = 2000

# Diagnostic Positions for Prefix Banks
POSITION_BINS = [
    (1, 16, "[1, 16]"),
    (17, 32, "[17, 32]"),
    (33, 64, "[33, 64]"),
    (65, 192, "[65, 192]"),
]


def _safe_exists(p: Path) -> bool:
    try:
        return p.exists()
    except (PermissionError, OSError):
        return False


def _get_default_checkpoint_dir() -> Path:
    if _safe_exists(CLOUD_CHECKPOINT_DIR.parent):
        return CLOUD_CHECKPOINT_DIR
    return LOCAL_RESULTS_DIR


def _get_default_results_dir() -> Path:
    if _safe_exists(CLOUD_VOLUME_ROOT):
        return CLOUD_VOLUME_ROOT / "results" / "task3"
    return LOCAL_RESULTS_DIR


@dataclass
class Task3Paths:
    """Manages paths for local vs cloud execution."""
    base_data_dir: Path = field(default_factory=lambda: REPO_ROOT / "data")
    checkpoint_dir: Path = field(default_factory=_get_default_checkpoint_dir)
    results_dir: Path = field(default_factory=_get_default_results_dir)

    @property
    def gsm8k_train_path(self) -> Path:
        p = self.base_data_dir / "public_locked" / "gsm8k_train_locked.jsonl.gz"
        if not _safe_exists(p) and _safe_exists(CLOUD_DATA_DIR / "public_locked" / "gsm8k_train_locked.jsonl.gz"):
            return CLOUD_DATA_DIR / "public_locked" / "gsm8k_train_locked.jsonl.gz"
        return p

    @property
    def gsm8k_test_path(self) -> Path:
        p = self.base_data_dir / "public_locked" / "gsm8k_test_locked.jsonl.gz"
        if not _safe_exists(p) and _safe_exists(CLOUD_DATA_DIR / "public_locked" / "gsm8k_test_locked.jsonl.gz"):
            return CLOUD_DATA_DIR / "public_locked" / "gsm8k_test_locked.jsonl.gz"
        return p

    @property
    def short_train_path(self) -> Path:
        p = self.base_data_dir / "short_form" / "short_train.jsonl"
        if not _safe_exists(p) and _safe_exists(CLOUD_DATA_DIR / "short_form" / "short_train.jsonl"):
            return CLOUD_DATA_DIR / "short_form" / "short_train.jsonl"
        return p

    @property
    def short_test_path(self) -> Path:
        p = self.base_data_dir / "short_form" / "short_test.jsonl"
        if not _safe_exists(p) and _safe_exists(CLOUD_DATA_DIR / "short_form" / "short_test.jsonl"):
            return CLOUD_DATA_DIR / "short_form" / "short_test.jsonl"
        return p

    @property
    def prefix_banks_path(self) -> Path:
        p = self.base_data_dir / "prefix_banks" / "prefix_banks_locked.jsonl.gz"
        if not _safe_exists(p) and _safe_exists(CLOUD_DATA_DIR / "prefix_banks" / "prefix_banks_locked.jsonl.gz"):
            return CLOUD_DATA_DIR / "prefix_banks" / "prefix_banks_locked.jsonl.gz"
        return p
