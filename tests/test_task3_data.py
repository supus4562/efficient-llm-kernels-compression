"""tests/test_task3_data.py — Unit test for Task 3 data loading and answer extraction."""

import pytest
from task3.config import Task3Paths
from task3.distillation import load_training_prompts, PromptScheduler
from task3.eval_speculative import load_held_out_test_prompts
from task3.eval_task_accuracy import (
    extract_gsm8k_numerical_answer,
    extract_short_form_answer,
)


def test_load_training_prompts():
    paths = Task3Paths()
    gsm, short = load_training_prompts(paths)
    assert len(gsm) == 500, f"Expected 500 GSM8K train prompts, got {len(gsm)}"
    assert len(short) == 300, f"Expected 300 short-form train prompts, got {len(short)}"

    # Test scheduler
    sched = PromptScheduler(gsm, short, seed=6304)
    item_math = sched.next_prompt("math")
    item_short = sched.next_prompt("short")
    assert item_math["domain"] == "math"
    assert item_short["domain"] == "short"


def test_load_held_out_test_prompts():
    paths = Task3Paths()
    test_prompts = load_held_out_test_prompts(paths)
    assert len(test_prompts) == 120, f"Expected 120 test prompts, got {len(test_prompts)}"

    math_cnt = sum(1 for p in test_prompts if p["domain"] == "math")
    fam_cnt = sum(1 for p in test_prompts if p["domain"] == "short" and p["split"] == "familiar")
    shf_cnt = sum(1 for p in test_prompts if p["domain"] == "short" and p["split"] == "shifted")

    assert math_cnt == 60, f"Expected 60 math test prompts, got {math_cnt}"
    assert fam_cnt == 30, f"Expected 30 familiar short prompts, got {fam_cnt}"
    assert shf_cnt == 30, f"Expected 30 shifted short prompts, got {shf_cnt}"


def test_answer_extraction():
    # GSM8K
    sample_reasoning = "Jane has 5 apples. She buys 3 more. 5 + 3 = 8. #### 8"
    assert extract_gsm8k_numerical_answer(sample_reasoning) == "8"

    sample_commas = "The total cost is 1,250 dollars. #### 1,250"
    assert extract_gsm8k_numerical_answer(sample_commas) == "1250"

    # Short form
    sample_short = "  May. \nSome extra commentary"
    assert extract_short_form_answer(sample_short) == "May"
