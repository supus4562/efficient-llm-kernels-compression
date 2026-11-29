"""tests/test_task3_sampler.py — Unit test for Exact Speculative Sampling & Markov Toy."""

import pytest
from task3.sampler import MarkovToyValidator, stochastic_acceptance_and_residual
import torch

def test_stochastic_acceptance():
    p = torch.tensor([0.7, 0.3])
    q = torch.tensor([0.5, 0.5])
    # For token 0, p/q = 0.7/0.5 = 1.4 > 1 -> accept prob 1.0
    acc, res, prob = stochastic_acceptance_and_residual(p, q, proposed_token=0)
    assert acc is True
    assert res is None
    assert prob == 1.0

def test_markov_toy_chi2_validation():
    # Use 20,000 trials for fast unit testing; full is 100,000
    validator = MarkovToyValidator(seed=6304)
    res = validator.run_simulation(num_trials=25_000, negative_control=False)
    print(f"Correct sampler chi2: {res['chi2_stat']:.3f}, p-value: {res['p_value']:.4f}")
    assert res["p_value"] >= 0.01, f"Correct sampler rejected with p={res['p_value']}"

def test_markov_toy_negative_control_rejected():
    validator = MarkovToyValidator(seed=6304)
    res = validator.run_simulation(num_trials=25_000, negative_control=True)
    print(f"Negative control chi2: {res['chi2_stat']:.3f}, p-value: {res['p_value']:.4e}")
    assert res["p_value"] < 0.01, f"Negative control was not rejected! p={res['p_value']}"
