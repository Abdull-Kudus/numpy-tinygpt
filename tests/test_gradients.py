"""Numerical gradient check: analytic backprop must match finite differences."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tinygpt import TinyGPT, GPTConfig  # noqa: E402


def _cast_float64(module):
    for k in list(module.params):
        module.params[k] = module.params[k].astype(np.float64)
        module.grads[k] = np.zeros_like(module.params[k])
    for _, child in module.children():
        _cast_float64(child)


def test_backprop_matches_finite_differences():
    cfg = GPTConfig(vocab_size=11, block_size=6, n_layers=2, n_heads=2, dim=8, seed=1)
    model = TinyGPT(cfg)
    _cast_float64(model)  # check in float64 for precision
    rng = np.random.default_rng(0)
    x = rng.integers(0, 11, (3, 6))
    y = rng.integers(0, 11, (3, 6))

    model.zero_grad()
    model.loss(x, y)
    model.backward()
    analytic = {k: g.copy() for k, _, g in model.parameters()}

    # Tensor-level relative error ||num - ana|| / (||num|| + ||ana||) over every entry.
    eps, worst, checked = 1e-6, 0.0, 0
    for k, p, _ in model.parameters():
        flat = p.reshape(-1)
        num = np.zeros(flat.size)
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + eps
            lp = model.loss(x, y)
            flat[i] = old - eps
            lm = model.loss(x, y)
            flat[i] = old
            num[i] = (lp - lm) / (2 * eps)
        ana = analytic[k].reshape(-1)
        rel = np.linalg.norm(num - ana) / max(1e-12, np.linalg.norm(num) + np.linalg.norm(ana))
        worst = max(worst, rel)
        checked += flat.size
    assert worst < 1e-5, f"max relative error {worst:.2e}"
    print(f"gradient check passed on all {checked} parameters, max tensor relative error {worst:.2e}")


if __name__ == "__main__":
    test_backprop_matches_finite_differences()
