"""Simulations agree with the exact results of the report.

Run: make test  (or: python -m pytest test_theory.py, or python test_theory.py)
Takes about 10 seconds.
"""
import numpy as np

from long_run_laws import (BATCH, P_OUTLIER, affine_sgd, kesten_alpha,
                           toy_sgd, toy_skewness)

ETA = 0.5
CASES = ((1, 0.5), (BATCH, 0.5), (BATCH, P_OUTLIER))  # (batch, p)


def test_variance():
    """Proposition 4.1: Var X = 4p(1-p) eta / ((2 - eta) B)."""
    rng = np.random.default_rng(0)
    for batch, p in CASES:
        x = toy_sgd(ETA, 10 ** 6, rng, batch, p)
        exact = 4 * p * (1 - p) * ETA / ((2 - ETA) * batch)
        assert abs(x.var() / exact - 1) < 0.02, (batch, p)


def test_skewness():
    """Proposition 4.2: the exact skewness formula."""
    rng = np.random.default_rng(1)
    for batch, p in CASES:
        x = toy_sgd(ETA, 10 ** 6, rng, batch, p)
        skew = np.mean((x - x.mean()) ** 3) / x.var() ** 1.5
        assert abs(skew - toy_skewness(ETA, batch, p)) < 0.03, (batch, p)


def test_outlier_skewness_headline():
    """The poster's headline number: one outlier in 32, B = 16, eta = 1/2."""
    assert round(toy_skewness(ETA, BATCH, P_OUTLIER), 1) == 1.0


def test_cantor_gap():
    """Proposition 5.2, B = 1, eta = 2/3: SGD never enters (-1/3, 1/3)."""
    x = toy_sgd(2 / 3, 10 ** 5, np.random.default_rng(2))
    assert np.abs(x).min() >= 1 / 3 - 1e-6


def test_kesten_alpha():
    """Theorem 7.1: the tail index for the heavy-tail data set."""
    assert abs(kesten_alpha(0.7) - 1.63) < 0.02
    assert kesten_alpha(0.1) == np.inf  # every step contracts: bounded
    # B = 1 variance is infinite at eta = 0.7, but the chain stays finite.
    x = affine_sgd(0.7, 10 ** 5, 500, np.random.default_rng(3))
    assert np.isfinite(x).all()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
