import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "supporting" / "scripts"))
from run_norman_noise import (
    benjamini_hochberg,
    noise_ratio,
)


def test_noise_ratio_is_about_one_without_interaction():
    rng = np.random.default_rng(1)
    ratios = []
    for _ in range(200):
        groups = [rng.normal(0, 1, size=(n, 300)) for n in (80, 120, 150, 400)]
        mean = [g.mean(0) for g in groups]
        var = [g.var(0, ddof=1) / len(g) for g in groups]
        gap = mean[0] - mean[1] - mean[2] + mean[3]
        ratios.append(noise_ratio(gap, sum(var)))
    assert abs(np.mean(ratios) - 1) < 0.05


def test_noise_ratio_grows_with_a_real_gap():
    rng = np.random.default_rng(2)
    variance = np.full(300, 0.01)
    gap = rng.normal(0, 1.0, size=300)
    assert noise_ratio(gap, variance) > 50


def test_benjamini_hochberg_gives_the_known_values():
    q = benjamini_hochberg(np.array([0.01, 0.02, 0.03]))
    assert np.allclose(q, [0.03, 0.03, 0.03])
    q = benjamini_hochberg(np.array([0.04, 0.001]))
    assert np.allclose(q, [0.04, 0.002])


def test_benjamini_hochberg_is_monotone_and_bounded():
    p = np.array([0.001, 0.2, 0.01, 0.04, 0.9])
    q = benjamini_hochberg(p)
    assert np.all(q >= p) and np.all(q <= 1)
    assert list(np.argsort(q, kind="stable")) == list(np.argsort(p))
