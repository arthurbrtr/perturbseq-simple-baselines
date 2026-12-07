import numpy as np

from perturbation_eval.diagnostics import (
    residual_pearson,
)


def test_residual_pearson_nan_for_the_reference():
    observed = np.array([1.0, 2.0, 3.0])
    reference = np.array([0.5, 0.5, 0.5])
    assert np.isnan(residual_pearson(observed, reference, reference))
