import numpy as np


def holdout_perturbations(n_perturbations, test_fraction=0.3, seed=0):
    rng = np.random.default_rng(seed)
    n_test = max(1, round(n_perturbations * test_fraction))
    order = rng.permutation(n_perturbations)
    return np.sort(order[n_test:]), np.sort(order[:n_test])
