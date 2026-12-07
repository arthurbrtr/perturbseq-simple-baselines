import numpy as np

from perturbation_eval import holdout_perturbations
from perturbation_eval.pipeline import effect_table, normalize_log1p


def test_holdout_is_disjoint_and_complete():
    train, test = holdout_perturbations(20, test_fraction=0.25, seed=3)
    assert set(train).isdisjoint(test)
    assert len(train) + len(test) == 20


def test_effect_table_is_perturbed_mean_minus_control_mean():
    expression = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 9.0], [7.0, 11.0]])
    labels = ["control", "control", "A", "A"]
    names, effects = effect_table(expression, labels, "control", min_cells=2)
    assert names == ["A"]
    assert np.allclose(effects, [[4.0, 7.0]])


def test_normalize_log1p_scales_each_cell_to_the_target_sum():
    counts = np.array([[1.0, 3.0], [10.0, 30.0]])
    result = normalize_log1p(counts, target_sum=100.0)
    expected = np.log1p(np.array([[25.0, 75.0], [25.0, 75.0]]))
    assert np.allclose(result, expected)
