import numpy as np

from perturbation_eval.metrics import l2_error
from perturbation_eval.section_models import (
    random_pair_splits,
    single_predictions,
    unseen_gene_splits,
    without_self_effect,
)


def test_random_pair_splits_cover_each_pair_once_as_test():
    splits = random_pair_splits(23, 5, seed=1)
    tests = np.concatenate([test for _, test in splits])
    assert sorted(tests) == list(range(23))
    for train, test in splits:
        assert not set(train) & set(test)


def test_unseen_gene_splits_never_share_a_hidden_gene():
    pairs = [(f"g{i}", f"g{j}") for i in range(10) for j in range(i + 1, 10)]
    for train, test in unseen_gene_splits(pairs, 3, 0.25, seed=0):
        genes_train = {g for k in train for g in pairs[k]}
        assert not set(train) & set(test)
        assert len(train) + len(test) == len(pairs)
        for k in test:
            assert any(g not in genes_train for g in pairs[k])


def test_without_self_effect_replaces_only_the_own_entry():
    effects = np.array([[5.0, 2.0], [4.0, 7.0], [3.0, 1.0]])
    cleaned = without_self_effect(effects, ["A", "B", "C"], ["A", "B"])
    expected = np.array([[3.5, 2.0], [4.0, 1.5], [3.0, 1.0]])
    assert np.allclose(cleaned, expected)
    assert effects[0, 0] == 5.0


def test_single_predictions_never_use_the_hidden_perturbations():
    rng = np.random.default_rng(0)
    names = [f"g{i}" for i in range(20)]
    effects = rng.normal(size=(20, 20))
    keep = np.arange(20)
    first = single_predictions(names, effects, names, keep, seed=3)
    test_names = set(first.perturbation)
    changed = effects.copy()
    for i, name in enumerate(names):
        if name in test_names:
            changed[i] = 1000.0
    second = single_predictions(names, changed, names, keep, seed=3)
    train = [i for i, name in enumerate(names) if name not in test_names]
    train_mean = effects[train].mean(axis=0)
    for _, row in second[second.model == "mean"].iterrows():
        i = names.index(row.perturbation)
        assert np.isclose(row.l2, l2_error(changed[i], train_mean))
