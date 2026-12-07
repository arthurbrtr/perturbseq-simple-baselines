import numpy as np

from perturbation_eval.singlemodels import (
    evaluate_single_models,
    model_zoo,
)


def test_single_models_beat_mean_when_features_carry_signal():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 3))
    y = x @ rng.normal(size=(3, 40)) + 0.1 * rng.normal(size=(60, 40))
    zoo = {k: v for k, v in model_zoo().items() if k == "ridge"}
    table = evaluate_single_models({"signal": x}, y, list(range(60)),
                                   n_repeats=1, models=zoo)
    med = table.groupby("model")["l2"].median()
    assert med["ridge"] < 0.5 * med["mean"]
    assert med["ridge (shuffled)"] > 0.8 * med["mean"]
