import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from perturbation_eval.diagnostics import residual_pearson, top_de_error
from perturbation_eval.features import without_self_effect
from perturbation_eval.metrics import l2_error, pearson
from perturbation_eval.splits import holdout_perturbations as hide_perturbations


def pair_features(first, second, pca):
    za, zb = pca.transform(first), pca.transform(second)
    return np.hstack([za + zb, za * zb, np.abs(za - zb)])


def predict_doubles(train, test, n_components=10, alpha=10.0, seed=0):
    first_train, second_train, observed_train = train
    first_test, second_test, _ = test

    additive_train = first_train + second_train
    additive_test = first_test + second_test

    c = float((additive_train * observed_train).sum() /
              (additive_train ** 2).sum())
    scaled_train, scaled_test = c * additive_train, c * additive_test

    pca = PCA(n_components=min(n_components, len(
        observed_train) - 1), random_state=0)
    pca.fit(np.vstack([first_train, second_train]))
    scaler = StandardScaler().fit(pair_features(first_train, second_train, pca))
    x_train = scaler.transform(pair_features(first_train, second_train, pca))
    x_test = scaler.transform(pair_features(first_test, second_test, pca))
    missing = observed_train - scaled_train

    ridge = Ridge(alpha=alpha).fit(x_train, missing)
    mlp = MLPRegressor(hidden_layer_sizes=(64,), alpha=1e-2, early_stopping=True,
                       max_iter=500, random_state=seed).fit(x_train, missing)

    return {
        "additive": additive_test,
        "scaled additive": scaled_test,
        "scaled + ridge": scaled_test + ridge.predict(x_test),
        "scaled + mlp": scaled_test + mlp.predict(x_test),
        "zero (control)": np.zeros_like(additive_test),
    }


def score(predictions, observed):
    rows = []
    for model, predicted in predictions.items():
        rows.append({
            "model": model,
            "l2": np.median([l2_error(o, p) for o, p in zip(observed, predicted)]),
            "pearson": np.median([pearson(o, p) for o, p in zip(observed, predicted)]),
        })
    return pd.DataFrame(rows)


def random_pair_splits(n_pairs, n_folds, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_pairs)
    return [(np.setdiff1d(order, fold), fold) for fold in np.array_split(order, n_folds)]


def unseen_gene_splits(pairs, n_repeats, fraction, seed):
    genes = sorted({g for pair in pairs for g in pair})
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(n_repeats):
        hidden = set(rng.choice(genes, int(
            len(genes) * fraction), replace=False))
        touches = np.array([any(g in hidden for g in pair) for pair in pairs])
        splits.append((np.flatnonzero(~touches), np.flatnonzero(touches)))
    return splits


def evaluate_pair_models(predict, pairs, first, second, observed, n_repeats=10, seed=0):
    data = (first, second, observed)
    splits = {
        "random pairs": random_pair_splits(len(pairs), 5, seed)[:n_repeats],
        "unseen genes": unseen_gene_splits(pairs, n_repeats, 0.25, seed),
    }
    tables = []
    for split_name, folds in splits.items():
        for repeat, (train, test) in enumerate(folds):
            if len(test) < 3 or len(train) < 15:
                continue
            predictions = predict(tuple(d[train] for d in data),
                                  tuple(d[test] for d in data), seed=repeat)
            table = score(predictions, observed[test])
            table.insert(0, "repeat", repeat)
            table.insert(0, "split", split_name)
            table["n_test"] = len(test)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def single_predictions(names, effects, gene_names, keep, n_components=5,
                       alpha=1.0, test_fraction=0.3, seed=0, k_top=20,
                       drop_self_effect=False):
    train, test = hide_perturbations(len(names), test_fraction, seed)
    targets = effects[:, keep]
    gene_row = {gene: i for i, gene in enumerate(gene_names)}

    mean_prediction = targets[train].mean(axis=0)
    description_effects = effects[train]
    if drop_self_effect:
        description_effects = without_self_effect(
            effects[train], [names[i] for i in train], gene_names)
    gene_description = PCA(n_components=n_components,
                           random_state=0).fit_transform(description_effects.T)
    train_ok = [i for i in train if names[i] in gene_row]
    x_train = gene_description[[gene_row[names[i]] for i in train_ok]]
    y_train = targets[train_ok]

    rng = np.random.default_rng(seed)
    x_shuffled = x_train[rng.permutation(len(x_train))]

    rows = []
    for i in test:
        observed = targets[i]
        predictions = {"mean": mean_prediction}
        if names[i] in gene_row:
            x_test = gene_description[[gene_row[names[i]]]]
            predictions["ridge"] = Ridge(alpha=alpha).fit(
                x_train, y_train).predict(x_test)[0]
            predictions["ridge shuffled"] = Ridge(alpha=alpha).fit(
                x_shuffled, y_train).predict(x_test)[0]
        gaps = np.linalg.norm(targets[train] - observed, axis=1)
        predictions["oracle neighbour"] = targets[train][np.argmin(gaps)]
        for model, predicted in predictions.items():
            rows.append({
                "seed": seed, "perturbation": names[i], "model": model,
                "l2": l2_error(observed, predicted),
                "top_l2": top_de_error(observed, predicted, k_top),
                "residual_pearson": residual_pearson(observed, predicted, mean_prediction),
            })
    return pd.DataFrame(rows)


def self_effect(names, effects, gene_names):
    gene_row = {gene: i for i, gene in enumerate(gene_names)}
    rows = []
    for name, effect in zip(names, effects):
        if name not in gene_row:
            continue
        value = effect[gene_row[name]]
        rank = 1 + int((np.abs(effect) > abs(value)).sum())
        rows.append(
            {"perturbation": name, "self_change": value, "self_rank": rank})
    return pd.DataFrame(rows)


def evaluate_pretrained(names, effects, keep, gene_vectors, alpha=10.0,
                        shuffled=False, test_fraction=0.3, seed=0):
    targets = effects[:, keep]
    train_all, test = hide_perturbations(len(names), test_fraction, seed)
    mean_prediction = targets[train_all].mean(axis=0)
    train = [i for i in train_all if names[i] in gene_vectors]
    test = [i for i in test if names[i] in gene_vectors]
    x_train = np.stack([gene_vectors[names[i]] for i in train])
    if shuffled:
        x_train = x_train[np.random.default_rng(seed).permutation(len(train))]
    x_test = np.stack([gene_vectors[names[i]] for i in test])
    predicted = Ridge(alpha=alpha).fit(x_train, targets[train]).predict(x_test)
    rows = []
    for i, prediction in zip(test, predicted):
        rows.append({"perturbation": names[i],
                     "mean_l2": l2_error(targets[i], mean_prediction),
                     "model_l2": l2_error(targets[i], prediction),
                     "mean_pearson": pearson(targets[i], mean_prediction),
                     "model_pearson": pearson(targets[i], prediction)})
    return pd.DataFrame(rows)
