from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from perturbation_eval.diagnostics import residual_pearson
from perturbation_eval.features import pca_gene_embedding, without_self_effect
from perturbation_eval.metrics import l2_error
from perturbation_eval.pipeline import top_variable_genes
from perturbation_eval.representations import (
    coexpression_embedding,
    lookup,
    nmf_embedding,
    random_embedding,
)
from perturbation_eval.singlemodels import fit_one, model_zoo

N_GENES = 2000


def build_features(names, effects, gene_names, controls, control_genes,
                   drop_self_effect=True):
    in_effects = {g: i for i, g in enumerate(gene_names)}
    in_controls = set(control_genes)
    usable = np.array([n in in_effects and n in in_controls for n in names])
    wanted = [n for n, ok in zip(names, usable) if ok]
    features = {
        "co-expression (control cells)": lookup(
            coexpression_embedding(controls, 10), control_genes, wanted),
        "NMF parts (control cells)": lookup(
            nmf_embedding(controls, 15), control_genes, wanted),
        "random vectors": random_embedding(len(wanted), 10),
    }
    kept = np.flatnonzero(usable)
    rows = np.array([in_effects[n] for n in wanted])

    def effect_profile(train):
        train_effects = effects[kept[train]]
        if drop_self_effect:
            train_effects = without_self_effect(
                train_effects, [wanted[i] for i in train], gene_names)
        embedding = pca_gene_embedding(train_effects, 5)
        return embedding[rows]

    features["effect profile (training perturbations)"] = effect_profile
    return usable, features


def prepare_arrays(single_names, single_effects, gene_names, controls_path,
                   n_genes=N_GENES, drop_self_effect=True):
    keep_genes = top_variable_genes(single_effects, n_genes)
    controls_file = np.load(Path(controls_path))
    usable, features = build_features(
        list(single_names), single_effects, gene_names,
        controls_file["x"], controls_file["genes"], drop_self_effect)
    names = [n for n, ok in zip(single_names, usable) if ok]
    return names, single_effects[usable][:, keep_genes], features


def learning_curve(features, targets, rep, model, fractions, seed=0):
    estimator, grid = model_zoo(1)[model]
    x = features[rep]
    rows = []
    for fraction in fractions:
        for repeat in range(3):
            outer = KFold(5, shuffle=True, random_state=seed + repeat)
            rng = np.random.default_rng(seed + repeat)
            for tr, te in outer.split(targets):
                keep = rng.choice(tr, max(int(len(tr) * fraction), 10),
                                  replace=False)
                full = x(keep) if callable(x) else x
                mu = targets[keep].mean(axis=0)
                search = fit_one(estimator, grid, full[keep],
                                 targets[keep] - mu, seed + repeat)
                pred = search.predict(full[te]) + mu
                for j, i in enumerate(te):
                    rows.append({
                        "fraction": fraction, "n_train": len(keep),
                        "perturbation": i,
                        "l2": l2_error(targets[i], pred[j]),
                        "mean_l2": l2_error(targets[i], mu),
                        "residual_pearson": residual_pearson(
                            targets[i], pred[j], mu),
                    })
    return pd.DataFrame(rows)
