import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from perturbation_eval.diagnostics import residual_pearson, top_de_error
from perturbation_eval.metrics import l2_error


class ReducedRankRidge(BaseEstimator, RegressorMixin):

    def __init__(self, rank=5, alpha=10.0):
        self.rank = rank
        self.alpha = alpha

    def fit(self, x, y):
        rank = min(self.rank, len(y) - 1)
        self.pca_ = PCA(rank, random_state=0).fit(y)
        self.ridge_ = Ridge(alpha=self.alpha).fit(x, self.pca_.transform(y))
        return self

    def predict(self, x):
        scores = self.ridge_.predict(x).reshape(len(x), -1)
        return self.pca_.inverse_transform(scores)


def model_zoo(n_jobs=1):
    return {
        "ridge": (Ridge(), {"ridge__alpha": [1, 10, 100, 1000]}),
        "kernel ridge": (
            KernelRidge(kernel="rbf"),
            {"kernelridge__alpha": [0.1, 1, 10],
             "kernelridge__gamma": [0.001, 0.01, 0.1]}),
        "nearest neighbours": (
            KNeighborsRegressor(metric="cosine"),
            {"kneighborsregressor__n_neighbors": [3, 5, 10]}),
        "extra trees": (
            ExtraTreesRegressor(n_estimators=100, min_samples_leaf=2,
                                random_state=0, n_jobs=n_jobs),
            {"extratreesregressor__max_features": [0.3, 1.0]}),
        "reduced-rank ridge": (
            ReducedRankRidge(),
            {"reducedrankridge__rank": [2, 5, 10],
             "reducedrankridge__alpha": [1, 10, 100]}),
    }


def fit_one(estimator, grid, x_train, y_train, seed=0, n_jobs=1):
    pipe = make_pipeline(StandardScaler(), estimator)
    inner = KFold(3, shuffle=True, random_state=seed)
    search = GridSearchCV(pipe, grid, cv=inner,
                          scoring="neg_mean_squared_error", n_jobs=n_jobs)
    search.fit(x_train, y_train)
    return search


def evaluate_single_models(features, targets, names, n_repeats=4,
                           n_folds=5, seed=0, k_top=20, n_jobs=1,
                           models=None, first_repeat=0):
    zoo = models or model_zoo(n_jobs)
    rows = []
    for repeat in range(first_repeat, first_repeat + n_repeats):
        outer = KFold(n_folds, shuffle=True, random_state=seed + repeat)
        for tr, te in outer.split(targets):
            mu = targets[tr].mean(axis=0)
            rng = np.random.default_rng(seed + repeat)
            for i in te:
                observed = targets[i]
                gaps = np.linalg.norm(targets[tr] - observed, axis=1)
                oracle = targets[tr][int(np.argmin(gaps))]
                for model, pred in (("mean", mu),
                                    ("oracle neighbour", oracle)):
                    rows.append(_row(repeat, names[i], "none", model,
                                     observed, pred, mu, k_top, ""))
            for rep, source in features.items():
                x = source(tr) if callable(source) else source
                for model, (estimator, grid) in zoo.items():
                    search = fit_one(estimator, grid, x[tr], targets[tr] - mu,
                                     seed + repeat, n_jobs)
                    pred = search.predict(x[te]) + mu
                    shuffled = fit_one(
                        estimator, grid, x[tr][rng.permutation(len(tr))],
                        targets[tr] - mu, seed + repeat, n_jobs)
                    pred_shuffled = shuffled.predict(x[te]) + mu
                    best = str(search.best_params_)
                    for j, i in enumerate(te):
                        rows.append(_row(repeat, names[i], rep, model,
                                         targets[i], pred[j], mu, k_top,
                                         best))
                        rows.append(_row(repeat, names[i], rep,
                                         model + " (shuffled)", targets[i],
                                         pred_shuffled[j], mu, k_top, ""))
    return pd.DataFrame(rows)


def _row(repeat, perturbation, rep, model, observed, pred, mu, k_top, best):
    return {
        "repeat": repeat, "perturbation": perturbation,
        "representation": rep, "model": model,
        "l2": l2_error(observed, pred),
        "top_l2": top_de_error(observed, pred, k_top),
        "residual_pearson": residual_pearson(observed, pred, mu),
        "best_params": best,
    }
