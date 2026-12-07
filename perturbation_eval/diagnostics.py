import numpy as np

from perturbation_eval.metrics import l2_error, pearson


def top_de_error(observed, predicted, k=20):
    observed = np.asarray(observed)
    predicted = np.asarray(predicted)
    top = np.argsort(-np.abs(observed))[:k]
    return l2_error(observed[top], predicted[top])


def residual_pearson(observed, predicted, reference):
    observed = np.asarray(observed) - np.asarray(reference)
    predicted = np.asarray(predicted) - np.asarray(reference)
    return pearson(observed, predicted)
