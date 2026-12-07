import numpy as np


def l2_error(observed, predicted):
    diff = np.asarray(observed) - np.asarray(predicted)
    return float(np.sqrt(np.mean(diff ** 2)))


def pearson(observed, predicted):
    observed = np.asarray(observed)
    predicted = np.asarray(predicted)
    if observed.std() == 0 or predicted.std() == 0:
        return float("nan")
    return float(np.corrcoef(observed, predicted)[0, 1])
