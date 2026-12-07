import numpy as np
from scipy import sparse


def normalize_log1p(counts, target_sum=1e4):
    if sparse.issparse(counts):
        totals = np.asarray(counts.sum(axis=1)).ravel()
        scaled = sparse.diags(target_sum / np.maximum(totals, 1)) @ counts
        return scaled.log1p().tocsr()
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    return np.log1p(counts * target_sum / np.maximum(totals, 1))


def parse_targets(name, separator):
    return [part for part in str(name).split(separator) if part]


def effect_table(expression, perturbations, control_label, min_cells=20):
    perturbations = np.asarray(perturbations).astype(str)
    is_control = perturbations == control_label
    if not is_control.any():
        raise ValueError(f"no cell has the control label {control_label!r}")
    control_mean = np.asarray(expression[is_control].mean(axis=0)).ravel()

    names, effects = [], []
    for name in np.unique(perturbations[~is_control]):
        mask = perturbations == name
        if mask.sum() < min_cells:
            continue
        mean = np.asarray(expression[mask].mean(axis=0)).ravel()
        names.append(name)
        effects.append(mean - control_mean)
    return names, np.array(effects)


def top_variable_genes(effects, n_genes):
    order = np.argsort(np.asarray(effects).var(axis=0))[::-1]
    return np.sort(order[:n_genes])
