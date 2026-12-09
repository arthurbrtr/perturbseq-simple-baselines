from pathlib import Path

import anndata as ad
import numpy as np

from perturbation_eval.pipeline import effect_table, normalize_log1p, parse_targets

PATH = str(Path(__file__).resolve().parents[3] / "data" / "norman" / "NormanWeissman2019_filtered.h5ad")
PERTURBATION_COLUMN = "perturbation"
CONTROL_LABEL = "control"
SEPARATOR = "_"
N_GENES = 2000
MIN_CELLS = 20
RESULTS = Path(__file__).resolve().parent.parent / "results"


def load_effects(path=PATH):
    adata = ad.read_h5ad(path)
    expression = normalize_log1p(adata.X)
    gene_names = adata.var_names.astype(str).to_numpy()
    names, effects = effect_table(
        expression, adata.obs[PERTURBATION_COLUMN], CONTROL_LABEL, MIN_CELLS)
    return names, effects, gene_names


def split_by_order(names):
    n_targets = np.array([len(parse_targets(n, SEPARATOR)) for n in names])
    return np.flatnonzero(n_targets == 1), np.flatnonzero(n_targets == 2)


def cached_effects(path):
    cache = Path(path).parent / "effects_cache.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        return data["names"].tolist(), data["effects"], data["gene_names"]
    names, effects, gene_names = load_effects(path)
    np.savez(cache, names=np.array(names, dtype=str), effects=effects,
             gene_names=np.array(gene_names, dtype=str))
    return names, effects, gene_names
