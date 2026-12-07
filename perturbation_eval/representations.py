import numpy as np
from sklearn.decomposition import NMF, TruncatedSVD


def coexpression_embedding(controls, n_components=10, seed=0):
    z = (controls - controls.mean(axis=0)) / np.maximum(
        controls.std(axis=0), 1e-6)
    svd = TruncatedSVD(n_components, random_state=seed)
    return svd.fit_transform(z.T)


def nmf_embedding(controls, n_components=15, seed=0):
    model = NMF(n_components, init="nndsvda", max_iter=300,
                random_state=seed)
    model.fit(controls)
    parts = model.components_.T
    return parts / np.maximum(parts.sum(axis=1, keepdims=True), 1e-9)


def random_embedding(n_genes, n_components=10, seed=0):
    return np.random.default_rng(seed).normal(size=(n_genes, n_components))


def lookup(embedding, gene_names, wanted):
    position = {g: i for i, g in enumerate(gene_names)}
    out = np.full((len(wanted), embedding.shape[1]), np.nan)
    for i, g in enumerate(wanted):
        if g in position:
            out[i] = embedding[position[g]]
    return out
