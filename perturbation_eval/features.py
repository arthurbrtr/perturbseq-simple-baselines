import numpy as np
from sklearn.decomposition import PCA


def pca_gene_embedding(train_effects, n_components=10):
    train_effects = np.asarray(train_effects)
    n_components = min(n_components, *train_effects.shape)
    pca = PCA(n_components=n_components, random_state=0)
    return pca.fit_transform(train_effects.T)


def without_self_effect(effects, names, gene_names):
    cleaned = effects.copy()
    gene_row = {gene: i for i, gene in enumerate(gene_names)}
    for i, name in enumerate(names):
        if name not in gene_row:
            continue
        column = gene_row[name]
        others = np.delete(effects[:, column], i)
        cleaned[i, column] = others.mean()
    return cleaned
