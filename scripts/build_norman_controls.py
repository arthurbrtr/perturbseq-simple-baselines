import time
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp
from norman_data import PATH

OUT = Path(PATH).parent / "controls_cache.npz"
BLOCK = 1000
N_EXPRESSED = 3000
CONTROL_LABEL = "control"


def main(path=PATH):
    data = ad.read_h5ad(path, backed="r")
    labels = data.obs["perturbation"].astype(str).to_numpy()
    rows = np.flatnonzero(labels == CONTROL_LABEL)
    depth = data.obs["ncounts"].to_numpy()[rows].astype(np.float64)
    blocks, start = [], time.time()
    for lo in range(0, data.n_vars, BLOCK):
        hi = min(lo + BLOCK, data.n_vars)
        block = sp.csc_matrix(data.X[:, lo:hi])[rows].tocsr().astype(
            np.float64)
        block = sp.diags(1e4 / depth) @ block
        block.data = np.log1p(block.data)
        blocks.append(block.astype(np.float32).tocsc())
        print(f"{hi} / {data.n_vars} genes, {time.time() - start:.0f} s",
              flush=True)
    controls = sp.hstack(blocks).tocsc()
    gene_names = np.array(data.var_names, dtype=str)
    mean = np.asarray(controls.mean(axis=0)).ravel()
    perturbed = set()
    for name in set(labels) - {CONTROL_LABEL}:
        perturbed.update(name.split("_"))
    is_target = np.array([g in perturbed for g in gene_names])
    keep = np.union1d(np.argsort(mean)[::-1][:N_EXPRESSED],
                      np.flatnonzero(is_target))
    np.savez(OUT, x=controls[:, keep].toarray(), genes=gene_names[keep])
    print("saved", OUT, len(rows), "cells,", len(keep), "genes")


if __name__ == "__main__":
    main()
