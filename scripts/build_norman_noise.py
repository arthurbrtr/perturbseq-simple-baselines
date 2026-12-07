import sys
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import scipy.sparse as sp
from norman_data import CONTROL_LABEL, N_GENES, PATH, cached_effects, split_by_order

from perturbation_eval.pipeline import top_variable_genes

DIRECTORY = Path(PATH).parent
PARTIAL = DIRECTORY / "noise_partial.npz"
OUT = DIRECTORY / "noise_cache.npz"
BLOCK = 1000


def setup():
    names, effects, _ = cached_effects(PATH)
    singles, doubles = split_by_order(names)
    keep = top_variable_genes(effects[singles], N_GENES)
    obs = ad.read_h5ad(PATH, backed="r").obs
    labels = obs["perturbation"].astype(str).to_numpy()
    depth = obs["ncounts"].to_numpy().astype(np.float64)
    groups = ([CONTROL_LABEL] + [names[i] for i in singles]
              + [names[i] for i in doubles])
    index = {g: i for i, g in enumerate(groups)}
    cells = [c for c, label in enumerate(labels) if label in index]
    design = sp.csr_matrix(
        (np.ones(len(cells)), (cells, [index[labels[c]] for c in cells])),
        shape=(len(labels), len(groups)))
    control_cells = np.flatnonzero(labels == CONTROL_LABEL)
    return groups, keep, depth, design, control_cells


def read_block(handle, lo, hi, n_cells):
    x = handle["X"]
    indptr = x["indptr"][lo:hi + 1]
    start, stop = int(indptr[0]), int(indptr[-1])
    data = x["data"][start:stop]
    indices = x["indices"][start:stop]
    return sp.csc_matrix((data, indices, indptr - start),
                         shape=(n_cells, hi - lo))


def main(budget=150):
    began = time.time()
    groups, keep, depth, design, control_cells = setup()
    n_cells = len(depth)
    sums = np.zeros((len(groups), len(keep)))
    sumsq = np.zeros_like(sums)
    control_mean_all = None
    controls = np.zeros((len(control_cells), len(keep)), dtype=np.float32)
    done = 0
    if PARTIAL.exists():
        saved = np.load(PARTIAL)
        sums, sumsq, controls = saved["sums"], saved["sumsq"], saved["controls"]
        control_mean_all, done = saved["control_mean_all"], int(saved["done"])
    scale = sp.diags(1e4 / np.maximum(depth, 1))
    counts = np.asarray(design.sum(axis=0)).ravel()
    select = sp.csr_matrix((np.ones(len(control_cells)),
                            (np.arange(len(control_cells)), control_cells)),
                           shape=(len(control_cells), n_cells))
    control_column = design[:, [0]].T.tocsr()
    with h5py.File(PATH, "r") as handle:
        n_vars = handle["X"].attrs["shape"][1]
        if control_mean_all is None:
            control_mean_all = np.zeros(n_vars)
        starts = list(range(0, n_vars, BLOCK))
        for number in range(done, len(starts)):
            if time.time() - began > budget:
                break
            lo, hi = starts[number], min(starts[number] + BLOCK, n_vars)
            block = (scale @ read_block(handle, lo, hi, n_cells)).tocsc()
            block.data = np.log1p(block.data)
            control_mean_all[lo:hi] = (
                np.asarray((control_column @ block).todense()).ravel()
                / counts[0])
            wanted = np.flatnonzero((keep >= lo) & (keep < hi))
            if len(wanted):
                sub = block[:, keep[wanted] - lo].tocsc()
                sums[:, wanted] += (design.T @ sub).toarray()
                sumsq[:, wanted] += (design.T @ sub.multiply(sub)).toarray()
                controls[:, wanted] = (select @ sub).toarray()
            done = number + 1
            np.savez(PARTIAL, sums=sums, sumsq=sumsq, controls=controls,
                     control_mean_all=control_mean_all, done=done)
            print(f"block {done} / {len(starts)}, "
                  f"{time.time() - began:.0f} s", flush=True)
    if done == len(starts):
        np.savez(OUT, groups=np.array(groups), counts=counts, sums=sums,
                 sumsq=sumsq, keep=keep, controls=controls,
                 control_mean_all=control_mean_all)
        print("saved", OUT)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 150)
