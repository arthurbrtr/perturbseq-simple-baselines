import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from perturbation_eval.pretrained import reduce
from perturbation_eval.tahoe import (
    candidate_tables,
    read_tensor,
    read_vocabulary,
    to_symbols,
)

FOLDER = Path(__file__).resolve().parents[2] / "data" / "tahoe-x1"
N_COMPONENTS = 50


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default=None,
                        help="name of the tensor with the gene vectors")
    parser.add_argument("--model-dir", default=str(FOLDER / "model"))
    args = parser.parse_args()

    vocabulary = read_vocabulary(FOLDER / "vocab.json")
    print(len(vocabulary), "tokens in the vocabulary")
    options = candidate_tables(args.model_dir, len(vocabulary))
    if args.table is None:
        for path, name, kind, shape in options:
            print(path.name, name, kind, shape)
        print("run again with --table and one of these names")
        return
    path = next(p for p, name, _, _ in options if name == args.table)
    table = read_tensor(path, args.table)

    mapping = pd.read_csv(FOLDER / "symbol_map.csv")
    mapping = dict(zip(mapping["token"], mapping["symbol"]))
    symbols, rows = to_symbols(vocabulary, mapping)
    vectors = reduce(table[rows], N_COMPONENTS)
    np.savez_compressed(FOLDER / "gene_vectors.npz", genes=symbols,
                        vectors=vectors.astype(np.float32))
    print(len(symbols), "genes with a symbol,", vectors.shape[1],
          "components saved")


if __name__ == "__main__":
    main()
