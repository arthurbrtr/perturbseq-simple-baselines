from pathlib import Path

import numpy as np

from perturbation_eval.pretrained import read_gene_embedding, reduce

FOLDER = Path(__file__).resolve().parents[2] / "data" / "scgpt"
N_COMPONENTS = 50


def main():
    genes, embedding = read_gene_embedding(FOLDER / "whole-human")
    components = reduce(embedding, N_COMPONENTS)
    np.savez_compressed(FOLDER / "gene_vectors.npz", genes=genes,
                        vectors=components.astype(np.float32))
    print(len(genes), "genes,", components.shape[1], "components saved")


if __name__ == "__main__":
    main()
