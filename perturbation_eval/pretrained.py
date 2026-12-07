import collections
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

DTYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16,
          "DoubleStorage": np.float64, "LongStorage": np.int64}
KEY = "encoder.embedding.weight"


class _Storage:
    def __init__(self, key, dtype):
        self.key, self.dtype = key, dtype


class _Tensor:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset = storage, offset
        self.size, self.stride = tuple(size), tuple(stride)


def _rebuild(storage, offset, size, stride, *rest):
    return _Tensor(storage, offset, size, stride)


class _Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "_rebuild_tensor_v2":
            return _rebuild
        if module == "torch" and name in DTYPES:
            return name
        if name == "OrderedDict":
            return collections.OrderedDict
        raise pickle.UnpicklingError(f"unexpected object {module}.{name}")

    def persistent_load(self, pid):
        return _Storage(pid[2], DTYPES[pid[1]])


def read_gene_embedding(folder):
    folder = Path(folder)
    vocab = json.loads((folder / "vocab.json").read_text())
    with zipfile.ZipFile(folder / "best_model.pt") as archive:
        root = archive.namelist()[0].split("/")[0]
        state = _Reader(archive.open(f"{root}/data.pkl")).load()
        tensor = state[KEY]
        raw = archive.read(f"{root}/data/{tensor.storage.key}")
    matrix = np.frombuffer(raw, dtype=tensor.storage.dtype)
    matrix = matrix.reshape(tensor.size).astype(np.float32)
    genes = np.array(sorted(vocab, key=vocab.get))
    ids = np.array([vocab[g] for g in genes])
    return genes, matrix[ids]


def reduce(embedding, n_components):
    centred = embedding - embedding.mean(axis=0)
    u, s, _ = np.linalg.svd(centred, full_matrices=False)
    return u[:, :n_components] * s[:n_components]
