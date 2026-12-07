import json
import struct
from pathlib import Path

import numpy as np

DTYPES = {"F32": np.float32, "F16": np.float16, "F64": np.float64,
          "I64": np.int64, "I32": np.int32, "BF16": None}


def read_header(path):
    with open(path, "rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(size))
    header.pop("__metadata__", None)
    return header, 8 + size


def list_tensors(path):
    header, _ = read_header(path)
    return {name: (info["dtype"], tuple(info["shape"]))
            for name, info in header.items()}


def read_tensor(path, name):
    header, start = read_header(path)
    info = header[name]
    begin, end = info["data_offsets"]
    with open(path, "rb") as handle:
        handle.seek(start + begin)
        raw = handle.read(end - begin)
    kind = info["dtype"]
    if kind == "BF16":
        bits = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        values = bits.view(np.float32)
    else:
        values = np.frombuffer(raw, dtype=DTYPES[kind])
    return values.reshape(info["shape"]).astype(np.float32)


def candidate_tables(folder, n_genes=None):
    found = []
    for path in sorted(Path(folder).glob("*.safetensors")):
        for name, (kind, shape) in list_tensors(path).items():
            if len(shape) != 2:
                continue
            if n_genes is not None and shape[0] != n_genes:
                continue
            found.append((path, name, kind, shape))
    return found


def read_vocabulary(path):
    content = json.loads(Path(path).read_text())
    if isinstance(content, list):
        return {token: i for i, token in enumerate(content)}
    if all(isinstance(v, int) for v in content.values()):
        return content
    for value in content.values():
        if isinstance(value, dict) and all(
                isinstance(v, int) for v in value.values()):
            return value
    raise ValueError("vocabulary file has an unexpected layout")


def to_symbols(vocabulary, mapping):
    symbols, rows = [], []
    for token, row in vocabulary.items():
        symbol = mapping.get(token)
        if symbol is not None:
            symbols.append(symbol)
            rows.append(row)
    return np.array(symbols), np.array(rows)
