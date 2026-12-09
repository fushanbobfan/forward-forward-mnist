"""MNIST loading for the Forward-Forward and backprop runs.

The four IDX files are fetched once into data/ and checked against their MD5 sums. Splits follow
Section 3.1 of Hinton (2022): the first 50,000 official training images for training, the last 10,000
for validation, and the official 10,000 test images for the reported test error.
"""
import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path(__file__).resolve().parent / "data"
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
}


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def fetch():
    """Download any missing file and verify every checksum. Returns {name: md5}."""
    DATA_DIR.mkdir(exist_ok=True)
    sums = {}
    for name, (fname, expected) in FILES.items():
        path = DATA_DIR / fname
        if not path.exists():
            urllib.request.urlretrieve(MIRROR + fname, path)
        got = md5(path)
        if got != expected:
            raise RuntimeError(f"{fname}: md5 {got}, expected {expected}")
        sums[fname] = got
    return sums


def read_idx(path):
    with gzip.open(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        ndim = magic & 0xFF
        shape = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)


def load():
    """Images as float32 in [0, 1] with shape (n, 784); labels as int64."""
    fetch()
    out = {}
    for split in ("train", "test"):
        x = read_idx(DATA_DIR / FILES[f"{split}_images"][0]).reshape(-1, 784)
        y = read_idx(DATA_DIR / FILES[f"{split}_labels"][0])
        out[split] = (torch.from_numpy(x.astype(np.float32) / 255.0), torch.from_numpy(y.astype(np.int64)))
    x, y = out["train"]
    return {
        "train": (x[:50000], y[:50000]),
        "valid": (x[50000:], y[50000:]),
        "test": out["test"],
    }


if __name__ == "__main__":
    print(fetch())
    d = load()
    for k, (x, y) in d.items():
        print(k, tuple(x.shape), tuple(y.shape), float(x.min()), float(x.max()), torch.bincount(y).tolist())
