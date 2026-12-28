"""MNIST download and loading (cached in data/)."""
import gzip
import pathlib
import urllib.request

import numpy as np

URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
DATA = pathlib.Path(__file__).parent / "data"


def _read(name, offset):
    DATA.mkdir(exist_ok=True)
    path = DATA / name
    if not path.exists():
        urllib.request.urlretrieve(URL + name, path)
    return np.frombuffer(gzip.open(path).read(), np.uint8, offset=offset)


def load(split):
    """Return (images uint8 [n,28,28], labels uint8 [n]) for 'train' or 'test'."""
    prefix = {"train": "train", "test": "t10k"}[split]
    images = _read(f"{prefix}-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    labels = _read(f"{prefix}-labels-idx1-ubyte.gz", 8)
    return images, labels
