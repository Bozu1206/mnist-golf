"""Download the MNIST test set and measure the accuracy of mnist.py."""
import gzip
import pathlib
import sys
import urllib.request

import numpy as np

from classify import predict

URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
DATA = pathlib.Path(__file__).parent / "data"


def load(name, offset):
    DATA.mkdir(exist_ok=True)
    path = DATA / name
    if not path.exists():
        urllib.request.urlretrieve(URL + name, path)
    return np.frombuffer(gzip.open(path).read(), np.uint8, offset=offset)


def main():
    images = load("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    labels = load("t10k-labels-idx1-ubyte.gz", 8)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(labels)
    preds = np.array([predict(x) for x in images[:n]])
    print(f"accuracy: {np.mean(preds == labels[:n]):.2%} on {n} test images")


if __name__ == "__main__":
    main()
