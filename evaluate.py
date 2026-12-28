"""Measure the accuracy of mnist.py on the MNIST test set."""
import sys

import numpy as np

from classify import predict
from data import load


def main():
    images, labels = load("test")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(labels)
    preds = np.array([predict(x) for x in images[:n]])
    print(f"accuracy: {np.mean(preds == labels[:n]):.2%} on {n} test images")


if __name__ == "__main__":
    main()
