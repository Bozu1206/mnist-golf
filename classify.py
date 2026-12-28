"""Wrapper around mnist.py: runs the golfed snippet on a 28x28 image."""
import pathlib
import warnings

import numpy as np

_SRC = compile((pathlib.Path(__file__).parent / "mnist.py").read_text(), "mnist.py", "exec")


def predict(image):
    """Return the predicted digit (0-9) for a 28x28 image (any scale)."""
    env = {"X": np.asarray(image, dtype=float)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # integer overflow in the weights is intentional
        exec(_SRC, env)
    return int(env["p"])
