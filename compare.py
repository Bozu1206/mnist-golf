"""Compare mnist.py (3 lines, 57 bytes of weights) with the trained CNN."""
import pathlib
import time

import numpy as np
import torch

import classify
import cnn
from data import load

ROOT = pathlib.Path(__file__).parent


def run(predict, images):
    start = time.perf_counter()
    preds = np.array([predict(x) for x in images])
    return preds, (time.perf_counter() - start) / len(images)


def main():
    if not cnn.WEIGHTS.exists():
        cnn.train()
    images, labels = load("test")
    golf, golf_t = run(classify.predict, images)
    net, net_t = run(cnn.predict, images)
    model = cnn.make_model()
    n_params = sum(p.numel() for p in model.parameters())
    rows = [
        ("", "mnist.py", "CNN"),
        ("précision (test)", f"{np.mean(golf == labels):.2%}", f"{np.mean(net == labels):.2%}"),
        ("paramètres", "57 octets", f"{n_params:,}".replace(",", " ")),
        ("taille", f"{(ROOT / 'mnist.py').stat().st_size} o de code",
         f"{cnn.WEIGHTS.stat().st_size / 1024:.0f} Ko de poids"),
        ("entraînement", "graine pré-calculée", "3 époques"),
        ("temps / image", f"{golf_t * 1e3:.2f} ms", f"{net_t * 1e3:.2f} ms"),
    ]
    for r in rows:
        print(f"{r[0]:<18}{r[1]:>18}{r[2]:>18}")
    print(f"\nles deux justes : {np.mean((golf == labels) & (net == labels)):.2%}, "
          f"seul le CNN juste : {np.mean((golf != labels) & (net == labels)):.2%}, "
          f"seul mnist.py juste : {np.mean((golf == labels) & (net != labels)):.2%}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
