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


def stats():
    """Evaluate both models on the MNIST test set and return a JSON-friendly dict."""
    if not cnn.WEIGHTS.exists():
        cnn.train()
    torch.set_num_threads(1)
    images, labels = load("test")
    golf, golf_t = run(classify.predict, images)
    net, net_t = run(cnn.predict, images)
    ok_g, ok_c = golf == labels, net == labels

    def model(preds, ok, t, params, size):
        return {
            "accuracy": float(ok.mean()),
            "per_digit": [float(ok[labels == k].mean()) for k in range(10)],
            "ms_per_image": t * 1e3,
            "params": params,
            "size": size,
        }

    n_params = sum(p.numel() for p in cnn.make_model().parameters())
    return {
        "n": len(labels),
        "golf": model(golf, ok_g, golf_t, "57 octets",
                      f"{(ROOT / 'mnist.py').stat().st_size} o de code"),
        "cnn": model(net, ok_c, net_t, f"{n_params:,}".replace(",", " "),
                     f"{cnn.WEIGHTS.stat().st_size / 1024:.0f} Ko de poids"),
        "both": float((ok_g & ok_c).mean()),
        "only_cnn": float((~ok_g & ok_c).mean()),
        "only_golf": float((ok_g & ~ok_c).mean()),
        "neither": float((~ok_g & ~ok_c).mean()),
    }


def main():
    s = stats()
    g, c = s["golf"], s["cnn"]
    rows = [
        ("", "mnist.py", "CNN"),
        ("précision (test)", f"{g['accuracy']:.2%}", f"{c['accuracy']:.2%}"),
        ("paramètres", g["params"], c["params"]),
        ("taille", g["size"], c["size"]),
        ("temps / image", f"{g['ms_per_image']:.2f} ms", f"{c['ms_per_image']:.2f} ms"),
    ]
    for r in rows:
        print(f"{r[0]:<18}{r[1]:>18}{r[2]:>18}")
    print(f"\nles deux justes : {s['both']:.2%}, seul le CNN juste : {s['only_cnn']:.2%}, "
          f"seul mnist.py juste : {s['only_golf']:.2%}")


if __name__ == "__main__":
    main()
