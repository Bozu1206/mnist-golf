"""Numbers quoted in HOW_IT_WORKS.md that are not printed by compare.py.

    python docs/experiments.py
"""
import pathlib
import sys
import warnings

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data import load  # noqa: E402

warnings.simplefilter("ignore")  # integer overflow in the weights is intentional
B = np.array(list(b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"))
d = np.gradient


def features(images):
    return np.array([np.fft.irfftn(x * d(d(x))).T[:, :3].flat[:57] for x in images.astype(float) / 255])


def logistic(train_x, train_y, test_x, test_y, iters):
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    model = torch.nn.Linear(train_x.shape[1], 10)
    opt = torch.optim.LBFGS(model.parameters(), max_iter=iters)
    x, y = t(train_x), torch.tensor(train_y.astype(np.int64))

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        return loss

    opt.step(closure)
    return np.mean(model(t(test_x)).argmax(1).numpy() == test_y)


def main():
    torch.manual_seed(0)
    xtr, ytr = load("train")
    xte, yte = load("test")
    ftr, fte = features(xtr), features(xte)
    W = B ** np.c_[11:21]
    print(f"mnist.py weights:                 {np.mean(np.argmin(fte @ W.astype(float).T, 1) == yte):.2%}")
    print(f"zero weights: {(W == 0).sum()}, all-zero columns: {list(np.nonzero((W == 0).all(0))[0])}")

    rng = np.random.default_rng(0)
    acc = [np.mean(np.argmin(fte @ (rng.integers(32, 127, 57) ** np.c_[11:21]).astype(float).T, 1) == yte)
           for _ in range(200)]
    print(f"200 random strings:               mean {np.mean(acc):.2%}, best {np.max(acc):.2%}")

    mu, sd = ftr.mean(0), ftr.std(0) + 1e-12
    ztr, zte = (ftr - mu) / sd, (fte - mu) / sd
    ls = np.linalg.lstsq(np.c_[ztr, np.ones(len(ztr))], np.eye(10)[ytr], rcond=None)[0]
    print(f"least squares on the 57 features: {np.mean(np.argmax(np.c_[zte, np.ones(len(zte))] @ ls, 1) == yte):.2%}")
    print(f"logistic on the 57 features:      {logistic(ztr, ytr, zte, yte, 500):.2%}")
    print(f"logistic on the 784 raw pixels:   "
          f"{logistic(xtr.reshape(-1, 784) / 255, ytr, xte.reshape(-1, 784) / 255, yte, 300):.2%}")


if __name__ == "__main__":
    main()
