"""A small CNN to compare against mnist.py.

    python cnn.py        # trains and saves cnn.pt
"""
import pathlib

import numpy as np
import torch
from torch import nn

from data import load

WEIGHTS = pathlib.Path(__file__).parent / "cnn.pt"


def make_model():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16x14x14
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32x7x7
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
        nn.Linear(64, 10),
    )


def to_tensor(images):
    """uint8 or float images [n,28,28] in 0-255 -> float tensor [n,1,28,28] in 0-1."""
    return torch.as_tensor(np.asarray(images, dtype=np.float32) / 255).unsqueeze(1)


_model = None


def predict(image):
    """Return the predicted digit (0-9) for a 28x28 image in 0-255."""
    global _model
    if _model is None:
        _model = make_model()
        _model.load_state_dict(torch.load(WEIGHTS))
        _model.eval()
    with torch.no_grad():
        return int(_model(to_tensor([image])).argmax())


def train(epochs=3, batch_size=128, seed=0):
    torch.manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    images, labels = load("train")
    x, y = to_tensor(images).to(device), torch.as_tensor(labels.astype(np.int64)).to(device)
    model = make_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x), device=device)
        total = 0.0
        for i in range(0, len(x), batch_size):
            idx = perm[i:i + batch_size]
            loss = loss_fn(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {epoch + 1}/{epochs}  loss {total / len(x):.4f}")
    torch.save(model.cpu().state_dict(), WEIGHTS)
    print(f"saved {WEIGHTS.name}")


if __name__ == "__main__":
    train()
