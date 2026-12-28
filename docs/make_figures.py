"""Generate the figures of HOW_IT_WORKS.md.

    python docs/make_figures.py
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data import load  # noqa: E402

OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
B = np.array(list(b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"))
GOLF, INK, MUTED = "#d0632b", "#222222", "#6b665d"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
d = np.gradient


def features(x):
    return np.fft.irfftn(x * d(d(x))).T[:, :3].flat[:57]


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def sym(ax, img, title):
    m = np.abs(img).max() or 1
    ax.imshow(img, cmap="RdBu_r", vmin=-m, vmax=m)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


images, labels = load("test")
x = images[0].astype(float) / 255

# 1. second derivatives and their product with the image
H = np.array(d(d(x)))
names = {(0, 0): r"$\partial_c X-\partial_r X$", (0, 1): r"$\partial_c X-\partial_r X$",
         (1, 0): r"$\partial_r\partial_r X$", (1, 1): r"$\partial_r\partial_c X$",
         (2, 0): r"$\partial_c\partial_r X$", (2, 1): r"$\partial_c\partial_c X$"}
fig, axes = plt.subplots(2, 7, figsize=(14, 4.4))
axes[0, 0].imshow(x, cmap="gray_r"); axes[0, 0].set_title("$X$"); axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])
axes[1, 0].axis("off")
axes[1, 0].text(0.5, 0.5, r"$P = X \odot H$", ha="center", va="center", fontsize=13)
for k, (a, b) in enumerate(names):
    sym(axes[0, k + 1], H[a, b], f"$H_{{{a}{b}}}$ = " + names[a, b])
    sym(axes[1, k + 1], x * H[a, b], f"$P_{{{a}{b}}}$")
save(fig, "derivatives.png")

# 2. cosine patterns behind the features (a = b = 0)
p, q = np.meshgrid(range(28), range(28), indexing="ij")
fig, axes = plt.subplots(3, 4, figsize=(8, 6.4))
for i in range(3):
    for j in range(4):
        sym(axes[i, j], np.cos(2 * np.pi * (i * p / 28 + j * q / 54)), f"$i={i},\\ j={j}$")
save(fig, "cosines.png")

# 3. mean feature vector of each digit
F = np.array([features(im.astype(float) / 255) for im in images])
Z = (F - F.mean(0)) / (F.std(0) + 1e-12)
M = np.array([Z[labels == k].mean(0) for k in range(10)])
fig, ax = plt.subplots(figsize=(12, 3))
m = np.abs(M).max()
im = ax.imshow(M, cmap="RdBu_r", vmin=-m, vmax=m, aspect="auto")
ax.set_yticks(range(10)); ax.set_ylabel("digit"); ax.set_xlabel("feature index $m$")
fig.colorbar(im, ax=ax, label="mean standardized value", pad=0.01)
save(fig, "features.png")

# 4. the weight matrix
W = B ** np.c_[11:21]
fig, ax = plt.subplots(figsize=(12, 3))
im = ax.imshow(W / 2.0**63, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
zy, zx = np.nonzero(W == 0)
ax.scatter(zx, zy, marker="x", s=14, color=INK, linewidths=0.8, label="$W_{km}=0$")
ax.set_yticks(range(10)); ax.set_ylabel("digit $k$"); ax.set_xlabel("feature index $m$")
ax.set_xticks(range(0, 57, 4))
ax.legend(loc="upper right", bbox_to_anchor=(1, 1.22), frameon=False)
fig.colorbar(im, ax=ax, label=r"$W_{km}/2^{63}$", pad=0.01)
save(fig, "weights.png")

# 5. accuracy of random 57-byte strings
rng = np.random.default_rng(0)
acc = []
for _ in range(200):
    R = (rng.integers(32, 127, 57) ** np.c_[11:21]).astype(float)
    acc.append(np.mean(np.argmin(F @ R.T, 1) == labels))
given = np.mean(np.argmin(F @ W.astype(float).T, 1) == labels)
fig, ax = plt.subplots(figsize=(8, 3))
ax.hist(np.array(acc) * 100, bins=np.arange(0, 101, 2), color="#9c968b", label="200 random strings")
ax.axvline(given * 100, color=GOLF, lw=2, label=f"the string of mnist.py ({given:.2%})")
ax.axvline(10, color=INK, lw=1, ls="--", label="chance (10%)")
ax.set_xlabel("test accuracy (%)"); ax.set_ylabel("count"); ax.set_xlim(0, 100)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
save(fig, "random_strings.png")
