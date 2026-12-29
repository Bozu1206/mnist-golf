# mnist-golf

An MNIST classifier in three lines of NumPy, with no training at run time, [found by Miles Cranmer using Astra and PySR](https://x.com/MilesCranmer/status/2137236204248764563) : 

```python
from numpy import*
d=gradient
p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

`X` is a 28×28 image and `p` the predicted digit. It gets **95.11%** of the 10,000 MNIST test images right.

[HOW_IT_WORKS.md](HOW_IT_WORKS.md) explains the code step by step, with the mathematics and figures.

## Usage

```bash
pip install numpy torch
python evaluate.py        # downloads the test set and measures the accuracy
python evaluate.py 1000   # on the first 1000 images only
python server.py          # drawing interface at http://localhost:8000
```

From Python:

```python
from classify import predict
predict(image)  # 28x28 image, any scale (0-255 or 0-1)
```

## Comparison with a CNN

`cnn.py` trains a small CNN (2 convolutions and 2 dense layers, 3 epochs, about 15 s on an M-series Mac) and saves its weights to `cnn.pt`. `compare.py` evaluates both models on the 10,000 test images:

|                 | mnist.py       | CNN              |
|-----------------|----------------|------------------|
| test accuracy   | 95.11%         | 98.61%           |
| parameters      | 57 bytes       | 105,866          |
| size            | 155 B of code  | 417 KB of weights|
| time per image  | 0.18 ms        | 0.10 ms          |

Both are right on 94.58% of the images, only the CNN on 4.03%, only `mnist.py` on 0.53%.

```bash
python cnn.py             # retrains the CNN (optional, cnn.pt is included)
python compare.py
```

The drawing interface shows the predictions of both models side by side, and below them the comparison: this table, the share of images each model gets right, and the error rate per digit. At startup the server evaluates both models on the test set, which takes a few seconds.

## Files

- `mnist.py`: the golfed code, unchanged.
- `classify.py`: `predict(image)` runs `mnist.py` on one image.
- `evaluate.py`: measures the accuracy of `mnist.py` on the MNIST test set.
- `cnn.py`, `cnn.pt`: the comparison CNN and its trained weights.
- `compare.py`: compares both models on the test set.
- `data.py`: downloads and reads MNIST.
- `server.py`, `draw.html`: the drawing interface. The drawing is cropped, scaled to 20×20 and centered on its center of mass in a 28×28 image, as in MNIST.
- `HOW_IT_WORKS.md`: the mathematics of `mnist.py` and of the CNN.
- `docs/make_figures.py`, `docs/experiments.py`: the figures and extra numbers of `HOW_IT_WORKS.md`.
