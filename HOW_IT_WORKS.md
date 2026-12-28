# How mnist.py works

The file `mnist.py` classifies handwritten digits in three lines of NumPy:

```python
from numpy import*
d=gradient
p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

Given a $28 \times 28$ image `X`, it sets `p` to the predicted digit. It gets 95.11% of the 10,000 MNIST test images right. This document writes the code as mathematics, one step at a time, and then compares it with a small convolutional network trained on the same data.

You need linear algebra, partial derivatives and some familiarity with the discrete Fourier transform. Every formula below was checked numerically against the code.

## Contents

1. [Overview](#1-overview)
2. [Discrete derivatives](#2-discrete-derivatives)
3. [Weighting by the image](#3-weighting-by-the-image)
4. [The inverse real Fourier transform](#4-the-inverse-real-fourier-transform)
5. [Keeping 57 coefficients](#5-keeping-57-coefficients)
6. [Weights from 57 bytes](#6-weights-from-57-bytes)
7. [The decision](#7-the-decision)
8. [The whole model in one formula](#8-the-whole-model-in-one-formula)
9. [Is the string special?](#9-is-the-string-special)
10. [The CNN used for comparison](#10-the-cnn-used-for-comparison)
11. [Reproducing the numbers](#11-reproducing-the-numbers)

## 1. Overview

The classifier is linear: it computes a feature vector $f \in \mathbb{R}^{57}$ from the image, multiplies it by a fixed matrix $W \in \mathbb{R}^{10 \times 57}$ and returns the index of the smallest of the ten scores. The features are a nonlinear function of the pixels, and the weights are generated from a 57-character string.

```mermaid
flowchart LR
    X["image X<br/>28 × 28"] --> H["second derivatives<br/>H = ∇∇X<br/>3 × 2 × 28 × 28"]
    X --> P
    H --> P["product<br/>P = X ⊙ H"]
    P --> F["inverse real FFT<br/>F = irfftn(P)<br/>3 × 2 × 28 × 54"]
    F --> f["57 coefficients<br/>f ∈ ℝ⁵⁷"]
    S["57-byte string"] --> W["weights<br/>W = bytes^(11..20) mod 2⁶⁴<br/>10 × 57"]
    W --> s["scores<br/>σ = W f ∈ ℝ¹⁰"]
    f --> s
    s --> y["prediction<br/>argmin σ"]
```

Here is what each piece of code does:

| code | mathematics | section |
|---|---|---|
| `d=gradient` | discrete partial derivative | [2](#2-discrete-derivatives) |
| `d(d(X))` | tensor $H$ of second derivatives | [2](#2-discrete-derivatives) |
| `X*d(d(X))` | $P = X \odot H$ | [3](#3-weighting-by-the-image) |
| `fft.irfftn(...)` | $F$, a cosine transform of $P$ | [4](#4-the-inverse-real-fourier-transform) |
| `.T[:,:3].flat[:57]` | $f$, 57 low-frequency entries of $F$ | [5](#5-keeping-57-coefficients) |
| `[*b"..."]**c_[11:21]` | $W$, powers of the bytes modulo $2^{64}$ | [6](#6-weights-from-57-bytes) |
| `argmin(... @ ...)` | $\hat y = \arg\min_k (Wf)_k$ | [7](#7-the-decision) |

Notation: $X_{pq}$ is the pixel in row $p$ and column $q$, with $p, q \in \lbrace 0, \dots, 27 \rbrace$. Indices start at 0, as in NumPy. $\partial_r$ is the derivative along the rows (downwards) and $\partial_c$ the derivative along the columns (to the right).

## 2. Discrete derivatives

`numpy.gradient` approximates the derivative of a sampled function. For a vector $g = (g_0, \dots, g_{n-1})$ with unit spacing it returns

```math
(\nabla g)_k =
\begin{cases}
g_1 - g_0 & k = 0, \\[2pt]
\dfrac{g_{k+1} - g_{k-1}}{2} & 0 < k < n-1, \\[8pt]
g_{n-1} - g_{n-2} & k = n-1.
\end{cases}
```

Inside the vector this is the central difference, and at the two ends a one-sided difference. Applied to an array, `gradient` returns one such derivative per axis. For the image it returns two arrays,

```math
\texttt{d(X)} = \big[\, \partial_r X,\ \partial_c X \,\big],
\qquad
(\partial_r X)_{pq} \approx \frac{X_{p+1,q} - X_{p-1,q}}{2},
\quad
(\partial_c X)_{pq} \approx \frac{X_{p,q+1} - X_{p,q-1}}{2}.
```

The second call, `d(d(X))`, receives this list. NumPy stacks it into one array $G \in \mathbb{R}^{2 \times 28 \times 28}$ with $G_0 = \partial_r X$ and $G_1 = \partial_c X$, and differentiates $G$ along each of its three axes:

* Axis 0 has length 2, so both entries of its derivative equal the one-sided difference $G_1 - G_0 = \partial_c X - \partial_r X$.
* Axis 1 is the row axis and gives $\partial_r G_v$.
* Axis 2 is the column axis and gives $\partial_c G_v$.

The result is a tensor $H \in \mathbb{R}^{3 \times 2 \times 28 \times 28}$ whose six $28 \times 28$ slices $H_{uv}$ are

```math
H =
\begin{pmatrix}
H_{00} & H_{01} \\
H_{10} & H_{11} \\
H_{20} & H_{21}
\end{pmatrix}
=
\begin{pmatrix}
\partial_c X - \partial_r X & \partial_c X - \partial_r X \\
\partial_r \partial_r X & \partial_r \partial_c X \\
\partial_c \partial_r X & \partial_c \partial_c X
\end{pmatrix}.
```

The last two rows hold the four entries of the discrete Hessian of the image. The Hessian measures curvature: it is large where the intensity bends, which for a digit means along both sides of each pen stroke. The first row is an artefact of applying `gradient` to a list. It holds first derivatives, and its two slices are identical.

![The image, the six slices of H and the six slices of P](docs/figures/derivatives.png)

Top: a test image (a 7) and the six slices of $H$. Bottom: the same slices multiplied by the image. Red is positive, blue negative.

## 3. Weighting by the image

`X*d(d(X))` multiplies every slice of $H$ by the image, pixel by pixel (NumPy broadcasts $X$ over the first two axes):

```math
P_{uvpq} = X_{pq} \, H_{uvpq},
\qquad P \in \mathbb{R}^{3 \times 2 \times 28 \times 28}.
```

The product keeps the derivatives only where there is ink, so the background and the outer edge of each stroke disappear. Compare the two rows of the figure above: in the bottom row only the middle of each stroke remains.

$H$ is linear in $X$, so $P$ is quadratic in $X$. This is the only nonlinear step of the model, and it explains the scale invariance shown in [section 7](#7-the-decision).

## 4. The inverse real Fourier transform

### The discrete Fourier transform

For a vector $x \in \mathbb{C}^N$, the discrete Fourier transform (DFT) and its inverse are

```math
\hat x_k = \sum_{n=0}^{N-1} x_n \, e^{-2\pi \mathrm{i}\, kn/N},
\qquad
x_n = \frac{1}{N} \sum_{k=0}^{N-1} \hat x_k \, e^{+2\pi \mathrm{i}\, kn/N}.
```

The transform of a real signal satisfies $\hat x_{N-k} = \overline{\hat x_k}$, so half of the spectrum determines the other half. NumPy uses this to store only the first $N/2 + 1$ coefficients. Its function `irfft` goes the other way: it takes such a half-spectrum of length $m$, completes it by symmetry, and returns a real signal of length $N = 2(m-1)$. In the multidimensional version `irfftn`, the last axis is handled this way and the other axes get an ordinary inverse DFT.

### What irfftn computes here

`mnist.py` gives `irfftn` the real array $P$ of shape $3 \times 2 \times 28 \times 28$. The function does not know that $P$ is an image. It reads it as a spectrum whose last axis is a half-spectrum of length 28, and returns a real array

```math
F = \texttt{irfftn}(P) \in \mathbb{R}^{3 \times 2 \times 28 \times 54},
\qquad 54 = 2\,(28 - 1).
```

Because $P$ is real, $F$ can be written as a single sum of cosines. Let $N = 3 \cdot 2 \cdot 28 \cdot 54 = 9072$. Then

```math
\boxed{\;
F_{abst} = \frac{1}{N} \sum_{u=0}^{2} \sum_{v=0}^{1} \sum_{p=0}^{27} \sum_{q=0}^{27}
\omega_q \, P_{uvpq} \cos\!\Big( 2\pi \Big( \frac{au}{3} + \frac{bv}{2} + \frac{sp}{28} + \frac{tq}{54} \Big) \Big)
\;}
```

with $\omega_0 = \omega_{27} = 1$ and $\omega_q = 2$ for the other $q$.

**Derivation.** First, `irfftn` applies the inverse DFT on the first three axes:

```math
Y_{absq} = \frac{1}{3 \cdot 2 \cdot 28} \sum_{u,v,p} P_{uvpq} \, e^{\mathrm{i}\theta},
\qquad
\theta = 2\pi \Big( \frac{au}{3} + \frac{bv}{2} + \frac{sp}{28} \Big).
```

Then `irfft` treats $(Y_{abs0}, \dots, Y_{abs,27})$ as the first half of a spectrum of length 54. It sets $Y_{abs,54-q} = \overline{Y_{absq}}$ and drops the imaginary parts of $Y_{abs0}$ and $Y_{abs,27}$. The inverse DFT of this symmetric spectrum is

```math
F_{abst} = \frac{1}{54} \sum_{q=0}^{27} \omega_q \, \mathrm{Re}\!\left( Y_{absq} \, e^{2\pi \mathrm{i}\, tq/54} \right),
```

since each pair $q, 54-q$ adds up to twice a real part, while $q = 0$ and $q = 27$ have no partner. Substituting $Y$ and using $\mathrm{Re}(c\,e^{\mathrm{i}\phi}) = c \cos \phi$ for real $c$ gives the boxed formula.

### Reading the formula

Each entry $F_{abst}$ is the inner product of $P$ with a fixed cosine pattern, so $F$ is a linear transform of $P$. The four output indices play different roles:

* $s$ is a frequency along the rows: the pattern completes $s$ periods over the 28 rows.
* $t$ is a frequency along the columns, but with period 54 instead of 28. Over the 28 columns of the image the pattern completes only about $t/2$ periods.
* $b$ mixes the two slices $v = 0, 1$ with weights $\cos(\pi b v)$: their sum for $b = 0$, their difference for $b = 1$.
* $a$ mixes the three derivative types $u = 0, 1, 2$ in the same way, with weights $\cos(2\pi a u / 3)$.

The four phases add up inside one cosine, so this description holds exactly when the other indices are zero. In general the mixes interact through the identity $\cos(\alpha + \beta) = \cos\alpha \cos\beta - \sin\alpha \sin\beta$.

## 5. Keeping 57 coefficients

The expression `.T[:,:3].flat[:57]` selects the features. `.T` reverses the order of the axes, so that `F.T[t, s, b, a]` $= F_{abst}$ and the shape becomes $54 \times 28 \times 2 \times 3$. `[:,:3]` keeps $s \in \lbrace 0, 1, 2 \rbrace$, and `.flat[:57]` reads the result in row-major order (last index fastest) and keeps the first 57 entries. Feature $m$ is therefore

```math
f_m = F_{abst}
\quad\text{with}\quad
m = 18\,t + 6\,s + 3\,b + a,
```

for $t \in \lbrace 0, 1, 2 \rbrace$, $s \in \lbrace 0, 1, 2 \rbrace$, $b \in \lbrace 0, 1 \rbrace$, $a \in \lbrace 0, 1, 2 \rbrace$. That makes $3 \cdot 3 \cdot 2 \cdot 3 = 54$ features. The last three, $m = 54, 55, 56$, have $t = 3$, $s = b = 0$ and $a = 0, 1, 2$.

All the selected frequencies are low. With $a = b = 0$, the patterns that multiply $P$ are $\cos(2\pi(sp/28 + tq/54))$:

![The cosine patterns for s = 0..2 and t = 0..3](docs/figures/cosines.png)

The twelve cosine patterns $\cos(2\pi(sp/28 + tq/54))$ for $s = 0, 1, 2$ (rows) and $t = 0, \dots, 3$ (columns), on the $28 \times 28$ grid.

The features are coarse, smooth averages. They record roughly where the curvature of the strokes lies in the image and in which direction, without the fine detail. The average over all test images of each standardized feature already differs a lot from one digit to the next:

![Mean standardized feature for each digit](docs/figures/features.png)

Each row is a digit and each column one of the 57 features. Every feature is standardized (mean 0, standard deviation 1 over the test set) and then averaged over the test images of each digit.

## 6. Weights from 57 bytes

### The power construction

`[*b"..."]` turns the string into the list of its 57 byte values $\beta_0, \dots, \beta_{56}$, which are ASCII codes between 32 and 124 (for example `+` is 43 and `0` is 48). `c_[11:21]` is the column vector $(11, 12, \dots, 20)^\top$. The power broadcasts to a $10 \times 57$ matrix:

```math
W_{km} = \beta_m^{\,k+11}, \qquad k = 0, \dots, 9, \quad m = 0, \dots, 56.
```

The exponents are large: $43^{20}$ has 33 digits. NumPy computes the powers in 64-bit signed integers (`int64`) and does not raise an error when the result overflows. The value wraps around, which means the arithmetic is done modulo $2^{64}$ and the result is read in two's complement:

```math
W_{km} = \phi\!\left( \beta_m^{\,k+11} \right),
\qquad
\phi(n) = \big( (n + 2^{63}) \bmod 2^{64} \big) - 2^{63} \in [-2^{63}, 2^{63}).
```

The product with $f$ converts $W$ to floating point. A `float64` stores 53 bits of mantissa, so the conversion has a relative error of at most $2^{-53}$, which does not matter here.

Modular powers behave much like random numbers, and the weights look like noise:

![The weight matrix W divided by 2^63](docs/figures/weights.png)

$W_{km} / 2^{63}$ for each digit $k$ (rows) and feature $m$ (columns). Crosses mark weights equal to zero.

### Why some weights are zero

Write a byte as $\beta = 2^e \cdot o$ with $o$ odd. Then $\beta^n = 2^{en} o^n$ is divisible by $2^{64}$, and wraps to 0, exactly when $e\,n \geq 64$. Odd bytes ($e = 0$) never give zero. The string has six bytes with $e \geq 4$:

| byte | value | $e$ | zero for exponents | digits $k$ affected |
|---|---|---|---|---|
| `@` (position 54) | $64 = 2^6$ | 6 | $n \geq 11$ | all ten |
| space (41) | $32 = 2^5$ | 5 | $n \geq 13$ | $k \geq 2$ |
| `0` (1 and 40), `P` (56), `p` (35) | $48, 80, 112 = 2^4 \cdot \text{odd}$ | 4 | $n \geq 16$ | $k \geq 5$ |

That makes $10 + 8 + 4 \cdot 5 = 38$ zero weights. Column 54 is entirely zero, so feature $f_{54}$ has no effect on the prediction and the model in fact uses 56 features.

## 7. The decision

The ten scores are $\sigma = W f \in \mathbb{R}^{10}$, and the prediction is the digit with the smallest score:

```math
\hat y = \arg\min_{k \in \lbrace 0, \dots, 9 \rbrace} \sigma_k = \arg\min_k \sum_{m=0}^{56} W_{km} f_m .
```

Taking the minimum instead of the usual maximum is just a sign convention: $\arg\min_k \sigma_k = \arg\max_k (-\sigma_k)$, and $-W$ is as valid a weight matrix as $W$.

**Scale invariance.** Let $c \neq 0$ be a constant. The derivatives are linear, so $H(cX) = c\,H(X)$ and $P(cX) = c^2 P(X)$. The Fourier transform and the selection are linear too, so $f(cX) = c^2 f(X)$ and $\sigma(cX) = c^2 \sigma(X)$. Since $c^2 > 0$, the smallest score stays the smallest:

```math
\hat y(cX) = \hat y(X) \qquad \text{for every } c \neq 0.
```

The image can therefore be given with values in $[0, 255]$, in $[0, 1]$, or even with its sign flipped, and the prediction is the same.

## 8. The whole model in one formula

Putting sections 2 to 7 together:

```math
\hat y(X) = \arg\min_{k} \sum_{(a,b,s,t) \in \mathcal{I}} \phi\!\left(\beta_{m}^{\,k+11}\right)
\frac{1}{9072} \sum_{u,v,p,q} \omega_q \, X_{pq} \, H_{uvpq}(X) \cos\!\Big( 2\pi \Big( \frac{au}{3} + \frac{bv}{2} + \frac{sp}{28} + \frac{tq}{54} \Big) \Big),
```

where $m = 18t + 6s + 3b + a$, $\mathcal{I}$ is the set of the 57 index tuples of [section 5](#5-keeping-57-coefficients), and $H(X)$ is the tensor of second derivatives of [section 2](#2-discrete-derivatives).

In words: the model computes 57 smooth, low-frequency averages of "image times curvature", then scores them with weights drawn from the powers of 57 bytes modulo $2^{64}$.

## 9. Is the string special?

The weights look random, so a random string might seem to work just as well. It does not. The figure below shows the test accuracy of 200 strings of 57 random printable characters, used with the same features:

![Accuracy of random strings](docs/figures/random_strings.png)

Random strings reach 9.22% on average, which is chance level for ten classes, and 21.92% at best. The string in `mnist.py` reaches 95.11%. There are $95^{57} \approx 10^{113}$ strings of 57 printable characters, so finding a good one by luck is out of the question. Most likely the author searched for it, for example by changing one character at a time and keeping the change when the training accuracy improved. The code does not say how it was found.

The features themselves can also be judged without the string. The table compares linear classifiers trained on the 60,000 training images:

| linear classifier | input | test accuracy |
|---|---|---|
| least squares on one-hot labels | the 57 features | 94.43% |
| `mnist.py` (weights from the string) | the 57 features | 95.11% |
| logistic regression | the 784 raw pixels | 92.30% |
| logistic regression | the 57 features | 97.66% |

With trained weights the same 57 features reach 97.66%, more than a logistic regression on all 784 pixels. The step from pixels to features does most of the work. The string encodes a weight matrix that comes within 2.6 points of the trained logistic regression, in 57 bytes where the regression stores 580 floating-point parameters.

## 10. The CNN used for comparison

`cnn.py` trains a small convolutional neural network (CNN) on the same data. The input is the image scaled to $[0, 1]$.

```mermaid
flowchart LR
    X["image<br/>1 × 28 × 28"] --> C1["conv 3×3, 16 filters<br/>+ ReLU"]
    C1 --> M1["max-pool 2×2<br/>16 × 14 × 14"]
    M1 --> C2["conv 3×3, 32 filters<br/>+ ReLU"]
    C2 --> M2["max-pool 2×2<br/>32 × 7 × 7"]
    M2 --> L1["dense 1568 → 64<br/>+ ReLU"]
    L1 --> L2["dense 64 → 10"]
    L2 --> Y["argmax"]
```

A convolution layer with $C_\text{in}$ input channels and $C_\text{out}$ filters computes, for each output channel $o$,

```math
Z_{o,p,q} = b_o + \sum_{c=1}^{C_\text{in}} \sum_{i=-1}^{1} \sum_{j=-1}^{1} K_{o,c,i,j} \, A_{c,\,p+i,\,q+j},
```

with zero padding at the border, so a $28 \times 28$ input gives a $28 \times 28$ output. The ReLU sets negative values to zero, $\mathrm{ReLU}(z) = \max(z, 0)$, and the $2 \times 2$ max-pool keeps the largest value of each $2 \times 2$ block, which halves the height and the width. The two dense layers are affine maps $z \mapsto Vz + c$.

The network has 105,866 parameters:

| layer | weights | biases | total |
|---|---|---|---|
| conv 1 | $16 \cdot 1 \cdot 3 \cdot 3 = 144$ | 16 | 160 |
| conv 2 | $32 \cdot 16 \cdot 3 \cdot 3 = 4608$ | 32 | 4,640 |
| dense 1 | $1568 \cdot 64 = 100{,}352$ | 64 | 100,416 |
| dense 2 | $64 \cdot 10 = 640$ | 10 | 650 |

All parameters $\theta$ are learned by minimizing the cross-entropy between the softmax of the output $z = g_\theta(X)$ and the true label $y$:

```math
\mathcal{L}(\theta) = \frac{1}{n} \sum_{i=1}^{n} -\log \frac{e^{z_{y_i}}}{\sum_{k=0}^{9} e^{z_k}} .
```

The optimizer is Adam with learning rate $10^{-3}$, mini-batches of 128 images and 3 passes over the 60,000 training images. Training takes about 15 seconds on an Apple M-series laptop.

The two models compared on the test set:

| | `mnist.py` | CNN |
|---|---|---|
| test accuracy | 95.11% | 98.61% |
| errors out of 10,000 | 489 | 139 |
| parameters | 57 bytes | 105,866 floats |
| size | 155 bytes of code | 417 KB of weights |
| time per image | 0.18 ms | 0.10 ms |

Both are right on 94.58% of the images, only the CNN on 4.03%, only `mnist.py` on 0.53%, and neither on 0.86%. The CNN makes 3.5 times fewer errors and stores about 7,500 times more bytes of parameters (417 KB against 57 bytes). The error rate of `mnist.py` is highest on 8 (8.3%), 9 (6.9%) and 7 (6.8%), and lowest on 6 and 1 (2.2% and 2.3%). The drawing interface (`python server.py`) shows the error rate of both models for every digit.

## 11. Reproducing the numbers

```bash
pip install numpy torch matplotlib
python evaluate.py              # accuracy of mnist.py
python cnn.py                   # trains the CNN (cnn.pt is already provided)
python compare.py               # the comparison table of section 10
python docs/experiments.py      # the numbers of sections 6 and 9
python docs/make_figures.py     # the figures of this document
```

The times per image depend on the machine.
