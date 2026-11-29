#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Build notebook 01 (source of truth): classical information.

Run from the repository root or from this directory:

    python tutorials/quantum_information_theory/build_01_classical_information.py

The generated notebook is ``01_classical_information.ipynb`` beside
this file. It holds Part I of
``quantum_information_and_information_theory.ipynb``: Shannon
entropy, mutual information, Kullback–Leibler divergence, the
binary symmetric channel, and the Hamming $[7,4]$ toy. The wording
of those cells is that notebook's text, including the shared setup
cell Part I uses. Quantum information and the PQC off-ramp remain
in the mega notebook until later extracts. This builder does not
edit the mega notebook.

The series navigation line sits in the first cell and the last cell.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _nbutil import code, md, nav_md

OUT = Path(__file__).with_name("01_classical_information.ipynb")

INTRO = r"""
This notebook is Part I of
[`quantum_information_and_information_theory.ipynb`](quantum_information_and_information_theory.ipynb):
Shannon entropy, mutual information, Kullback–Leibler divergence,
the binary symmetric channel, and the Hamming $[7,4]$ coding
bridge. The wording of those cells is that notebook's text.
Quantum information is notebook 02 (still Part II of the mega
file). Coding and the PQC off-ramp are notebook 03 (still Parts
III–IV of the mega file). The map is
[`00_series_guide.ipynb`](00_series_guide.ipynb).

`build_01_classical_information.py` is the source of truth;
rebuild this file by running that generator.
"""


def build_cells() -> list[nbf.NotebookNode]:
    cells: list[nbf.NotebookNode] = []
    cells.append(nav_md(OUT.name))
    cells.append(md(INTRO))

    # Shared setup from the mega notebook (shannon_entropy, numpy,
    # matplotlib). Part I code cells below call these names.
    cells.append(code(r"""
# Setup — QI / information-theory notebook (numpy / scipy / matplotlib)
import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import norm, eigvalsh
from scipy.linalg import logm, sqrtm

np.set_printoptions(precision=4, suppress=True)
plt.rcParams.update({"figure.figsize": (5.5, 4.0), "font.size": 11})

LOG2E = 1.0 / np.log(2.0)  # convert nat -> bit when using np.log


def shannon_entropy(p, eps=1e-16):
    # H(p) in bits for a finite probability vector
    p = np.asarray(p, dtype=float)
    p = p[p > eps]
    return -np.sum(p * np.log2(p))


print("numpy", np.__version__)
"""))

    # ---------------------------------------------------------------------------
    # Part I (extract, not rewrite)
    # ---------------------------------------------------------------------------
    cells.append(md(r"""
# Part I — Classical information

## I.1 Shannon entropy

For a discrete random variable $X$ with probabilities
$p(x)=\Pr(X=x)$, the **Shannon entropy** (in bits) is

$$
H(X)=-\sum_x p(x)\log_2 p(x),
$$

with the convention $0\log 0=0$. It is zero for a deterministic
variable and maximal for the uniform distribution on a fixed alphabet.

Joint and conditional entropies satisfy the chain rule
$H(X,Y)=H(X)+H(Y|X)$.

> **Further reading.** Cover & Thomas, Ch. 2.
"""))

    cells.append(code(r"""
# Fair coin vs biased coin vs deterministic bit

for name, p in [
    ("fair coin", [0.5, 0.5]),
    ("biased 0.9", [0.9, 0.1]),
    ("deterministic", [1.0, 0.0]),
]:
    print(f"{name:16s} H = {shannon_entropy(p):.4f} bits")

assert np.isclose(shannon_entropy([0.5, 0.5]), 1.0)
assert shannon_entropy([1.0, 0.0]) < 1e-12
"""))

    cells.append(md(r"""
## I.2 Mutual information

$$
I(X;Y)=H(X)-H(X|Y)=H(Y)-H(Y|X)=H(X)+H(Y)-H(X,Y).
$$

It measures how much knowing $Y$ reduces uncertainty about $X$.
Independent variables have $I(X;Y)=0$.

> **Further reading.** Cover & Thomas, Ch. 2.
"""))

    cells.append(code(r"""
# Joint distribution on {0,1}x{0,1}: correlated bits

P = np.array([[0.40, 0.10],
              [0.10, 0.40]], dtype=float)
assert np.isclose(P.sum(), 1.0)

p_x = P.sum(axis=1)
p_y = P.sum(axis=0)
H_x, H_y = shannon_entropy(p_x), shannon_entropy(p_y)
H_xy = shannon_entropy(P.ravel())
I_xy = H_x + H_y - H_xy
print("H(X), H(Y), H(X,Y), I(X;Y) =", H_x, H_y, H_xy, I_xy)
assert I_xy > 0
"""))

    cells.append(md(r"""
## I.3 Relative entropy (Kullback–Leibler)

For distributions $p$ and $q$ on the same finite alphabet,

$$
D(p\|q)=\sum_x p(x)\log_2\frac{p(x)}{q(x)},
$$

when $p(x)>0$ implies $q(x)>0$; otherwise one sets $D(p\|q)=\infty$.
Always $D(p\|q)\ge 0$, with equality iff $p=q$. It is not a metric
(asymmetric; triangle inequality fails).

> **Further reading.** Cover & Thomas, Ch. 2 (relative entropy).
"""))

    cells.append(code(r"""
def kl_divergence(p, q, eps=1e-16):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if np.any((p > eps) & (q <= eps)):
        return np.inf
    mask = p > eps
    return np.sum(p[mask] * np.log2(p[mask] / q[mask]))


p = np.array([0.7, 0.3])
q = np.array([0.5, 0.5])
print("D(p||q) =", kl_divergence(p, q))
print("D(q||p) =", kl_divergence(q, p))
print("D(p||p) =", kl_divergence(p, p))
assert kl_divergence(p, p) < 1e-12
assert kl_divergence(p, q) > 0
"""))

    cells.append(md(r"""
## I.4 Classical channels and the BSC

A discrete channel is a family of conditional distributions
$W(y|x)$, or equivalently a **stochastic matrix** (nonnegative entries,
columns — or rows, by convention — sum to one).

The **binary symmetric channel** with crossover probability $f$ flips
each bit independently with probability $f$. Its Shannon capacity
(Cover & Thomas, Ch. 7) is

$$
C=1-H_2(f),
\qquad
H_2(f)=-f\log_2 f-(1-f)\log_2(1-f)
$$

(for $f\in[0,1/2]$; symmetric about $1/2$).

> **Further reading.** Cover & Thomas, Ch. 7; Shannon, “A Mathematical
> Theory of Communication,” *Bell Syst. Tech. J.* **27** (1948).
"""))

    cells.append(code(r"""
def binary_entropy(f, eps=1e-16):
    f = float(f)
    if f < eps or f > 1 - eps:
        return 0.0
    return -f * np.log2(f) - (1 - f) * np.log2(1 - f)


fs = np.linspace(0.0, 0.5, 51)
C = 1.0 - np.array([binary_entropy(f) for f in fs])

fig, ax = plt.subplots()
ax.plot(fs, C, "C0-", lw=2)
ax.set_xlabel(r"crossover $f$")
ax.set_ylabel(r"BSC capacity $C=1-H_2(f)$ (bits)")
ax.set_title("Binary symmetric channel capacity")
plt.show()

assert np.isclose(1 - binary_entropy(0.0), 1.0)
assert 1 - binary_entropy(0.5) < 1e-12
print("C(f=0.11) ≈", 1 - binary_entropy(0.11))
"""))

    cells.append(md(r"""
## I.5 Coding bridge (Hamming $[7,4]$ toy)

A **binary linear code** of length $n$ and dimension $k$ is a
$k$-dimensional subspace of $\mathbb{F}_2^n$. The **Hamming distance**
between strings is the number of differing positions. Decoding a
received word to the nearest codeword is easy for tiny textbook codes
and hard for the large structured codes used in cryptography.

The Hamming $[7,4]$ code encodes $4$ information bits into $7$ bits
with minimum distance $3$ (corrects $1$ error). Below we only
demonstrate encode / single-error correct — a pedagogical toy, **not**
a cryptosystem.

> **Further reading.** F. J. MacWilliams and N. J. A. Sloane, *The
> Theory of Error-Correcting Codes*, North-Holland, 1977, Ch. 1
> (Hamming codes).
"""))

    cells.append(code(r"""
# Hamming [7,4]: systematic generator (standard textbook form)

# G: 4 x 7 over GF(2)
G = np.array([
    [1, 0, 0, 0, 1, 1, 0],
    [0, 1, 0, 0, 1, 0, 1],
    [0, 0, 1, 0, 0, 1, 1],
    [0, 0, 0, 1, 1, 1, 1],
], dtype=int)

# Parity-check H with H G.T = 0 (mod 2); columns = binary 1..7
H = np.array([
    [0, 0, 0, 1, 1, 1, 1],
    [0, 1, 1, 0, 0, 1, 1],
    [1, 0, 1, 0, 1, 0, 1],
], dtype=int)

msg = np.array([1, 0, 1, 1], dtype=int)
codeword = msg @ G % 2
print("message ", msg)
print("codeword", codeword)
assert np.all(H @ codeword % 2 == 0)

# Flip bit position 2 (0-based index 1)
received = codeword.copy()
received[1] ^= 1
syndrome = H @ received % 2
# Syndrome as integer 1..7 equals error position (1-based) for Hamming
pos = syndrome[0] * 4 + syndrome[1] * 2 + syndrome[2] * 1
print("syndrome bits", syndrome, "-> error position", pos)
corrected = received.copy()
if pos > 0:
    corrected[pos - 1] ^= 1
assert np.array_equal(corrected, codeword)
print("corrected", corrected)
"""))

    cells.append(nav_md(OUT.name))
    return cells


def main() -> None:
    cells = build_cells()
    nb = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "pygments_lexer": "ipython3",
            },
        },
    )
    nbf.write(nb, OUT)
    n_md = sum(1 for c in cells if c.cell_type == "markdown")
    n_code = sum(1 for c in cells if c.cell_type == "code")
    print(f"Wrote {OUT} with {len(cells)} cells ({n_md} markdown, {n_code} code)")


if __name__ == "__main__":
    main()
