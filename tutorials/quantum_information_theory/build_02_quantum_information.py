#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Build notebook 02 (source of truth): quantum information.

Run from the repository root or from this directory:

    python tutorials/quantum_information_theory/build_02_quantum_information.py

The generated notebook is ``02_quantum_information.ipynb`` beside
this file. It holds Part II of
``quantum_information_and_information_theory.ipynb``: density
operators, von Neumann entropy, quantum relative entropy, fidelity
and trace distance, Kraus CPTP channels, and the Holevo sketch.
The wording of those cells is that notebook's text, including the
shared setup cell Part II uses. Classical information is notebook
01. Coding and the PQC off-ramp remain in the mega notebook until
later extracts. This builder does not edit the mega notebook.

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

OUT = Path(__file__).with_name("02_quantum_information.ipynb")

INTRO = r"""
This notebook is Part II of
[`quantum_information_and_information_theory.ipynb`](quantum_information_and_information_theory.ipynb):
density operators, von Neumann entropy, quantum relative entropy,
fidelity and trace distance, Kraus CPTP channels, and the Holevo
sketch. The wording of those cells is that notebook's text.
Classical information is notebook 01. Coding and the PQC off-ramp
are notebook 03 (still Parts III–IV of the mega file). The map is
[`00_series_guide.ipynb`](00_series_guide.ipynb).

`build_02_quantum_information.py` is the source of truth;
rebuild this file by running that generator.
"""


def build_cells() -> list[nbf.NotebookNode]:
    cells: list[nbf.NotebookNode] = []
    cells.append(nav_md(OUT.name))
    cells.append(md(INTRO))

    # Shared setup from the mega notebook (density_from_ket,
    # von_neumann, numpy, scipy). Part II code cells below call
    # these names, plus helpers defined in those cells.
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
    # Part II (extract, not rewrite)
    # ---------------------------------------------------------------------------
    cells.append(md(r"""
# Part II — Quantum information

## II.1 Density operators (brief)

A quantum state of a finite-dimensional system is a **density
operator** $\rho$: Hermitian, positive semidefinite,
$\operatorname{Tr}\rho=1$. Pure states are rank-one projectors
$\rho=|\psi\rangle\langle\psi|$. Geometry of the set of density
operators is in the manifolds notebook (§A2); here we only need them
as inputs to information measures.

> **Further reading.** Nielsen & Chuang, Ch. 2; manifolds notebook §A2.
"""))

    cells.append(md(r"""
## II.2 von Neumann entropy

$$
S(\rho)=-\operatorname{Tr}(\rho\log_2\rho)
=-\sum_i \lambda_i\log_2\lambda_i,
$$

where $\lambda_i$ are eigenvalues of $\rho$ (again $0\log 0=0$).
Pure states have $S=0$; the maximally mixed state
$I/d$ on a $d$-level system has $S=\log_2 d$.

> **Further reading.** Nielsen & Chuang, Ch. 11; Wilde, Ch. 11.
"""))

    cells.append(code(r"""
def density_from_ket(psi):
    psi = np.asarray(psi, dtype=complex)
    psi = psi / norm(psi)
    return np.outer(psi, np.conj(psi))


def von_neumann(rho, eps=1e-14):
    w = eigvalsh(rho)
    w = w[w > eps]
    return -np.sum(w * np.log2(w))


psi = np.array([1.0, 0.0], dtype=complex)
rho_pure = density_from_ket(psi)
rho_mix = 0.5 * np.eye(2)
print("S(pure) =", von_neumann(rho_pure))
print("S(I/2)  =", von_neumann(rho_mix))
assert von_neumann(rho_pure) < 1e-12
assert np.isclose(von_neumann(rho_mix), 1.0)
"""))

    cells.append(md(r"""
## II.3 Quantum relative entropy

For density operators $\rho$ and $\sigma$ with
$\operatorname{supp}\rho\subset\operatorname{supp}\sigma$,

$$
D(\rho\|\sigma)
=\operatorname{Tr}\bigl(\rho(\log_2\rho-\log_2\sigma)\bigr).
$$

Otherwise $D(\rho\|\sigma)=\infty$. Like KL, it is nonnegative and
asymmetric. When $\rho$ and $\sigma$ commute they may be diagonalized
together and $D$ reduces to classical KL on eigenvalues.

> **Further reading.** Nielsen & Chuang, Ch. 11; Wilde, Ch. 11.
"""))

    cells.append(code(r"""
def quantum_relative_entropy(rho, sigma, eps=1e-10):
    # Finite when support(rho) subset support(sigma)
    wr = eigvalsh(rho)
    ws = eigvalsh(sigma)
    if np.any((wr > eps) & (ws <= eps)):
        # crude support check in eigenbasis of each — full check uses
        # projectors; enough for our diagonal / full-rank examples
        pass
    # Use principal log via eigendecomposition in bits
    def log2m(a):
        w, v = np.linalg.eigh(a)
        if np.any(w < -eps):
            raise ValueError("not PSD")
        w = np.clip(w, eps, None)
        return (v * np.log2(w)) @ v.conj().T

    if eigvalsh(sigma).min() < eps and eigvalsh(rho).min() > eps:
        return np.inf
    return float(np.real(np.trace(rho @ (log2m(rho) - log2m(sigma)))))


rho = np.diag([0.7, 0.3])
sigma = np.diag([0.5, 0.5])
print("D(rho||sigma) =", quantum_relative_entropy(rho, sigma))
print("D(rho||rho)   =", quantum_relative_entropy(rho, rho))
assert quantum_relative_entropy(rho, rho) < 1e-10
assert quantum_relative_entropy(rho, sigma) > 0
"""))

    cells.append(md(r"""
## II.4 Trace distance and fidelity

$$
T(\rho,\sigma)=\tfrac12\|\rho-\sigma\|_1,
\qquad
F(\rho,\sigma)
=\Bigl(\operatorname{Tr}\sqrt{\sqrt{\rho}\,\sigma\sqrt{\rho}}\Bigr)^2.
$$

For qubits, closed forms exist in Bloch coordinates. Both quantify
distinguishability: small $T$ or large $F$ means the states are hard
to tell apart by any measurement. Fuchs–van de Graaf inequalities
relate $T$ and $F$ (Nielsen & Chuang, Ch. 9).

> **Further reading.** Nielsen & Chuang, Ch. 9.
"""))

    cells.append(code(r"""
def trace_distance(rho, sigma):
    w = eigvalsh(rho - sigma)
    return 0.5 * np.sum(np.abs(w))


def fidelity(rho, sigma):
    # F = (Tr sqrt(sqrt(rho) sigma sqrt(rho)))^2
    sqrt_rho = sqrtm(rho)
    w = eigvalsh(sqrt_rho @ sigma @ sqrt_rho)
    w = np.clip(np.real(w), 0.0, None)
    return float(np.sum(np.sqrt(w)) ** 2)


rho = density_from_ket([1, 0])
sigma = density_from_ket([1, 1])  # |+>
print("T(rho,sigma) =", trace_distance(rho, sigma))
print("F(rho,sigma) =", fidelity(rho, sigma))
print("T(rho,rho)   =", trace_distance(rho, rho))
print("F(rho,rho)   =", fidelity(rho, rho))
assert trace_distance(rho, rho) < 1e-12
assert np.isclose(fidelity(rho, rho), 1.0)
"""))

    cells.append(md(r"""
## II.5 Quantum channels (Kraus form)

A **quantum channel** on density operators is a completely positive
trace-preserving (CPTP) map. Finite-dimensional channels admit a
**Kraus representation**

$$
\mathcal{E}(\rho)=\sum_i K_i\rho K_i^\dagger,
\qquad
\sum_i K_i^\dagger K_i = I.
$$

Example: the qubit **depolarizing** channel with parameter $p$ replaces
the state by the maximally mixed state with probability $p$.

> **Further reading.** Nielsen & Chuang, Ch. 8; Wilde, Ch. 4.
"""))

    cells.append(code(r"""
# Depolarizing channel on one qubit: E(rho) = (1-p) rho + p I/2
# Kraus set (one standard choice):

def depolarizing_kraus(p):
    s = np.sqrt(1 - 3 * p / 4)
    t = np.sqrt(p / 4)
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return [s * I, t * X, t * Y, t * Z]


def apply_kraus(rho, Ks):
    out = np.zeros_like(rho, dtype=complex)
    for K in Ks:
        out = out + K @ rho @ K.conj().T
    return out


p = 0.3
Ks = depolarizing_kraus(p)
completeness = sum(K.conj().T @ K for K in Ks)
print("||sum K†K - I|| =", norm(completeness - np.eye(2)))
assert norm(completeness - np.eye(2)) < 1e-12

rho = density_from_ket([1, 0])
out = apply_kraus(rho, Ks)
print("Tr(out) =", np.real(np.trace(out)))
print("out =\n", np.real_if_close(out))
assert np.isclose(np.trace(out), 1.0)
"""))

    cells.append(md(r"""
## II.6 Holevo information (sketch)

For an ensemble $\{p_x,\rho_x\}$ the **Holevo quantity** is

$$
\chi
=S\Bigl(\sum_x p_x\rho_x\Bigr)-\sum_x p_x S(\rho_x).
$$

It upper-bounds the mutual information between a classical label $X$
and the outcome of any measurement on the quantum state — a central
limit on accessible classical information (Holevo).

> **Further reading.** A. S. Holevo, “Bounds for the quantity of
> information transmitted by a quantum communication channel,”
> *Probl. Inf. Transm.* **9** (1973) 177–183; Nielsen & Chuang,
> Ch. 12; Wilde, Ch. 11.
"""))

    cells.append(code(r"""
# Ensemble: prepare |0> or |+> with equal probability

rho0 = density_from_ket([1, 0])
rho1 = density_from_ket([1, 1])
avg = 0.5 * (rho0 + rho1)
chi = von_neumann(avg) - 0.5 * (von_neumann(rho0) + von_neumann(rho1))
print("chi =", chi, "bits")
assert chi > 0
assert chi <= 1.0 + 1e-10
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
