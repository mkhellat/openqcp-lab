#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Build notebook 02 (source of truth): Pauli terms and Trotter theory.

Run from the repository root or from this directory:

    python tutorials/coupled_harmonic_oscillators/build_02_pauli_decomposition_and_trotter.py

The generated notebook is ``02_pauli_decomposition_and_trotter.ipynb``
beside this file. It holds sections 4–5 of
``N_coupled_harmonic_oscillators_1_D_N_2.ipynb``: the Pauli-term
decomposition and the Hamiltonian-simulation / Suzuki–Trotter
theory, through subsection 5.4 and the unbounded-operator callout.
The wording of those cells is that notebook's text. The Classiq
pipeline (section 6) is notebook 03. This builder does not edit
the legacy notebook.

Heading cells keep ``jp-MarkdownHeadingCollapsed`` as stored on
the $N=2$ notebook. Subsection 5.1's heading and its foundations
note are one cell there, so they stay one cell here. The two
callouts stay their own cells. The series navigation line sits in
the first cell and the last cell.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _nbutil import md, nav_md

OUT = Path(__file__).with_name("02_pauli_decomposition_and_trotter.ipynb")

INTRO = r"""
This notebook is sections 4–5 of
`N_coupled_harmonic_oscillators_1_D_N_2.ipynb`: the Pauli-term
decomposition and the Hamiltonian-simulation / Suzuki–Trotter
theory, through subsection 5.4. The wording of those cells is
that notebook's text, including the subsection breaks and the
two callouts. Sections 1–3 are
[`01_algorithm_and_encoding.ipynb`](01_algorithm_and_encoding.ipynb).
The Classiq pipeline starts at section 6 in
[`03_n2_classiq_pipeline.ipynb`](03_n2_classiq_pipeline.ipynb).
This notebook does not call Classiq. The map is
[`00_series_guide.ipynb`](00_series_guide.ipynb).

`build_02_pauli_decomposition_and_trotter.py` is the source of
truth; rebuild this file by running that generator.
"""

HEADING_4 = r'''## 4. Pauli Terms Decomposition'''

BODY_4 = r'''Hamiltonian matrix padded to size $2^n \times 2^n$ is expanded in the Pauli bases.
$$
\mathbf{H} := \sum_{k = 1}^{4^n} c_k (\otimes_{j=1}^n P_{jk}),\quad 
P_{jk} \in \left\{ I, \sigma_x, \sigma_y, \sigma_z \right\}
$$
Using the orthonormality relation 
$$
\text{Tr}
\left\{ 
\left( \otimes_{j=1}^{n} P_{jk} \right) 
\left( \otimes_{j^{\prime}=1}^{n} P_{j^{\prime}k^{\prime}} \right) 
\right\} = 
\text{Tr} (P_{1k}P_{1k^{\prime}})
\text{Tr} (P_{2k}P_{2k^{\prime}})
\cdots
\text{Tr} (P_{nk}P_{nk^{\prime}}) =
2^n \delta_{k k^{\prime}}
\prod_{j, j^{\prime}} 
\delta_{j j^{\prime}}
$$
the expansion coefficients are then generated following the Frobenius inner product:
$$
\langle \mathbf{H}^{\dagger}, (\otimes_{j^{\prime}=1}^n P_{j^{\prime}k^{\prime}}) \rangle =
\text{Tr} \left\{ \mathbf{H} . (\otimes_{j^{\prime}=1}^n P_{j^{\prime}k^{\prime}}) \right\} =
\text{Tr} \left\{ \sum_{k = 1}^{4^n} c_k (\otimes_{j=1}^n P_{jk}) . (\otimes_{j^{\prime}=1}^n P_{j^{\prime}k^{\prime}}) \right\} =
\sum_{k = 1}^{4^n} c_k 
\text{Tr}
\left\{ 
\left( \otimes_{j=1}^{n} P_{jk} \right) 
\left( \otimes_{j^{\prime}=1}^{n} P_{j^{\prime}k^{\prime}} \right) 
\right\} =
2^n c_{k^{\prime}}
$$
As an example, for $N=2$, three qubits are required and the total number of Pauli terms of the form $P_i \otimes P_j \otimes P_k$ is 64; however, for a Hermitian operator, not all of these 64 terms would be present in the decomposition.'''

CALLOUT_NON_HERMITIAN = r'''> __non-Hermitian Hamiltonian__
>
>It should be noted that Pauli terms decomposition of Hermitian operators would have real coeffocients; consequently, it could only involve terms with an even number of $Y$ operators if the decomposition bases are $\{I, X, Y, Z\}$.
For a non-Hermitian Hamiltonian, one could use Classiq's built-in function `matrix_to_hamiltonian` to create the required `PauliTerm`.'''

HEADING_5 = r'''## 5. Hamiltonian Simulation'''

BODY_5 = r'''Our strategy for Hamiltonian simulation would be to decompose the Hamiltonian operator into Pauli terms of integral qubit size and to evolve the decompsed Hamiltoninan using [__exponential prodcut formulas__](https://en.wikipedia.org/wiki/Matrix_exponential#The_exponential_of_sums) such as the [_Lie Product formula_](https://arxiv.org/abs/1003.3202) (or one of its extensions such as the generalized [_Suzuki-Trotter decomposition_](https://arxiv.org/abs/math-ph/0506007v1)) and [_Baker–Campbell–Hausdorff formula_](https://en.wikipedia.org/wiki/Baker%E2%80%93Campbell%E2%80%93Hausdorff_formula).'''

HEADING_51 = r'''### 5.1. Defining exponential map

> **Foundations.** Charts, smooth manifolds, Lie groups, and a fuller
> development of the exponential map (with coded applications) live in
> the manifolds series, starting at [`00_series_guide.ipynb`](../manifolds_lie_groups_quantum/00_series_guide.ipynb).
> This section keeps only what the simulation pipeline needs.'''

BODY_51 = r'''If $\mathbf{A}$ and $\mathbf{B}$ are matrices in a Lie algebra with the Lie bracket $[\mathbf{A}, \mathbf{B}] = \mathbf{A}\mathbf{B} - \mathbf{B}\mathbf{A}$, one could define an exponential map from the Lie algebra to its corresponding Lie group. This exponential map is the matrix analog of the natural exponential function.

In our case we use the Lie algebra $\mathfrak{gl}(2^n, \mathbb{C})$ of the Lie group $\mathrm{GL}(2^n, \mathbb{C})$. The general linear group $\mathrm{GL}(2^n, \mathbb{C})$ consists of the invertible $2^n \times 2^n$ complex matrices; matrix multiplication and inversion are smooth, so it is a Lie group. Its Lie algebra $\mathfrak{gl}(2^n, \mathbb{C})$ is the vector space of **all** $2^n \times 2^n$ complex matrices (with the commutator as Lie bracket).

**Hamiltonians** — Hermitian or not, including those with zero eigenvalues — live in this **Lie algebra**. The **time-evolution** operators $\exp(t\mathbf{H})$ land in the **Lie group** $\mathrm{GL}$ (the matrix exponential of any square matrix is invertible: $\det\exp(\mathbf{A})=\exp(\mathrm{tr}\,\mathbf{A})\neq 0$).

The exponential map is $\exp: \mathfrak{gl} \to \mathrm{GL}$ with the following definition:
$$
\exp{(t\mathbf{X})} = \gamma(t), \qquad 
\gamma: \mathbb{R} \to \text{GL} \quad \text{where} \quad
\gamma(0) = e, \left. \frac{\mathrm{d} \gamma}{\mathrm{d} t}\right|_{t = 0} = \mathbf{X}
$$
Since $\gamma(t)$ maps a one-parameter subgroup of $\text{GL}$ and such a map must be a homomorphism (preserving the group operation, i.e. matrix multiplication) :
$$
\gamma(t+s) = \gamma(t) \cdot \gamma(s)
$$
This leads to
$$
\mathrm{d}\gamma(t + s) = 
\left( \frac{\partial \gamma(t + s)}{\partial t} + \frac{\partial \gamma(t + s)}{\partial s} \right) (\mathrm{d}s + \mathrm{d}t) \equiv
\frac{\mathrm{d}\gamma(t)}{\mathrm{d}t} \cdot \gamma(s) \mathrm{d}t +
\gamma(t) \cdot \frac{\mathrm{d}\gamma(s)}{\mathrm{d}s} \mathrm{d}s
\Rightarrow 
\frac{\mathrm{d}\gamma(t)}{\mathrm{d}t} \cdot \gamma(0) = \gamma(t) \cdot \left.\frac{\mathrm{d}\gamma(s)}{\mathrm{d}s}\right|_{s=0}
$$
which means that $\gamma$ satisfies the following differential equation
$$
\frac{\mathrm{d}\gamma(t)}{\mathrm{d}t} = \gamma(t) \cdot \mathbf{X}.
$$
For the matrix Lie algebra at hand, one could take advantage of features such as the well-defined addition and multiplication, matrix norms, and analytic structure to define a convergent power series for $\gamma$ that easily satisfies the differential equation :
<div id="eq:exp_map">    
$$
\exp{(t\mathbf{X})} \equiv \gamma(t) = \sum_{m = 0} \frac{t^m}{m!} \mathbf{X}^m.
\tag{2}
$$
</div>'''

HEADING_52 = r'''### 5.2. Extending to Complex parameters'''

BODY_52 = r'''Since we can play around with power series in matrix Lie algebras, it is pretty straightforward to define:
$$
\exp{(a+ib)\mathbf{X}} = \exp(a\mathbf{X})\exp{(bi\mathbf{X})}
$$
after which one could define sine and cosine maps in analogy with their normal power series over the field of real numbers and build up the analog of Euler's formula for $\exp{(bi\mathbf{X})}$ as a power series. This would extend Eq. <a href="#eq:exp_map">(2)</a> to $t\in\mathbb{C}$.'''

HEADING_53 = r'''### 5.3. Lie Product formula'''

BODY_53 = r'''Immediately, one could formulate $\exp(t\mathbf{A}) \exp(t\mathbf{B})$:
$$
\exp{(t\mathbf{A})} \exp{(t\mathbf{B})} = 
\exp{[t(\mathbf{A + B}) + \frac{t^2}{2}[\mathbf{A}, \mathbf{B}] + \mathcal{O}(t^3)]}
$$
Intuitively, if $t$ is sliced up into $k$ pieces:

<div id="eq:lie_product">
$$
\exp{\left({t}\mathbf{A}\right)}\exp{\left({t} \mathbf{B}\right)} =
\left[\exp{\left(\frac{t}{k} \mathbf{A}\right)}\exp{\left(\frac{t}{k} \mathbf{B}\right)}\right]^k =
\exp\left[ t(\mathbf{A+B}) + \frac{t^2}{k}[\mathbf{A}, \mathbf{B}] + \mathcal{O}\left(\frac{t^3}{k^2}\right)\right]
\tag{3}
$$
</div>

for which the correction terms vanish as $k \to \infty$. The above approximant which is valid within $\mathfrak{gl}(n, \mathbb{C})$ is called the __Lie Product formula__. '''

HEADING_54 = r'''### 5.4. Generalizations of Suzuki-Trotter decomposition'''

BODY_54 = r'''In general, exponential product formulas such as Eq.<a href="#eq:lie_product">(3)</a> when used in the context of decomposing Green functions and unitary operators (for example time evolution of a Hermitian Hamiltonian) could potentially preserve unitarity of the original operators. It is possible to formulate generalizations of the Lie-Trotter product formula which are specifically suitable for higher-order system dynamics analysis. 
$$
\prod_{i=1}^{m}\exp(p_{i1}t\mathbf{A})\exp(p_{i2}t\mathbf{B}) =
\exp{\left[t(\mathbf{A} + \mathbf{B}) + \mathcal{O}(t^{m+1})\right]}
$$
The interested reader is referred to reviews such as [Finding Exponential Product Formulas of Higher Orders](https://arxiv.org/abs/math-ph/0506007). Special care should be made when applying such an exponential product decomposition to non-Unitary evolution operators and in the context of quantum statistical mechanics.'''

CALLOUT_UNBOUNDED = r'''> __extension to unbounded operators__
>
>Existence of the Lie product formula for unbounded operators such as the momentum operator (as a generator of Translation) has been proven with the conditions $\mathbf{A}$ and $\mathbf{B}$ being self-adjoint (Hermitian) and $\mathbf{A+B}$ being self-adjoint on $D(\mathbf{A}) \cap D(\mathbf{B})$. This forms the so-called _Trotter Product formula_. The interested reader should consult [Methods of Modern Mathematical Physics I: Functional Analysis](https://shop.elsevier.com/books/i-functional-analysis/reed/978-0-08-057048-8) for a quick look at the proof of the Trotter product formula and [Mathematical Analysis and Applications](https://link.springer.com/book/10.1007/978-3-030-31339-5) for a possible extension of the Lie-Trotter-Kato product formula to specific classes of non-self-adjoint unbounded operators.'''

# Order matches cells 9–22 of the N=2 notebook. The second item is
# jp-MarkdownHeadingCollapsed, or None when that notebook stored
# no flag. Subsection 5.1's heading and the foundations note are
# one cell there (HEADING_51).
CELLS: list[tuple[str, bool | None]] = [
    (HEADING_4, True),
    (BODY_4, None),
    (CALLOUT_NON_HERMITIAN, None),
    (HEADING_5, True),
    (BODY_5, None),
    (HEADING_51, False),
    (BODY_51, None),
    (HEADING_52, False),
    (BODY_52, None),
    (HEADING_53, False),
    (BODY_53, None),
    (HEADING_54, False),
    (BODY_54, None),
    (CALLOUT_UNBOUNDED, None),
]


def build_cells() -> list[nbf.NotebookNode]:
    cells: list[nbf.NotebookNode] = []
    cells.append(nav_md(OUT.name))
    cells.append(md("# Pauli decomposition and Trotter"))
    cells.append(md(INTRO))
    for source, collapsed in CELLS:
        if collapsed is None:
            cells.append(md(source))
        else:
            cells.append(md(source, collapsed=collapsed))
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
