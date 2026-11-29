#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Build notebook 01 (source of truth): algorithm and state encoding.

Run from the repository root or from this directory:

    python tutorials/coupled_harmonic_oscillators/build_01_algorithm_and_encoding.py

The generated notebook is ``01_algorithm_and_encoding.ipynb`` beside
this file. It holds sections 1–3 of
``N_coupled_harmonic_oscillators_1_D_N_2.ipynb``: the classical
system, the quantum algorithm, and the amplitude encoding. The
wording under those three headings is that notebook's text. Pauli
decomposition and the Suzuki–Trotter product are notebook 02.
This builder does not edit the legacy notebook.

Each section heading is its own markdown cell with
``jp-MarkdownHeadingCollapsed`` set, the same storage the $N=2$
notebook uses for sections 1–3. The series navigation line sits in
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

OUT = Path(__file__).with_name("01_algorithm_and_encoding.ipynb")

INTRO = r"""
This notebook is sections 1–3 of
`N_coupled_harmonic_oscillators_1_D_N_2.ipynb`: the classical
system, the quantum algorithm, and the amplitude encoding. The
wording under those three headings is that notebook's text. Pauli
decomposition and the Suzuki–Trotter product are
[`02_pauli_decomposition_and_trotter.ipynb`](02_pauli_decomposition_and_trotter.ipynb).
This notebook does not call Classiq. The map is
[`00_series_guide.ipynb`](00_series_guide.ipynb).

`build_01_algorithm_and_encoding.py` is the source of truth; rebuild
this file by running that generator.
"""

SECTION_1 = r'''
A 1-dimensional system of coupled oscillators is composed of $N$ masses interacting with each other according to Hooke's law and each mass could also be imagined to be connected to a hard wall with a spring. The set of equations of motion for such a system could be easily obtained using the principle of least action and Lagrangian mechanics in terms of small displacements $x_j = q_j - q_{j0}$ ( $q_j$'s are the generalized coordinates and $q_{j0}$'s are the equilibrium coordinates of the masses).
$$
\begin{aligned}
U (x_1, \ldots, x_N) &= \frac{1}{2} \sum_{j,k} \kappa_{jk} x_j x_k = \frac{1}{2} \mathbf{x^T K x}, \qquad \kappa_{jk} = \left.\frac{\partial^2 U}{\partial x_j \partial x_k} \right|_{xj = 0, x_k = 0} \\
T (\dot{x}_1, \dots, \dot{x}_N; \mathbf{x}) &= \frac{1}{2}\sum_{j, k} a_{jk}(\mathbf{x}) \dot{x}_j \dot{x}_k = \frac{1}{2} \mathbf{\dot{x}^T M \dot{x}}.
\end{aligned}
$$
In the case of our 1-dimensional system $\mathbf{K}$ is a matrix with elements $\kappa_{jk} > 0$ and $\mathbf{M}$ is a diagonal matrix with non-zero elements $m_j$. Clearly, the generalized forces exerted on mass $m_j > 0$ would be

<div id="eq:eom">
$$
Q_j = - \frac{\partial U}{\partial x_j} = -\kappa_{jj} x_j + \sum_{k \neq j} \kappa_{jk} (x_k - x_j),
$$
and the Lagrange equations would lead to the following system of equations of motion : 
$$
\mathbf{M} \; \vec{\mathbf{\ddot{x}}} = \mathbf{Q} \; \vec{\mathbf{{x}}}.
$$
Solutions to the above equations of motion (EOM) would take the form $x_j = a_j \exp{(i \omega t)}$; plugging these into the system of EOMs would lead to :
$$
\left( \mathbf{Q} - \omega^2 \mathbf{M} \right)\;\vec{\mathbf{a}} = \mathbf{0} = 
\left( \underbrace{\mathbf{M^{-1}Q}}_{\displaystyle \mathbf{\Omega}} - \omega^2 \mathbb{I} \right)\;\vec{\mathbf{a}}, \quad
\vec{\mathbf{a}} = 
\begin{bmatrix}
a_0 \\
a_1\\
\vdots\\
a_{N-1}
\tag{1}
\end{bmatrix}.
$$
</div>

Eq.<a href="#eq:eom">(1)</a> is an eigenvalue problem. If $\textbf{det}(\mathbf{\Upsilon} = ( \mathbf{\Omega} - \omega^2 \mathbb{I} )) \neq 0$, i.e. $\mathbf{\Upsilon^{-1}}$ exists, then the resulting equations would be those of a stationary system, i.e. $\vec{\mathbf{a}} = \mathbf{0}$. In order to find the non-stationary eigenvectors of the dynamical system, one should find $\omega^2$'s for which $\textbf{det}(\mathbf{\Omega}) = 0$. The solutions to this equation would be $N$ real and positive $\omega^2_{\alpha}$'s; $\omega_{\alpha}$'s being the _characteristic frequencies (eigenfrequencies)_.

Substituting each $\omega_{\alpha}$ in Eq.<a href="#eq:eom">(1)</a>, one could find the corresponding eigenvector :
$$
\mathbf{\Omega}_{\alpha} \mathbf{\vec{e}}_{\alpha} = \omega^2_{\alpha} \mathbf{\vec{e}}_{\alpha}, \quad
\alpha = \{ 1, 2, \ldots, N\}
$$
Furthermore, if $\mathbf{\vec{e}}_{\alpha}$ is and eigenvector so is $C_{\alpha} \mathbf{\vec{e}}_{\alpha} = r_{\alpha}\exp(i \phi_{\alpha}) \mathbf{\vec{e}}_{\alpha}$. This means that the general solution would be :
$$
x_j = \text{re} \left\{ \sum_{\alpha = 1}^{N} (\mathbf{\vec{e}}_{\alpha}.\mathbf{\hat{j}})\;r_{\alpha} \exp{(i \phi_\alpha)} \exp{(i\omega_\alpha t)} \right\}
$$
It would be straightforward to see that the ratio of the components of a normal mode $\mathbf{\vec{e}}_{\alpha}$ satisfy: 
$$
\frac{\mathbf{\vec{e}}_{\alpha}.\mathbf{\hat{j}}}{\mathbf{\vec{e}}_{\alpha}.\mathbf{\hat{k}}} = 
\frac{\Delta_{\alpha,j}}{\Delta_{\alpha,k}}
$$
where $\Delta_{ij}$ is a first minor of $\mathbf{\Upsilon}$. To make this a straightforward calculation, If eigenvalues are not _degenerate_, fixing $\mathbf{\vec{e}}_{\alpha}.\mathbf{\hat{\alpha}} = \Delta_{\alpha, \alpha}$ would make $\mathbf{\vec{e}}_{\alpha}.\mathbf{\hat{j}} = \Delta_{\alpha, j}$; and this would result in the following general solution for $x_j$:
$$
x_j = \text{re} \left\{ \sum_{\alpha = 1}^{N} \Delta_{\alpha, j}\;r_{\alpha}\exp{(i \phi_\alpha)} \exp{(i\omega_\alpha t)} \right\}
= \sum_{\alpha} \Delta_{k, \alpha} \Theta_\alpha
$$
The set of $N$ new generalized coordinates $\Theta_\alpha$ are called _normal coordinates_; as the equations of motion for them read $\ddot{\Theta}_\alpha + \omega^2_\alpha \Theta_\alpha = 0$.

The time complexity of the above analytical method would revert back to the time complexity of solving a polynomial equation of degree $N$. Although we could prove that for energy to be a constant of motion, $\omega$ could not have an imaginary part, still solving the characteristic equation is not a guaranteed computation and at best one might, for instance, fix a numerical solver and then determines the time complexity of its execution within a pre-determined error-tolerance.
'''

SECTION_2 = r'''
The quantum algorithm devised in [Exponential Quantum Speedup in Simulating Coupled Classical Oscillators](https://journals.aps.org/prx/abstract/10.1103/PhysRevX.13.041041) relies on the following amplitude encoding of the systems dynamical variables in a normalized quantum state:
$$
|\psi(t)\rangle:= \frac{1}{\sqrt{2E}}
\begin{bmatrix}
\sqrt{\mathbf{M}}\;\mathbf{\dot{x}}(t)\\
i \mathbf{\mu}(t)
\end{bmatrix}
= \frac{1}{\sqrt{2E}}
\begin{bmatrix}
\mathbf{\dot{y}}(t)\\
i \mathbf{B}^{\dagger} \mathbf{y}(t)
\end{bmatrix}
, \qquad
Q_j = \frac{1}{2} \frac{\partial |\mu|^2}{\partial x_j}
$$
The objective is then to find a Hamiltonian which would be responsible for the time evolution of the above state. Transforming $\mathbf{x}$ to $\mathbf{y}$ is what generates a Schrödinger-like equation for $\mathbf{y}$ and consequently reveals $\mathbf{H}$.
$$
\sqrt{\mathbf{M}} \; \vec{\ddot{\mathbf{y}}} = \mathbf{Q} \sqrt{\mathbf{M}}^{-1} \vec{\mathbf{y}}
\quad\Rightarrow\quad 
\vec{\ddot{\mathbf{y}}} = \underset{\mathbf{-A}}{\underline{\underline{\sqrt{\mathbf{M}}^{-1} \mathbf{Q} \sqrt{\mathbf{M}}^{-1}}}} \vec{\mathbf{y}} 
\quad\Rightarrow\quad 
\vec{\ddot{\mathbf{y}}} + i \sqrt{\mathbf{A}} \vec{\dot{\mathbf{y}}} = i \sqrt{\mathbf{A}} \vec{\dot{\mathbf{y}}} - \mathbf{A}\vec{{\mathbf{y}}}
\quad\Rightarrow\quad
\frac{d}{dt} \left( \vec{\dot{\mathbf{y}}} + i \sqrt{\mathbf{A}} \vec{\mathbf{y}} \right) = i \sqrt{\mathbf{A}} \left( \vec{\dot{\mathbf{y}}} + i \sqrt{\mathbf{A}} \vec{\mathbf{y}} \right).
$$
Multiplying the above equation by its complex conjugate and comparing it with the inner product of Schrödinger equations for $|\psi(t)\rangle$ and its dual
$$
\langle \dot{\psi(t)}|\dot{\psi(t)}\rangle = 
\frac{1}{2E}\;\frac{d}{dt} \left(
\begin{bmatrix}
\dot{\mathbf{y}}^T &
-i \mathbf{y}^T \mathbf{B}^{\dagger}
\end{bmatrix}
\begin{bmatrix}
\dot{\mathbf{y}}\\
i \mathbf{B} \mathbf{y}
\end{bmatrix}
\right) =
\langle \psi(t)| \mathbf{H}^2 |\psi(t)\rangle.
$$
would instantly lead to:
$$
\begin{aligned}
\mathbf{A} &= \mathbf{B}\mathbf{B}^{\dagger} \\
\mathbf{H} &= -
\begin{bmatrix}
\mathbf{0} & \mathbf{B} \\
\mathbf{B}^{\dagger} & \mathbf{0}
\end{bmatrix}
\end{aligned}
$$

To identify $\mathbf{B}$, one needs to map the $M := N(N+1)/2$ components of the vector $\mu(t)$ to a proper set of basis kets. $\mu(t)$ components span a subspace of an $N^2$-dimension vector space; hence it would be natural to map the components of $\mu(t)$ to the two-register kets $|j, k\rangle$ with the condition $j \leq k$.

Since $\vec{\ddot{\mathbf{y}}} = - \mathbf{A} \; \vec{\mathbf{y}}$, $\mathbf{M} \; \vec{\mathbf{\ddot{x}}} = \mathbf{Q} \; \vec{\mathbf{{x}}}$, and $\vec{\mathbf{{y}}} = \sqrt{\mathbf{M}} \; \vec{\mathbf{{x}}}$, it is straightforward to see that
$$
\mathbf{Q} = - \sqrt{\mathbf{M}}\; \mathbf{B}\mathbf{B}^{\dagger} \sqrt{\mathbf{M}},
$$
and
$$
\mathbf{Q} = - \sum_{j} \kappa_{jj} |j\rangle\langle j| + \sum_{j < k} \kappa_{jk} ( |j\rangle\langle k| + |k\rangle\langle j| - |j\rangle\langle j| - |k\rangle\langle k|) = - \sum_{j} \sqrt{\mathbf{M}}\; \mathbf{B} |j, j\rangle\langle j, j| \mathbf{B}^{\dagger} \sqrt{\mathbf{M}} + \sum_{j < k}\sqrt{\mathbf{M}}\; \mathbf{B} |j, k\rangle\langle j, k| \mathbf{B}^{\dagger} \sqrt{\mathbf{M}}
$$
which means that
$$
\begin{aligned}
\sqrt{\mathbf{M}}\; \mathbf{B} |j, j\rangle &= \sqrt{\kappa_{jj}} |j\rangle, \\
\sqrt{\mathbf{M}}\; \mathbf{B} |j, k\rangle &= \sqrt{\kappa_{jk}} ( |j\rangle - |k\rangle. \quad (j < k)
\end{aligned}
$$
'''

SECTION_3 = r'''
Our general $|i, j\rangle$ encoding looks like this:
$$
\begin{array}{c c | c c c c c}
 & \mathbf{i} & 0 & 1 & 2 & \dots & N-1\\
\mathbf{j} & & & & & & \\ 
\hline
0 & & \mathbf{v}_0 & & & & \\ 
1 & & \mathbf{v}_N & \mathbf{v}_1 & & & \\ 
2 & & \mathbf{v}_{N+1}& \mathbf{v}_{2N-1}& \mathbf{v}_2 & & \\
\vdots & & \vdots & \vdots & \vdots & \ddots & \dots \\ 
N-1 & & \mathbf{v}_{2N-2} & \mathbf{v}_{3N-4} & \mathbf{v}_{4N-7} & \dots & \mathbf{v}_{N-1} 
\end{array}
, \quad
\mathbf{v}_{k} = 
\begin{bmatrix}
0 \\
\vdots \\
1\\
\vdots\\
0
\end{bmatrix} ( \mathbf{v}_k[k] = 1 , \mathbf{v}_k[i \ne k] = 0 )
$$
i.e. the wall spring $(i,i)$ is $\mathbf{v}_i$, and the coupling $(i,j)$, $i<j$, is $\mathbf{v}_k$ with $k = N + iN - i(i+1)/2 + (j-i-1)$.

This encoding gives $\mathbf{B}$ one column per spring (Babbush et al., PRX 13, 041041, Sec. III). Column $\mathbf{v}_i$ (wall spring $(i,i)$) holds $s_i$ in row $i$; column $(j,k)$ holds $r_{jk}$ in row $j$ and $t_{jk}$ in row $k$, and is zero elsewhere:
$$
\begin{aligned}
s_{i}  &= \sqrt{\kappa_{ii}/m_i} \\
r_{jk} &= \sqrt{\kappa_{jk}/m_j} \\
t_{jk} &= -\sqrt{\kappa_{jk}/m_k}
\end{aligned}
$$
so that $\mathbf{B}\mathbf{B}^{\dagger} = \sqrt{\mathbf{M}}^{-1}\mathbf{F}\sqrt{\mathbf{M}}^{-1}$, with $\mathbf{F}$ the stiffness matrix of Newton's equations. For example, at $N=3$ (columns $(0,0), (1,1), (2,2), (0,1), (0,2), (1,2)$):
$$
\mathbf{B} = 
\begin{bmatrix}
s_{0} & 0 & 0 & r_{01} & r_{02} & 0 \\
0 & s_{1} & 0 & t_{01} & 0 & r_{12} \\
0 & 0 & s_{2} & 0 & t_{02} & t_{12}
\end{bmatrix}.
$$
For $N=2$ the only coupling is $(0,1)$, so $\mathbf{B}$ has the single coupling column $(r_{01}, t_{01})^{T}$. As an example for $N=4$, operator $\mathbf{B}$ would have a $4 \times 10$ matrix representation and the Hamiltonian would be a sparse $14 \times 14$ matrix.
'''

SECTIONS: list[tuple[str, str]] = [
    ("## 1. Introduction", SECTION_1),
    ("## 2. Quantum Algorithm", SECTION_2),
    ("## 3. State Encoding", SECTION_3),
]


def build_cells() -> list[nbf.NotebookNode]:
    cells: list[nbf.NotebookNode] = []
    cells.append(nav_md(OUT.name))
    cells.append(md("# Algorithm and state encoding"))
    cells.append(md(INTRO))
    for heading, body in SECTIONS:
        cells.append(md(heading, collapsed=True))
        cells.append(md(body))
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
