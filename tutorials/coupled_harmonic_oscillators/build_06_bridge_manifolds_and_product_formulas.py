#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Build notebook 06 (source of truth): bridge to manifolds.

Run from the repository root or from this directory:

    python tutorials/coupled_harmonic_oscillators/build_06_bridge_manifolds_and_product_formulas.py

The generated notebook is
``06_bridge_manifolds_and_product_formulas.ipynb`` beside this
file. It only points at notebooks that already state the
exponential map, the Lie–Trotter product, and the product-formula
steps this series runs. It does not restate those arguments and
it does not add a check. The series navigation line sits in the
first cell and the last cell.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _nbutil import md, nav_md

OUT = Path(__file__).with_name("06_bridge_manifolds_and_product_formulas.ipynb")

INTRO = r"""
This notebook is the last page of the coupled-oscillator series.
It does not derive a product formula, and it does not run a
circuit. It names the notebooks that already hold the exponential
map, the Lie–Trotter product, and the simulation that uses them.

`build_06_bridge_manifolds_and_product_formulas.py` is the source
of truth; rebuild this file by running that generator. The map of
this series is
[`00_series_guide.ipynb`](00_series_guide.ipynb).
"""

EXP = r"""
The matrix exponential, as a map from a matrix Lie algebra into
the corresponding Lie group, is developed in the manifolds series.
Start at
[`00_series_guide.ipynb`](../manifolds_lie_groups_quantum/00_series_guide.ipynb).
Lie groups and the exponential map are
[`03_lie_groups_exponential_map.ipynb`](../manifolds_lie_groups_quantum/03_lie_groups_exponential_map.ipynb).

This series keeps only the reminder the pipeline needs. That
reminder is section 5.1 of
[`02_pauli_decomposition_and_trotter.ipynb`](02_pauli_decomposition_and_trotter.ipynb),
and that section already sends the geometry to the manifolds
guide. Notebook 02 does not replace the manifolds notebooks.
"""

PRODUCTS = r"""
The Lie product formula, and a $2\times 2$ Hermitian check of the
first-order product, live in the manifolds series as
[`07_bridge_product_formulas.ipynb`](../manifolds_lie_groups_quantum/07_bridge_product_formulas.ipynb).
That notebook is the geometry series' bridge toward this module.
It does not replace notebooks 01–05.

In this folder the same language is already written for the
simulation:

- [`02_pauli_decomposition_and_trotter.ipynb`](02_pauli_decomposition_and_trotter.ipynb),
  section 5, names the exponential product formulas this pipeline
  uses (Lie product, Suzuki–Trotter, Baker–Campbell–Hausdorff).
  Section 5.3 is the Lie product. Section 5.4 is the Suzuki
  generalizations, including the Trotter product formula for
  unbounded operators.
- [`03_n2_classiq_pipeline.ipynb`](03_n2_classiq_pipeline.ipynb),
  section 6.6.1, says why a finite number of Suzuki–Trotter
  repetitions is an approximation, and it applies the Childs,
  Su, Tran, Wiebe, and Zhu commutator-scaling bound to choose
  `repetitions`. The circuit there is Classiq's `suzuki_trotter`
  on Classiq's simulator.
- [`05_arbitrary_n_paulikit_trotterkit.ipynb`](05_arbitrary_n_paulikit_trotterkit.ipynb)
  runs that product formula with `trotterkit` for any integer
  $N\ge 2$, without Classiq. The coefficient-only step count in
  that lab is a bound on the same formula, not a new formula.
- The library behind notebook 05 is
  [`trotterkit`](../../tools/trotterkit/README.md): one
  exponential per Pauli term (the product formula a circuit
  runs), plus the Suzuki (1991) and Childs et al. (2021)
  references that README already cites.
"""

STAYS = r"""
Charts, Lie groups, the exponential map, and the $2\times 2$
Lie-product check stay in the manifolds series. The oscillator
encoding, the Pauli decomposition, the Classiq pipeline, the
Hadamard test, and the arbitrary-$N$ lab stay in notebooks
01–05. This page does not stand in for either place.

Read it from
[`00_series_guide.ipynb`](00_series_guide.ipynb) when the point
is where the formulas live. Read notebooks 01–05 first when the
point is the simulation. Read the manifolds guide, then notebook
03 and notebook 07 there, when the point is the geometry.
"""


def build_cells() -> list[nbf.NotebookNode]:
    cells: list[nbf.NotebookNode] = []
    cells.append(nav_md(OUT.name))
    cells.append(md("# Bridge: manifolds and product formulas"))
    cells.append(md(INTRO))
    cells.append(md("## Exponential map", collapsed=False))
    cells.append(md(EXP))
    cells.append(md("## Product formulas", collapsed=False))
    cells.append(md(PRODUCTS))
    cells.append(md("## What stays where", collapsed=False))
    cells.append(md(STAYS))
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
