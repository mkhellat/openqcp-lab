#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Build the coupled-oscillator series guide (source of truth).

Run from the repository root or from this directory:

    python tutorials/coupled_harmonic_oscillators/build_00_series_guide.py

The generated notebook is ``00_series_guide.ipynb`` beside this file.
It is the Contents hub. Notebooks 01–06 are the series. The two older
filenames redirect here. This builder does not add a code cell and
does not print a reading-path card.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _nbutil import CHO_ROSTER, md

OUT = Path(__file__).with_name("00_series_guide.ipynb")

_TITLE = dict(CHO_ROSTER)


def _link(filename: str) -> str:
    return f"[{_TITLE[filename]}]({filename})"


def _trail(*filenames: str) -> str:
    return " → ".join(_link(filename) for filename in filenames)


def build_cells() -> list[nbf.NotebookNode]:
    cells: list[nbf.NotebookNode] = []

    cells.append(md(r"""
# Coupled oscillators and Hamiltonian simulation

A one-dimensional system of $N$ coupled classical oscillators can be
written so that its displacements and velocities ride in one
normalized state. Evolving that state with a Hamiltonian is the
quantum algorithm in Babbush, Berry, Kothari, Somma, and Wiebe,
*Exponential Quantum Speedup in Simulating Coupled Classical
Oscillators*, Phys. Rev. X **13**, 041041 (2023)
([arXiv:2303.13012](https://arxiv.org/abs/2303.13012)). Notebooks
01–04 are that $N=2$ development: the encoding, the Pauli
decomposition, and the Suzuki–Trotter product, then the circuit in
the Classiq SDK, then the Hadamard test. Notebook 05 repeats the
pipeline with [`paulikit`](https://pypi.org/project/paulikit/) and
the repository's `trotterkit`, and does not call Classiq. Notebook
06 points at the manifolds series and at the product-formula
sections already in this series.

The two older filenames in this folder are redirects to this page.
They are not the labs. The labs are notebooks 01–06, linked below.

The exponential speedup proved in that paper is for one global
observable (their example: one oscillator's kinetic energy at a
given time), counted in oracle queries. It is not a claim that
rebuilding every signed trajectory $y_i(t)$ is exponentially cheaper
than a classical simulation of the same system. Notebook 04's
Hadamard-test loop does the latter: one circuit per basis state per
time point. `README.md` in this folder states the same distinction.

This notebook is only the map: prerequisites, learning objectives,
Contents, and reading paths. It does not build a Hamiltonian, and it
does not call Classiq, paulikit, or trotterkit. It has no prev/next
bar. `build_00_series_guide.py` is the source of truth; rebuild this
file by running that generator. `_nbutil.py` holds the roster and the
navigation line notebooks 01–06 use.
"""))

    cells.append(md(r"""
## Older filenames

These filenames are redirects. They are not the labs. Start at this
page, then open the series notebook that holds the text.

- [`N_coupled_harmonic_oscillators_1_D_N_2.ipynb`](N_coupled_harmonic_oscillators_1_D_N_2.ipynb)
  redirects here. The $N=2$ text is notebooks 01–04. Classiq
  execution, on Classiq's simulator only, is notebooks 03 and 04.
- [`N_coupled_harmonic_oscillators_1_D_arbitrary_N.ipynb`](N_coupled_harmonic_oscillators_1_D_arbitrary_N.ipynb)
  redirects here. The arbitrary-$N$ lab is notebook 05 (default
  $N=30$ in the parameter cell): paulikit, a coefficient-only
  Trotter bound, trotterkit evolution, and a Hadamard test that
  does not use Classiq.

`README.md` keeps the background, the software list (including
LaTeX and `cm-super` for the plot labels), and how to reproduce the
$N=2$ figures from notebook 04.
"""))

    cells.append(md(r"""
## Prerequisites

Before the work notebooks, you should be familiar with:

- Basic quantum computing: qubits, gates, and measurement.
- Hamiltonian simulation and quantum algorithms, at the level of a
  first course.
- Classical mechanics: coupled harmonic oscillators and normal modes.
- Linear algebra: eigenvalues, eigenvectors, and matrix operations.
- The Suzuki–Trotter product for time evolution. Notebook 02 states
  it (section 5). The repetition count from a published error bound
  is part of the Classiq pipeline (notebook 03, section 6.6.1), not
  part of the product-formula section.
- Python. Notebooks 01–04 also use NumPy, SciPy, SymPy, and
  Matplotlib. Notebook 05 uses NumPy and SciPy sparse matrices, and
  it assumes the Pauli-group facts used in its checks ($P^2=I$, and
  that a Pauli string is unitary).

Two extra dependencies are not needed for every notebook:

- **Classiq** (SDK, and a Classiq account for synthesize/execute) is
  required for notebooks 03 and 04. It is not required for notebook
  05.
- **paulikit** and **trotterkit** are required for notebook 05.
  `trotterkit` is built into the environment by `./bootstrap` or
  `make install` (or `make tools`). They are not required for the
  $N=2$ Classiq path.

## Learning objectives

1. Encode the classical coupled-oscillator variables in a normalized
   state and name the Hamiltonian that evolves that state (notebook
   01, sections 1–3).
2. Decompose that Hamiltonian into Pauli terms and state the
   Suzuki–Trotter product used for the evolution, including the short
   exponential-map reminder that points at the manifolds series
   (notebook 02, sections 4–5).
3. Run the $N=2$ pipeline in the Classiq SDK through the Hamiltonian
   matrix, the Pauli terms, the repetition bound, and time evolution
   on Classiq's simulator (notebook 03, section 6 through 6.6).
4. Recover the signed trajectory with the Hadamard test, and compare
   it with a magnitude-only readout and with the analytical solution
   (notebook 04, sections 6.7–7). Measurement alone yields
   magnitudes.
5. Repeat the pipeline for general $N$ with paulikit and trotterkit:
   a checked Pauli decomposition, a coefficient-only Trotter bound,
   statevector evolution, decoded trajectories, and a Hadamard test
   that does not call Classiq (notebook 05). That notebook assumes
   the language of notebooks 01 and 02. The Classiq path stays in
   notebooks 03 and 04.
6. Place the product-formula language next to the manifolds series
   without treating that geometry module as a substitute for this
   simulation (notebook 06).
"""))

    cells.append(md(f"""
## Contents

Notebooks 01–06 are the series. The older filenames above redirect
here.

### Theory

{_link("01_algorithm_and_encoding.ipynb")} | {_link("02_pauli_decomposition_and_trotter.ipynb")}

### N=2 labs

{_link("03_n2_classiq_pipeline.ipynb")} | {_link("04_hadamard_test_and_signed_trajectory.ipynb")}

### Scale-up

{_link("05_arbitrary_n_paulikit_trotterkit.ipynb")}

### Bridge

{_link("06_bridge_manifolds_and_product_formulas.ipynb")}

### What each notebook holds

- {_link("01_algorithm_and_encoding.ipynb")} — $N=2$ sections 1–3:
  the classical system, the quantum algorithm, and the amplitude
  encoding. No Classiq calls.
- {_link("02_pauli_decomposition_and_trotter.ipynb")} — $N=2$
  sections 4–5: the Pauli-term decomposition, exponential product
  formulas (Lie product, Suzuki–Trotter), and the section 5.1
  reminder of the exponential map. The geometry itself stays in the
  manifolds series.
- {_link("03_n2_classiq_pipeline.ipynb")} — $N=2$ section 6 through
  6.6: the Classiq SDK path, including the Trotter-repetition bound
  in section 6.6.1 and the evolution. This notebook needs Classiq.
- {_link("04_hadamard_test_and_signed_trajectory.ipynb")} — $N=2$
  sections 6.7–7: the Hadamard test on that Classiq pipeline, the
  signed trajectory, and the magnitude-only and analytical figures.
  This notebook needs Classiq. The section 7.2 driver is the long
  simulator synthesize/execute loop.
- {_link("05_arbitrary_n_paulikit_trotterkit.ipynb")} — the
  arbitrary-$N$ companion: paulikit for the Hamiltonian and the
  Pauli decomposition, the coefficient-only Trotter bound,
  trotterkit evolution, readout, and a Hadamard test without
  Classiq. The parameter cell and the cost preview stay part of
  that lab. A reader of notebooks 01–04 can enter it. It is not a
  byte-for-byte copy of the old arbitrary-$N$ file.
- {_link("06_bridge_manifolds_and_product_formulas.ipynb")} — a
  short bridge to product formulas and to
  [`07_bridge_product_formulas.ipynb`](../manifolds_lie_groups_quantum/07_bridge_product_formulas.ipynb)
  in the manifolds series. It does not replace notebooks 01–05.

Generators `build_00_series_guide.py` through
`build_06_bridge_manifolds_and_product_formulas.py` are the source
of truth; rebuild a notebook by running its generator.
`build_legacy_redirects.py` writes only the two redirects. This
guide has no demo and no code cell.
"""))

    cells.append(md(f"""
## Reading paths

1. **Theory.** {_trail("00_series_guide.ipynb", "01_algorithm_and_encoding.ipynb", "02_pauli_decomposition_and_trotter.ipynb")}
2. **N=2 labs.** {_trail("00_series_guide.ipynb", "03_n2_classiq_pipeline.ipynb", "04_hadamard_test_and_signed_trajectory.ipynb")}
3. **Full $N=2$ trail.** {_trail("00_series_guide.ipynb", "01_algorithm_and_encoding.ipynb", "02_pauli_decomposition_and_trotter.ipynb", "03_n2_classiq_pipeline.ipynb", "04_hadamard_test_and_signed_trajectory.ipynb")}
4. **Scale-up.** {_trail("00_series_guide.ipynb", "05_arbitrary_n_paulikit_trotterkit.ipynb")}
5. **Bridge.** {_trail("00_series_guide.ipynb", "06_bridge_manifolds_and_product_formulas.ipynb")}

Theory is the encoding and the Pauli / Trotter language (01–02).
The $N=2$ labs assume that language and then stay on the Classiq
simulator path (03–04). Scale-up is notebook 05: paulikit and
trotterkit, after notebooks 01 and 02, with 03–04 as the place the
Classiq and trotterkit choices diverge. The bridge (06) points at
the manifolds series, starting at
[`00_series_guide.ipynb`](../manifolds_lie_groups_quantum/00_series_guide.ipynb)
and at its product-formula notebook
[`07_bridge_product_formulas.ipynb`](../manifolds_lie_groups_quantum/07_bridge_product_formulas.ipynb).
Section 5.1 of notebook 02 sends the geometry there and keeps only
what this pipeline uses.

The older filenames redirect to this page. They do not hold a
second copy of the labs.
"""))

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
