#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Build the coupled-oscillator series guide (source of truth).

Run from the repository root or from this directory:

    python tutorials/coupled_harmonic_oscillators/build_00_series_guide.py

The generated notebook is ``00_series_guide.ipynb`` beside this file.
It is the Contents hub only. Notebooks 01–06 are not extracted here.
The two legacy notebooks remain the working labs until those files
land. This builder does not add a code cell and does not print a
reading-path card.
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
([arXiv:2303.13012](https://arxiv.org/abs/2303.13012)). The $N=2$
notebook in this folder develops the encoding, the Pauli
decomposition, and the Suzuki–Trotter product, then runs the circuit
in the Classiq SDK. The arbitrary-$N$ notebook repeats the pipeline
with [`paulikit`](https://pypi.org/project/paulikit/) and the
repository's `trotterkit`, and does not call Classiq.

Those two files are still the labs. This series is the map they are
being split into. Notebooks 01–06 are not in the tree yet. The
Contents links below are the filenames those extracts will use.
Until the files exist, open the legacy notebooks named in the next
section.

The exponential speedup proved in that paper is for one global
observable (their example: one oscillator's kinetic energy at a
given time), counted in oracle queries. It is not a claim that
rebuilding every signed trajectory $y_i(t)$ is exponentially cheaper
than a classical simulation of the same system. The $N=2$ notebook's
Hadamard-test loop does the latter: one circuit per basis state per
time point. `README.md` in this folder states the same distinction.

This notebook is only the map: prerequisites, learning objectives,
Contents, and reading paths. It does not build a Hamiltonian, and it
does not call Classiq, paulikit, or trotterkit. It has no prev/next
bar. `build_00_series_guide.py` is the source of truth; rebuild this
file by running that generator. `_nbutil.py` holds the roster and the
navigation line notebooks 01–06 will use.
"""))

    cells.append(md(r"""
## Legacy notebooks (transitional)

These files are still present and are still the labs. They are not
redirects.

- [`N_coupled_harmonic_oscillators_1_D_N_2.ipynb`](N_coupled_harmonic_oscillators_1_D_N_2.ipynb)
  holds the theory (sections 1–5), the Classiq pipeline (section 6
  through 6.6), the Hadamard test and the signed and magnitude-only
  figures (sections 6.7–7), and the summary. Classiq execution in
  that notebook uses Classiq's simulator only.
- [`N_coupled_harmonic_oscillators_1_D_arbitrary_N.ipynb`](N_coupled_harmonic_oscillators_1_D_arbitrary_N.ipynb)
  is the companion for any integer $N\ge 2$ (default $N=30$ in the
  parameter cell). It builds and Pauli-decomposes the Hamiltonian
  with paulikit, takes the Trotter-repetition count from a
  coefficient-only upper bound, evolves the state with trotterkit,
  and recovers signs with a Hadamard test that does not use Classiq.

`README.md` keeps the background, the software list (including
LaTeX and `cm-super` for the plot labels), and how to reproduce the
$N=2$ figures from the legacy notebook's own section numbers.
"""))

    cells.append(md(r"""
## Prerequisites

Before the work notebooks, you should be familiar with:

- Basic quantum computing: qubits, gates, and measurement.
- Hamiltonian simulation and quantum algorithms, at the level of a
  first course.
- Classical mechanics: coupled harmonic oscillators and normal modes.
- Linear algebra: eigenvalues, eigenvectors, and matrix operations.
- The Suzuki–Trotter product for time evolution. Notebook 02 is
  where this series will state it (today: section 5 of the $N=2$
  notebook). The repetition count from a published error bound is
  part of the Classiq pipeline (today: section 6.6.1 of that
  notebook), not part of the product-formula section.
- Python. The $N=2$ notebook also uses NumPy, SciPy, SymPy, and
  Matplotlib. The arbitrary-$N$ notebook uses NumPy and SciPy sparse
  matrices, and it assumes the Pauli-group facts used in its checks
  ($P^2=I$, and that a Pauli string is unitary).

Two extra dependencies are not needed for every notebook:

- **Classiq** (SDK, and a Classiq account for synthesize/execute) is
  required for notebooks 03 and 04, and for the legacy $N=2$
  notebook. It is not required for notebook 05.
- **paulikit** and **trotterkit** are required for notebook 05 and
  for the legacy arbitrary-$N$ notebook. `trotterkit` is built into
  the environment by `./bootstrap` or `make install` (or `make
  tools`). They are not required for the $N=2$ Classiq path.

## Learning objectives

1. Encode the classical coupled-oscillator variables in a normalized
   state and name the Hamiltonian that evolves that state (notebook
   01; today, sections 1–3 of the $N=2$ notebook).
2. Decompose that Hamiltonian into Pauli terms and state the
   Suzuki–Trotter product used for the evolution, including the short
   exponential-map reminder that points at the manifolds series
   (notebook 02; today, sections 4–5 of the $N=2$ notebook).
3. Run the $N=2$ pipeline in the Classiq SDK through the Hamiltonian
   matrix, the Pauli terms, the repetition bound, and time evolution
   on Classiq's simulator (notebook 03; today, section 6 through 6.6).
4. Recover the signed trajectory with the Hadamard test, and compare
   it with a magnitude-only readout and with the analytical solution
   (notebook 04; today, sections 6.7–7). Measurement alone yields
   magnitudes.
5. Repeat the pipeline for general $N$ with paulikit and trotterkit:
   a checked Pauli decomposition, a coefficient-only Trotter bound,
   statevector evolution, decoded trajectories, and a Hadamard test
   that does not call Classiq (notebook 05; today, the arbitrary-$N$
   notebook). That notebook assumes the language of sections 1–5 of
   the $N=2$ file. The Classiq path stays in notebooks 03 and 04.
6. Place the product-formula language next to the manifolds series
   without treating that geometry module as a substitute for this
   simulation (notebook 06).
"""))

    cells.append(md(f"""
## Contents

Notebooks 01–06 are not in this folder yet. Each link is the filename
in the series roster. Opening one before its extract lands will fail.
The legacy notebooks above are the text those links will be cut from.

### Theory

{_link("01_algorithm_and_encoding.ipynb")} | {_link("02_pauli_decomposition_and_trotter.ipynb")}

### N=2 labs

{_link("03_n2_classiq_pipeline.ipynb")} | {_link("04_hadamard_test_and_signed_trajectory.ipynb")}

### Scale-up

{_link("05_arbitrary_n_paulikit_trotterkit.ipynb")}

### Bridge

{_link("06_bridge_manifolds_and_product_formulas.ipynb")}

### What each notebook will hold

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
  that lab. It will be written so a reader of notebooks 01–04 can
  enter it; it is not a byte-for-byte move of the legacy file.
- {_link("06_bridge_manifolds_and_product_formulas.ipynb")} — a
  short bridge to product formulas and to
  [`07_bridge_product_formulas.ipynb`](../manifolds_lie_groups_quantum/07_bridge_product_formulas.ipynb)
  in the manifolds series. It does not replace notebooks 01–05.

`build_00_series_guide.py` is the only generator in this folder so
far. Generators for 01–06 arrive with those notebooks. This guide
has no demo and no code cell.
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
trotterkit, after sections 1–5, with 03–04 as the place the Classiq
and trotterkit choices diverge. The bridge (06) points at the
manifolds series, starting at
[`00_series_guide.ipynb`](../manifolds_lie_groups_quantum/00_series_guide.ipynb)
and at its product-formula notebook
[`07_bridge_product_formulas.ipynb`](../manifolds_lie_groups_quantum/07_bridge_product_formulas.ipynb).
Section 5.1 of the legacy $N=2$ notebook already sends the geometry
there and keeps only what this pipeline uses.

Until notebooks 01–06 exist, walk the same arcs inside the two
legacy files: sections 1–5, then section 6, of
`N_coupled_harmonic_oscillators_1_D_N_2.ipynb`, and the arbitrary-$N$
companion when the Classiq path is not the point.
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
