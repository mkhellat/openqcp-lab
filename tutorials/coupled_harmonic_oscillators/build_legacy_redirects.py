#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Write the two old CHO filenames as redirects.

The series generators ``build_00_series_guide.py`` through
``build_06_bridge_manifolds_and_product_formulas.py`` are the
source of truth. This script only rewrites

- ``N_coupled_harmonic_oscillators_1_D_N_2.ipynb``
- ``N_coupled_harmonic_oscillators_1_D_arbitrary_N.ipynb``

as short redirects to ``00_series_guide.ipynb``. It does not
contain the labs.

Run from the repository root or from this directory:

    python tutorials/coupled_harmonic_oscillators/build_legacy_redirects.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _nbutil import CHO_ROSTER, code, md

_OWNS = {
    "00_series_guide.ipynb": "Contents, prerequisites, reading paths",
    "01_algorithm_and_encoding.ipynb": "N=2 sections 1–3: algorithm and encoding",
    "02_pauli_decomposition_and_trotter.ipynb": (
        "N=2 sections 4–5: Pauli terms and Suzuki–Trotter"
    ),
    "03_n2_classiq_pipeline.ipynb": "N=2 section 6 through 6.6 (Classiq)",
    "04_hadamard_test_and_signed_trajectory.ipynb": (
        "N=2 sections 6.7–7: Hadamard test and signed trajectory"
    ),
    "05_arbitrary_n_paulikit_trotterkit.ipynb": (
        "Arbitrary N with paulikit and trotterkit"
    ),
    "06_bridge_manifolds_and_product_formulas.ipynb": (
        "Bridge to manifolds and product formulas"
    ),
}

_CARD = r"""
# Redirect card. The labs are in notebooks 00-06.
print("Start at 00_series_guide.ipynb")
print("Series: 00 -> 01 -> 02 -> 03 -> 04; scale-up 05; bridge 06")
"""


def _roster_table() -> str:
    lines = [
        "| ID | Notebook | What it owns |",
        "|----|----------|----------------|",
    ]
    for index, (filename, _title) in enumerate(CHO_ROSTER):
        lines.append(f"| {index:02d} | `{filename}` | {_OWNS[filename]} |")
    return "\n".join(lines)


def _page(title: str, lead: str) -> str:
    table = _roster_table()
    return f"""
# {title}

This filename is a redirect. The coupled-oscillator labs are the
series in this folder. Start at
[`00_series_guide.ipynb`](00_series_guide.ipynb).

{lead}

{table}

`build_legacy_redirects.py` writes only these redirects. The series
generators are the source of truth.
"""


PAGES: list[tuple[str, str, str]] = [
    (
        "N_coupled_harmonic_oscillators_1_D_N_2.ipynb",
        "Coupled harmonic oscillators, $N = 2$",
        (
            "The $N=2$ text that used to live in this file is notebooks\n"
            "01–04. The arbitrary-$N$ lab is notebook 05. Notebook 06\n"
            "points at product formulas in the manifolds series."
        ),
    ),
    (
        "N_coupled_harmonic_oscillators_1_D_arbitrary_N.ipynb",
        "Coupled harmonic oscillators, arbitrary $N$",
        (
            "The arbitrary-$N$ lab that used to live in this file is\n"
            "notebook 05. The $N=2$ text is notebooks 01–04. Notebook 06\n"
            "points at product formulas in the manifolds series."
        ),
    ),
]


def _notebook(cells: list[nbf.NotebookNode]) -> nbf.NotebookNode:
    return nbf.v4.new_notebook(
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


def main() -> None:
    for filename, title, lead in PAGES:
        cells = [md(_page(title, lead)), code(_CARD)]
        out = Path(__file__).with_name(filename)
        nbf.write(_notebook(cells), out)
        print(f"Wrote {out} with {len(cells)} cells")


if __name__ == "__main__":
    main()
