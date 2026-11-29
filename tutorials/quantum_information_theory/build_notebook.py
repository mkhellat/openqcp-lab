#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Deprecated redirect builder for the old QI filename.

The series generators ``build_00_series_guide.py`` through
``build_03_coding_and_pqc_offramp.py`` are the source of truth.
This script only rewrites
``quantum_information_and_information_theory.ipynb`` as a short
redirect to ``00_series_guide.ipynb``. It does not contain the
labs, the coding off-ramp, or the bookshelf.

Run from the repository root or from this directory:

    python tutorials/quantum_information_theory/build_notebook.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _nbutil import code, md

OUT = Path(__file__).with_name(
    "quantum_information_and_information_theory.ipynb"
)


def build_cells() -> list[nbf.NotebookNode]:
    cells: list[nbf.NotebookNode] = []
    cells.append(md(r"""
# Quantum Information and Information Theory

This filename is a redirect. The information-theory labs are the
series in this folder. Start at [`00_series_guide.ipynb`](00_series_guide.ipynb).

| ID | Notebook | What it owns |
|----|----------|----------------|
| 00 | `00_series_guide.ipynb` | Map, prerequisites, reading paths |
| 01 | `01_classical_information.ipynb` | Part I: Shannon, mutual information, KL, BSC, Hamming |
| 02 | `02_quantum_information.ipynb` | Part II: von Neumann, relative entropy, fidelity / trace distance, Kraus, Holevo |
| 03 | `03_coding_and_pqc_offramp.ipynb` | Parts III–IV: coding / HQC / PQC off-ramp and lab bridges |

`build_notebook.py` is deprecated. It writes only this redirect.
The series generators are the source of truth.
"""))
    cells.append(code(r"""
# Redirect card. The labs are in notebooks 00-03.
print("Start at 00_series_guide.ipynb")
print("Series: 00 -> 01 (classical); 00 -> 02 (quantum); 00 -> 03 (coding/PQC)")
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
    print(
        f"Wrote {OUT} with {len(cells)} cells "
        f"({n_md} markdown, {n_code} code)"
    )


if __name__ == "__main__":
    main()
