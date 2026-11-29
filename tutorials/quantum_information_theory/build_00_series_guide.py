#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Build the quantum-information series guide (source of truth).

Run from the repository root or from this directory:

    python tutorials/quantum_information_theory/build_00_series_guide.py

The generated notebook is ``00_series_guide.ipynb`` beside this file.
It is the Contents hub only. Notebooks 01 and 02 are extracted.
Notebook 03 is not extracted here. The mega notebook remains the
working lab for Parts III–IV until that file lands.
This builder does not add a code cell and does not print a
reading-path card.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _nbutil import QI_ROSTER, md

OUT = Path(__file__).with_name("00_series_guide.ipynb")

_TITLE = dict(QI_ROSTER)


def _link(filename: str) -> str:
    return f"[{_TITLE[filename]}]({filename})"


def _trail(*filenames: str) -> str:
    return " → ".join(_link(filename) for filename in filenames)


def build_cells() -> list[nbf.NotebookNode]:
    cells: list[nbf.NotebookNode] = []

    cells.append(md(r"""
# Quantum information and information theory

Information theory studies **uncertainty** and **distinguishability**:
how much is unknown about a classical random variable or a quantum
state, and how well two states of knowledge (or two physical
preparations) can be told apart. It expresses those ideas with
real-valued measures — entropies, divergences, distances — and with
**channels** that map inputs to outputs.

The sets on which those measures live (probability simplices, sets of
density operators) are often not vector spaces under addition of
points; local geometry of distinguishability is developed in the
manifolds series (Fisher metric, density operators). This series
develops the **information measures and channels** themselves, with
coded checks, and ends with a map toward code-based post-quantum
cryptography (HQC named as a destination). It does not replace a
dedicated PQC / Open Quantum Safe notebook.

The single file
[`quantum_information_and_information_theory.ipynb`](quantum_information_and_information_theory.ipynb)
is still the lab for Parts III–IV, and still holds copies of
Parts I–II. This series is the map it is being split into.
Notebooks 01 and 02 are in the tree. Notebook 03 is not; the
Contents link below is the filename that extract will use.
Until 03 exists, open the mega notebook named in the next
section for Parts III–IV.

This notebook is only the map: prerequisites, learning objectives,
Contents, and reading paths. It does not compute an entropy, and it
does not call NumPy. It has no prev/next bar.
`build_00_series_guide.py` is the source of truth; rebuild this file
by running that generator. `_nbutil.py` holds the roster and the
navigation line notebooks 01–03 use.

> **Further reading (anchors).** T. M. Cover and J. A. Thomas,
> *Elements of Information Theory*, 2nd ed., Wiley, 2006.
> M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum
> Information*, Cambridge, 2000. M. M. Wilde, *Quantum Information
> Theory*, 2nd ed., Cambridge, 2017.
"""))

    cells.append(md(r"""
## Current mega notebook (transitional)

This file is still present and is still the lab for Parts III–IV.
It is not a redirect. Notebooks 01 and 02 are extracts of Parts
I–II; the mega still holds copies of those parts.

- [`quantum_information_and_information_theory.ipynb`](quantum_information_and_information_theory.ipynb)
  holds Part I (Shannon entropy, mutual information, KL, the binary
  symmetric channel, Hamming $[7,4]$ toy), Part II (von Neumann
  entropy, quantum relative entropy, fidelity and trace distance,
  Kraus CPTP, Holevo sketch), Part III (why cryptography cares,
  code-based idea, HQC as a destination, OQS off-ramp), and Part IV
  (bridges to the manifolds series and the wider lab).
  `build_notebook.py` is still the generator for that file.

`README.md` keeps the software list, the depth map, and the same
primary references.
"""))

    cells.append(md(r"""
## Prerequisites

- Linear algebra over $\mathbb{R}$ and $\mathbb{C}$.
- Basic discrete probability (mass functions, expectation).
- Undergraduate quantum mechanics: state vectors and density
  operators at the level of a first course (or the manifolds series,
  notebook 04 §A2).

## Learning objectives

1. Compute Shannon entropy, mutual information, and KL divergence on
   finite alphabets and interpret them in bits (notebook 01; also
   Part I of the mega notebook).
2. Describe a classical channel as a stochastic matrix; evaluate the
   binary symmetric channel (BSC) capacity formula numerically
   (notebook 01; also §I.4–I.5).
3. Compute von Neumann entropy and quantum relative entropy on small
   systems; relate purity to mixedness (notebook 02; also Part II
   §§II.1–II.3).
4. Compute fidelity and trace distance; interpret them as
   distinguishability measures (notebook 02; also §II.4).
5. Represent a qubit channel by Kraus operators and check the CPTP
   completeness relation numerically (notebook 02; also §§II.5–II.6).
6. Explain why coding / decoding hardness feeds code-based PQC, and
   where the dedicated cryptology notebook continues (HQC named)
   (notebook 03; today, Parts III–IV).
"""))

    cells.append(md(f"""
## Contents

Notebooks 01 and 02 are in this folder. Notebook 03 is not; that
link will fail until its extract lands. The mega notebook above is
still the text for Parts III–IV, and still holds copies of I–II.

| ID | Notebook | Arc |
|----|----------|-----|
| 00 | {_link("00_series_guide.ipynb")} | Contents, prerequisites, reading paths |
| 01 | {_link("01_classical_information.ipynb")} | Extracted. Part I: Shannon, mutual information, KL, BSC, Hamming |
| 02 | {_link("02_quantum_information.ipynb")} | Extracted. Part II: von Neumann, relative entropy, fidelity / trace distance, Kraus, Holevo |
| 03 | {_link("03_coding_and_pqc_offramp.ipynb")} | Forthcoming. Parts III–IV: coding / HQC / PQC off-ramp and lab bridges |

### What each notebook holds

- {_link("01_classical_information.ipynb")} — mega Part I: Shannon
  entropy, mutual information, Kullback–Leibler divergence, the
  binary symmetric channel, and the Hamming $[7,4]$ coding bridge.
- {_link("02_quantum_information.ipynb")} — mega Part II: density
  operators, von Neumann entropy, quantum relative entropy, fidelity
  and trace distance, Kraus CPTP channels, and the Holevo sketch.
- {_link("03_coding_and_pqc_offramp.ipynb")} — mega Parts III–IV:
  why cryptography cares about distinguishability, the code-based
  idea, HQC named as a destination, the Open Quantum Safe off-ramp,
  and bridges to the manifolds series. It does not implement a KEM.

`build_00_series_guide.py`, `build_01_classical_information.py`,
and `build_02_quantum_information.py` are the series generators in
this folder so far. The generator for 03 arrives with that
notebook. `build_notebook.py` still writes the mega notebook. This
guide has no demo and no code cell.
"""))

    cells.append(md(f"""
## Reading paths

1. **Classical.** {_trail("00_series_guide.ipynb", "01_classical_information.ipynb")}
2. **Quantum.** {_trail("00_series_guide.ipynb", "02_quantum_information.ipynb")}
3. **Coding and PQC.** {_trail("00_series_guide.ipynb", "03_coding_and_pqc_offramp.ipynb")}

Classical is Shannon language and the Hamming toy (01). Quantum is
the matching language on states and channels (02); it assumes the
Part I measures. Coding and PQC (03) names HQC as a destination and
points at
[`../post_quantum_cryptography`](../post_quantum_cryptography/)
for NIST / OQS engineering. Geometry of the underlying sets of
states and parameters stays in the manifolds series, starting at
[`00_series_guide.ipynb`](../manifolds_lie_groups_quantum/00_series_guide.ipynb).

Until notebook 03 exists, walk Parts III–IV inside
`quantum_information_and_information_theory.ipynb`. Classical and
quantum labs are notebooks 01 and 02.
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
