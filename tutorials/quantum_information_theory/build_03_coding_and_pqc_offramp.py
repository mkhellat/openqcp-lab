#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Build notebook 03 (source of truth): coding and PQC off-ramp.

Run from the repository root or from this directory:

    python tutorials/quantum_information_theory/build_03_coding_and_pqc_offramp.py

The generated notebook is ``03_coding_and_pqc_offramp.ipynb`` beside
this file. It holds Parts III–IV of
``quantum_information_and_information_theory.ipynb``: why
cryptography cares about distinguishability, the code-based idea,
HQC as a destination, the Open Quantum Safe off-ramp, and bridges
to the manifolds series and the wider lab. The wording of those
cells is that notebook's text. Classical information is notebook
01. Quantum information is notebook 02. This builder does not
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

OUT = Path(__file__).with_name("03_coding_and_pqc_offramp.ipynb")

INTRO = r"""
This notebook is Parts III–IV of
[`quantum_information_and_information_theory.ipynb`](quantum_information_and_information_theory.ipynb):
why cryptography cares about distinguishability, the code-based
idea, HQC as a destination, the Open Quantum Safe off-ramp, and
bridges to the manifolds series and the wider lab. The wording of
those cells is that notebook's text. Classical information is
notebook 01. Quantum information is notebook 02. The map is
[`00_series_guide.ipynb`](00_series_guide.ipynb).

`build_03_coding_and_pqc_offramp.py` is the source of truth;
rebuild this file by running that generator.
"""


def build_cells() -> list[nbf.NotebookNode]:
    cells: list[nbf.NotebookNode] = []
    cells.append(nav_md(OUT.name))
    cells.append(md(INTRO))

    # ---------------------------------------------------------------------------
    # Part III (extract, not rewrite)
    # ---------------------------------------------------------------------------
    cells.append(md(r"""
# Part III — Toward cryptography and PQC

## III.1 Why cryptography cares about information

Security definitions ask whether an adversary’s **view** is
distinguishable from an ideal view — equivalently, whether mutual
information or a distinguishing advantage is negligible. That is the
same language as Parts I–II (distinguishability of distributions or
states), applied to protocol transcripts rather than physics lab
states. This notebook does **not** develop reductionist security
proofs; it only records the link.

## III.2 Code-based cryptography (idea)

In **code-based** public-key schemes one publishes a scrambled
description of an error-correcting code. Legitimate users, who know
the hidden structure, can decode; adversaries face a generic decoding
problem that is believed hard. The Hamming toy in §I.5 is the opposite
regime: decoding is easy. Cryptographic codes are large and
structured so that decoding without the trapdoor is infeasible.

## III.3 HQC as a destination

**HQC** (Hamming Quasi-Cyclic) is a code-based key-encapsulation
mechanism in the NIST post-quantum cryptography process. Its hardness
story sits on decoding problems for quasi-cyclic codes — hence the
classical coding bridge above. This module only **names** HQC as a
downstream application of information-theoretic and coding ideas.

> **Further reading (pointers; verify current NIST status when
> implementing follow-ons).** NIST Post-Quantum Cryptography project
> pages and the HQC specification documents (round submissions). Do
> not treat this paragraph as a standards citation with frozen page
> numbers.

## III.4 Off-ramp — dedicated PQC notebook

Engineering depth belongs in a **separate** PQC / cryptology module:

- NIST PQC standards (ML-KEM, ML-DSA, SLH-DSA, HQC if/when standardized
  in the portfolio you target, …);
- RFCs / Internet-Drafts for protocol integration;
- Open Quantum Safe: [`liboqs`](https://github.com/open-quantum-safe/liboqs)
  and [`oqs-provider`](https://github.com/open-quantum-safe/oqs-provider).

No KEM implementation appears in this notebook.
"""))

    cells.append(code(r"""
print("PQC off-ramp: use NIST docs + OQS in a dedicated notebook.")
print("This cell intentionally performs no cryptography.")
"""))

    # ---------------------------------------------------------------------------
    # Part IV (extract, not rewrite)
    # ---------------------------------------------------------------------------
    cells.append(md(r"""
# Part IV — Bridges to the rest of the lab

- **Manifolds §A5 (Fisher)** — classical relative entropy and Fisher
  information organise local distinguishability of probability models;
  quantum Fisher / Bures geometry sits on density operators (Amari;
  Petz). This notebook computed the global divergences; that notebook
  computed the Riemannian metric on parameters.
- **Manifolds §A2** — convex geometry of density operators.
- **Module 05 / Hadamard test** — laboratory estimation of overlaps is
  one operational face of distinguishability; no Classiq dependency
  here.
- **Next graduate module** — PQC / OQS / RFCs, consuming the coding and
  distinguishability vocabulary introduced above.

> **Further reading.** S. Amari and H. Nagaoka, *Methods of Information
> Geometry*, AMS, 2000. D. Petz, *Quantum Information Theory and
> Quantum Statistics*, Springer, 2008.
"""))

    cells.append(md(r"""
## Takeaway

Classical and quantum information theory supply the numerical language
of uncertainty and distinguishability. Coding theory supplies the
bridge toward code-based post-quantum cryptography. Geometry of the
underlying sets of states and parameters lives next door in the
manifolds foundations notebook; standards-compliant PQC engineering
lives in a future dedicated module.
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
