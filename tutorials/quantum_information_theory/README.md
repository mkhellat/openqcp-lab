# Quantum Information and Information Theory

A foundations tutorial on **classical and quantum information
measures** — entropy, relative entropy, channels, and
distinguishability — with coded checks on small alphabets and qubit
systems. It feeds later cryptology work (including code-based PQC such
as HQC) without implementing cryptographic primitives here.

Cross-links the manifolds foundations notebook for density-operator
geometry and the Fisher metric; it does **not** redo Lie theory.

Start at `00_series_guide.ipynb`. That notebook is the Contents hub:
prerequisites, learning objectives, and clickable reading paths.
Notebooks 01–03 are the series.
`quantum_information_and_information_theory.ipynb` is a redirect
to `00_series_guide.ipynb`. It is not the lab.


## Rebuild

The Python generators are the source of truth; each series `.ipynb`
is rebuilt from its generator. `_nbutil.py` holds the roster and the
prev/Contents/next line notebooks 01–03 use (the hub itself has
no navigation bar). `build_notebook.py` is deprecated: it only
writes the redirect at the old filename.

- `build_00_series_guide.py`
- `build_01_classical_information.py`
- `build_02_quantum_information.py`
- `build_03_coding_and_pqc_offramp.py`
- `_nbutil.py`
- `build_notebook.py` (deprecated redirect writer)


# Series

Notebooks 01–03 are the series. The older filename below is a
redirect to `00_series_guide.ipynb`. It is not the lab.
`build_notebook.py` writes only that redirect.

| ID | Notebook | Arc |
|----|----------|-----|
| 00 | `00_series_guide.ipynb` | Contents, prerequisites, reading paths |
| 01 | `01_classical_information.ipynb` | Extracted. Part I: Shannon, mutual information, KL, BSC, Hamming |
| 02 | `02_quantum_information.ipynb` | Extracted. Part II: von Neumann, relative entropy, fidelity / trace distance, Kraus, Holevo |
| 03 | `03_coding_and_pqc_offramp.ipynb` | Extracted. Parts III–IV: coding / HQC / PQC off-ramp and lab bridges |

Reading paths, as linked trails in the hub:

1. **Classical.** 00 → 01
2. **Quantum.** 00 → 02
3. **Coding and PQC.** 00 → 03

Older filename (redirect to `00_series_guide.ipynb`):

- `quantum_information_and_information_theory.ipynb`


# Software Requirements

- `numpy`
- `scipy`
- `matplotlib`

These are in the top-level `requirements.txt`. No Classiq, no
`paulikit` / `trotterkit`, no Open Quantum Safe in this module.


# Depth map

| Part | Content | Code depth |
|------|---------|------------|
| I | Shannon entropy, mutual information, KL, classical channels (BSC), Hamming coding bridge | Full labs |
| II | von Neumann entropy, quantum relative entropy, fidelity / trace distance, Kraus CPTP, Holevo sketch | Full labs |
| III | Why crypto cares; code-based idea; **HQC** as destination; OQS/RFCs off-ramp | Prose + schematic |
| IV | Bridges to manifolds (Fisher) and the wider lab | Short |

**Graduation:** NIST PQC standards, RFCs, and Open Quantum Safe
(`liboqs`, `oqs-provider`) continue in
[`../post_quantum_cryptography`](../post_quantum_cryptography/) —
not in this file.


# Further reading (primary)

Full bibliographic detail is inside the notebook. Anchors:

- T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd
  ed., Wiley, 2006.
- M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum
  Information*, Cambridge, 2000.
- M. M. Wilde, *Quantum Information Theory*, 2nd ed., Cambridge, 2017.


# GNU GPL v3+

Copyright (C) 2026 Mohammadreza Khellat GNU GPL v3+

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 3, or (at your option)
any later version.

This program is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
General Public License for more details.

See also https://www.gnu.org/licenses/gpl.html
