#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Build notebook 03 (source of truth): the N=2 Classiq pipeline.

Run from the repository root or from this directory:

    python tutorials/coupled_harmonic_oscillators/build_03_n2_classiq_pipeline.py

The generated notebook is ``03_n2_classiq_pipeline.ipynb``
beside this file. It holds section 6 through subsection 6.6 of
``N_coupled_harmonic_oscillators_1_D_N_2.ipynb`` (cells 23–50):
the Classiq SDK path, including the Trotter-repetition bound in
6.6.1 and the evolution on Classiq's simulator. The wording of
those cells is that notebook's text, including the code cells.
The Hadamard test starts at subsection 6.7 and is notebook 04.
A closing markdown cell, placed before the bottom navigation
line, says this notebook stops after 6.6 and that the pipeline
continues there. This builder does not edit the legacy notebook.

Heading cells keep ``jp-MarkdownHeadingCollapsed`` as stored on
the $N=2$ notebook. The series navigation line sits in the
first cell and the last cell.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat as nbf

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _nbutil import code, md, nav_md

OUT = Path(__file__).with_name("03_n2_classiq_pipeline.ipynb")

INTRO = r"""
This notebook is section 6 through subsection 6.6 of
`N_coupled_harmonic_oscillators_1_D_N_2.ipynb`: the Classiq
SDK path, including the Trotter-repetition bound in 6.6.1
and the evolution on Classiq's simulator. The wording of
those cells is that notebook's text, including the code.
The Hadamard test starts at subsection 6.7 in
[`04_hadamard_test_and_signed_trajectory.ipynb`](04_hadamard_test_and_signed_trajectory.ipynb).
Sections 1–5 are
[`01_algorithm_and_encoding.ipynb`](01_algorithm_and_encoding.ipynb)
and
[`02_pauli_decomposition_and_trotter.ipynb`](02_pauli_decomposition_and_trotter.ipynb).
This notebook calls Classiq. The map is
[`00_series_guide.ipynb`](00_series_guide.ipynb).

`build_03_n2_classiq_pipeline.py` is the source of truth;
rebuild this file by running that generator.
"""

# Closing note, not an extracted cell. The sliced cells stop at
# subsection 6.6; this cell says the Classiq pipeline continues
# in notebook 04. It is inserted after those cells.
HANDOFF = r"""
This notebook stops after subsection 6.6: Classiq evolution of the
$N=2$ Hamiltonian, and the repetition count from the
commutator-scaling bound. The Classiq pipeline continues in
[`04_hadamard_test_and_signed_trajectory.ipynb`](04_hadamard_test_and_signed_trajectory.ipynb)
at subsection 6.7, the Hadamard test and the signed trajectory.
That notebook uses the names defined through subsection 6.6.
"""

# N=2 notebook cells 23–50, in order. Each item is
# [cell_type, source, jp-MarkdownHeadingCollapsed or null, extra
# metadata]. Sources are the legacy cell text. ``md`` / ``code``
# apply the same end-whitespace normalization as notebooks 01 and 02.
_SLICES = json.loads(r"""
[
  [
    "markdown",
    "## 6. Implementation in Classiq",
    false,
    {}
  ],
  [
    "markdown",
    "In this section, the quabtum algorithm illustrated in the previous sections is deployed and simulated using the Classiq Python SDK.",
    null,
    {}
  ],
  [
    "markdown",
    "### 6.1. Two Particles",
    false,
    {}
  ],
  [
    "markdown",
    "For $N=2$, the following encoding will be used to create a matrix representation of $\\sqrt{\\mathbf{M}} \\; \\mathbf{B}$ and consequently $\\mathbf{B}$ and $\\mathbf{H}$.\n$$\n\\begin{aligned}\n|0\\rangle &= \n\\begin{bmatrix}\n1\\\\\n0\n\\end{bmatrix}\\\\\n|1\\rangle &= \n\\begin{bmatrix}\n0\\\\\n1\n\\end{bmatrix} \\\\\n|0, 0\\rangle &= \n\\begin{bmatrix}\n1\\\\\n0\\\\\n0\n\\end{bmatrix}\n\\quad\n|0, 1\\rangle = \n\\begin{bmatrix}\n0\\\\\n0\\\\\n1\n\\end{bmatrix} \\\\\n|1, 1\\rangle &= \n\\begin{bmatrix}\n0\\\\\n1\\\\\n0\n\\end{bmatrix}\n\\end{aligned}\n$$\nThis encoding would result in :\n$$\n\\mathbf{B} =\n\\begin{bmatrix}\n\\sqrt{\\frac{\\kappa_{00}}{m_0}} & 0 &  \\sqrt{\\frac{\\kappa_{01}}{m_0}} \\\\\n0 & \\sqrt{\\frac{\\kappa_{11}}{m_1}} & -\\sqrt{\\frac{\\kappa_{01}}{m_1}}\n\\end{bmatrix}\n\\qquad\n\\mathbf{H} = -\n\\begin{bmatrix}\n0 & 0 & \\sqrt{\\frac{\\kappa_{00}}{m_0}} & 0 &  \\sqrt{\\frac{\\kappa_{01}}{m_0}} \\\\\n0 & 0 & 0 & \\sqrt{\\frac{\\kappa_{11}}{m_1}} & -\\sqrt{\\frac{\\kappa_{01}}{m_1}} \\\\\n\\sqrt{\\frac{\\kappa_{00}}{m_0}} & 0 & 0 & 0 & 0 \\\\\n0 & \\sqrt{\\frac{\\kappa_{11}}{m_1}} & 0 & 0 & 0 \\\\\n\\sqrt{\\frac{\\kappa_{01}}{m_0}} & -\\sqrt{\\frac{\\kappa_{01}}{m_1}} & 0 & 0 & 0\n\\end{bmatrix}\n$$\nFor the initial conditions, we take $\\dot{y}_0(0) = 1$, $\\dot{y}_1(0) = -1$, and $y_0(0) = y_1(0) = 0$ which corresponds to a total energy $E=1/2(\\dot{y}_0^2(0) + \\dot{y}_1^2(0)) = 1$ and consequently to the initial state :\n$$\n|\\psi(0)\\rangle = \n\\begin{bmatrix}\n\\frac{1}{\\sqrt{2}} \\\\\n-\\frac{1}{\\sqrt{2}} \\\\\n0 \\\\\n0 \\\\\n0\n\\end{bmatrix}.\n$$",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Setup: Classiq authentication\n####################################################\n\n\n# Setup: Classiq Authentication\n# Run this cell to authenticate - required before synthesize()/execute()\n# calls later in this notebook. If you are behind a proxy, set\n# http_proxy/https_proxy to your actual proxy address before calling\n# authenticate() (the lines below are commented out by default since\n# most environments do not need a proxy to reach Classiq):\n# import os\n# os.environ['http_proxy'] = \"<PROXY_ADDRESS>\"\n# os.environ['https_proxy'] = \"<PROXY_ADDRESS>\"\n\nimport classiq\nclassiq.authenticate()",
    null,
    {}
  ],
  [
    "markdown",
    "### 6.2. Initial State",
    null,
    {}
  ],
  [
    "markdown",
    "In the Hamiltonian simulation depicted above, $\\mathbf{B}$ has an $N \\times M$ matrix representation and $\\mathbf{H}$ is an $(N+M) \\times (N+M)$ matrix where $M=N(N+1)/2$. The integer $N+M$ is not a power of $2$; hence, operators $\\mathbf{H}$ and the states they could operate on create subspaces of vector spaces encoded by integral numbers of qubits. In other words, the minimum number of qubits necessary for encoding is:\n$$\n\\left\\lceil \\log_2{\\left(\\frac{N^2}{2} + \\frac{3N}{2}\\right)} \\right\\rceil.\n$$",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Setup: imports and environment configuration\n####################################################\n\n\n# Setup: Imports and Environment Configuration\n# This notebook assumes you have set up the base environment\n# as described in the main README.md\n\n####################\n# Core imports\n####################\n# Standard library\nimport json\nimport math\nimport time\nfrom enum import Enum\n\n# Scientific computing\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport matplotlib.patches as mpatches\nfrom scipy.optimize import fsolve\n\n# Symbolic mathematics\nfrom sympy import sqrt, Symbol, symbols, conjugate, Matrix, zeros, log\nfrom sympy import I as j\nfrom sympy import Function, Eq, exp, simplify, solve, lambdify, cos, eye, diff\nfrom sympy.physics.quantum import TensorProduct\n\n# Jupyter/IPython\nfrom IPython.display import display, Markdown\n\n# Configure matplotlib for LaTeX rendering\nplt.rcParams['text.usetex'] = True\n\n####################\n# Classiq imports\n####################\nfrom classiq import (\n    PauliTerm, Pauli, SparsePauliOp, SparsePauliTerm, IndexedPauli,\n)\nfrom classiq import QArray, QBit, CReal, prepare_amplitudes\nfrom classiq import Output, H, RY, SDG, control, invert, allocate\n# Aliased: this notebook later binds X to a SymPy Pauli matrix (cell\n# defining Pauli matrices), which would otherwise shadow Classiq's X gate.\nfrom classiq import X as XGate\nfrom classiq import (CustomHardwareSettings,\n                     Preferences, QuantumProgram, create_model, qfunc,\n                    set_preferences, set_execution_preferences)\nfrom classiq import suzuki_trotter\nfrom classiq import (\n    show, synthesize, write_qmod, execute, get_transpiled_circuit_metrics,\n)\nfrom classiq.execution import ExecutionPreferences, ClassiqBackendPreferences",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Define the initial state as a list of amplitudes:\n# NOTE: the state and consequently operators would\n#       be padded\n####################################################\nN = 2\nsize = math.ceil(math.log(N**2/2 + 3*N/2, 2))\nprint(f'number of qubits needed : {size}')\ninitial_state = np.zeros(2**size)\n\ninitial_state[0] = 1/sqrt(2)\ninitial_state[1] = -1/sqrt(2)",
    null,
    {}
  ],
  [
    "markdown",
    "### 6.3. Hamiltonian Matrix Representation",
    null,
    {}
  ],
  [
    "markdown",
    "For the specific encoding formulated, Hamiltonian matrix could be created as follows :",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Functions to prepare the Hamiltonian Matrix\n#  - prepare_symbols(N)\n#  - prepare_hmatrix(N)\n####################################################\n\n\n# Physical parameters\ndef prepare_symbols(N):\n    # masses\n    M = symbols(f'm0:{N}', real=True)\n    # spring coefficients\n    K = [\n        [symbols(f'k{i}{j}', real=True) for j in range(i, N)]\n        for i in range(N)\n    ]\n    return M, K\n\n\n# Hamiltonian matrix: B has one column per spring (Babbush et al.,\n# PRX 13, 041041, Sec. III) - wall spring (i, i) in row i, coupling\n# (l, m) with +sqrt(k_lm/m_l) in row l and -sqrt(k_lm/m_m) in row m.\ndef prepare_hmatrix(N):\n    hamiltonian_matrix, B = [], []\n    BC = N * (N + 1) // 2\n    M, K = prepare_symbols(N)\n    pairs = [(l, m) for l in range(N) for m in range(l + 1, N)]\n    for i in range(N + BC):\n        if i < N:\n            row = [0] * (N + i) + [sqrt(K[i][0] / M[i])] + [0] * (N - i - 1)\n            row.extend(\n                sqrt(K[l][m - l] / M[i]) if i == l\n                else -sqrt(K[l][m - l] / M[i]) if i == m\n                else 0\n                for l, m in pairs\n            )\n            B.append(row[N:N + BC])\n        else:\n            row = [B[l][i - N] for l in range(N)] + [0] * BC\n        hamiltonian_matrix.append(row)\n    hamiltonian_matrix = [\n        [-element for element in row] for row in hamiltonian_matrix\n    ]\n    return hamiltonian_matrix, B",
    null,
    {}
  ],
  [
    "markdown",
    "For $N=2$, Hamiltonian is a $5 \\times 5$ matrix with the following entries :",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Instantiate the symbolic Hamiltonian for N=2\n#  - prepare_symbols(N), prepare_hmatrix(N) defined\n#    above\n####################################################\n\n\nM, K = prepare_symbols(N)\nhamiltonian_matrix, B = prepare_hmatrix(N)\n#display(Matrix(hamiltonian_matrix))\nprint(\"-\" * 30)\nprint(\"hamiltonian_matrix : \")\nfor row in hamiltonian_matrix:\n    print(row)\nprint(\"-\" * 30)\nprint(\"B : \")\nfor row in B:\n    print(row)",
    null,
    {}
  ],
  [
    "markdown",
    "### 6.4. Pauli Terms Decomposition",
    null,
    {}
  ],
  [
    "markdown",
    "We could automate padding of the Hamiltonian matrix to the nearest necessary qubits to find the corresponding Pauli terms decomposition.",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Pauli matrix/enum definitions and mapping helpers\n####################################################\n\n\n# Define Pauli matrices\nI = Matrix([[1, 0], [0, 1]])\nX = Matrix([[0, 1], [1, 0]])\nY = Matrix([[0, -j], [j, 0]])\nZ = Matrix([[1, 0], [0, -1]])\n\n# Define Pauli enum\nclass Pauli(Enum):\n    I = 0\n    X = 1\n    Y = 2\n    Z = 3\n\n# Map matrices to Pauli terms\npauli_map = {\n    'I': I,\n    'X': X,\n    'Y': Y,\n    'Z': Z\n}",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Functions to prepare Pauli decomposition\n#  - pad_matrix_to_power_of_two(matrix)\n#  - decompose_to_pauli_terms(matrix)\n#  - convert_terms_to_pauli_enum(pauli_terms)\n#  - decode_state(result, N, M, K, E)\n####################################################\n\n\n# Pad matrix to nearest size of a power of two\ndef pad_matrix_to_power_of_two(matrix):\n    if not isinstance(matrix, Matrix):\n        matrix = Matrix(matrix)\n    rows, cols = matrix.shape\n    new_size = 2**int(np.ceil(np.log2(max(rows, cols))))\n    padded_matrix = zeros(new_size, new_size)\n    padded_matrix[:rows, :cols] = matrix\n    return padded_matrix\n\n\n# Decompose padded matrix to Pauli terms\ndef decompose_to_pauli_terms(matrix):\n    matrix = pad_matrix_to_power_of_two(matrix)\n    n = int(log(matrix.shape[0], 2))\n    pauli_terms = []\n    pauli_labels = ['I', 'X', 'Y', 'Z']\n    for i in range(4**n):\n        indices = np.unravel_index(i, (4,) * n)\n        tensor_product = pauli_map[pauli_labels[indices[0]]]\n        label = pauli_labels[indices[0]]\n        for j in range(1, n):\n            tensor_product = TensorProduct(\n                tensor_product, pauli_map[pauli_labels[indices[j]]]\n            )\n            label += pauli_labels[indices[j]]\n        coefficient = (matrix * tensor_product).trace() / (2**n)\n        pauli_terms.append((coefficient, label, tensor_product))\n    return pauli_terms\n\n\n# Convert pauli_terms to Classiq PauliTerms\ndef convert_terms_to_pauli_enum(pauli_terms):\n    pauli_enum_map = {\n        'I': Pauli.I,\n        'X': Pauli.X,\n        'Y': Pauli.Y,\n        'Z': Pauli.Z\n    }\n    converted_terms = []\n    for coeff, term, tp in pauli_terms:\n        if coeff != 0:\n            converted_term = [pauli_enum_map[char] for char in term]\n            converted_terms.append(\n                PauliTerm(pauli=converted_term, coefficient=coeff)\n            )\n    return converted_terms\n\n\n# Print pauli_terms as a nice table\ndef print_pauli_terms_as_table(pauli_terms):\n    # Filter out terms with zero coefficient\n    filtered_terms = [\n        (i, pt[1], str(pt[0]))\n        for i, pt in enumerate(\n            [pt for pt in pauli_terms if pt[0] != 0], start=1\n        )\n    ]\n    # Define table headers\n    headers = [\"#\", \"Pauli Term\", \"Coefficient\"]\n    # Calculate column widths\n    col_widths = [\n        max(len(str(item)) for item in col)\n        for col in zip(*([headers] + filtered_terms))\n    ]\n    # Create a format string for rows\n    row_format = \"│ \" + \" │ \".join(f\"{{:<{w}}}\" for w in col_widths) + \" │\"\n    # Create the table\n    table = []\n    table.append(\"╒\" + \"╤\".join(\"═\" * (w + 2) for w in col_widths) + \"╕\")\n    table.append(row_format.format(*headers))\n    table.append(\"╞\" + \"╪\".join(\"═\" * (w + 2) for w in col_widths) + \"╡\")\n    for row in filtered_terms:\n        table.append(row_format.format(*row))\n    table.append(\"╘\" + \"╧\".join(\"═\" * (w + 2) for w in col_widths) + \"╛\")\n    # Print the table\n    print(\"\\n\".join(table))\n\n\n# Print circuit depth info as a table\ndef print_depth_as_table(depth, cx_count):\n    width = 25\n    print(f\"╒{'═' * width}╤{'═' * width}╕\")\n    print(f\"| Exponentiation depth    | {depth:<{width - 1}}|\")\n    print(f\"╞{'═' * width}╪{'═' * width}╡\")\n    print(f\"| Exponentiation CX-count | {cx_count:<{width - 1}}|\")\n    print(f\"╘{'═' * width}╧{'═' * width}╛\")\n\n\n# Decode result (qubit states) to find y and dy/dt\ndef decode_state(result, N, M, K, E):\n    total_shots = sum(result.values())\n    amps = np.zeros(N**2 // 2 + 3 * N // 2)\n    for state, shots in result.items():\n        amps[int(state, 2)] = sqrt(shots / total_shots)\n    vy = sqrt(2*E) * amps[:N]\n    y = sqrt(2 * E) * np.array(\n        [sqrt(M[i] / K[i][0]) * amps[N + i] for i in range(N)]\n    )\n    return y, vy",
    null,
    {}
  ],
  [
    "markdown",
    "For $N=2$, out of the 64 Pauli terms for the $8 \\times 8$ padded Hamiltonian matrix, only 12 have non-zero coefficients.",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Decompose the N=2 Hamiltonian matrix into Pauli\n# terms\n####################################################\n\n\npauli_terms = decompose_to_pauli_terms(hamiltonian_matrix)\nhamiltonian = convert_terms_to_pauli_enum(pauli_terms)\nprint_pauli_terms_as_table(pauli_terms)",
    null,
    {}
  ],
  [
    "markdown",
    "### 6.5. Hamiltonian Evaluation\n\nSection 6.4 decomposed the Hamiltonian symbolically, in terms\nof the spring constants and masses as SymPy variables. Before\nit can be evolved on a real circuit, those symbols need actual\nnumeric values - the physical parameters of the specific\ntwo-oscillator system this notebook simulates.",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Evaluate the Hamiltonian at specific parameter\n# values\n#  - dense_to_sparse_hamiltonian(pauli_terms,\n#    num_qubits)\n####################################################\n\n\n# Substitute specific values into the symbolic Hamiltonian\nk00_value = 1.0\nk01_value = 2.0\nk11_value = 3.0\nm0_value = 1.0\nm1_value = 2.0\n\n\nvalues = {K[0][0]: k00_value, K[0][1]:\n          k01_value, K[1][0]: k11_value,\n          M[0]: m0_value, M[1]: m1_value}\n\nevaluated_hamiltonian = [\n    PauliTerm(\n        pauli=term.pauli,\n        coefficient=term.coefficient.subs(values)\n    ) for term in hamiltonian\n]\n\nprint('\\n'.join(str(t) for t in evaluated_hamiltonian))\n\n\ndef dense_to_sparse_hamiltonian(pauli_terms, num_qubits):\n    \"\"\"Convert a dense CArray[PauliTerm] Hamiltonian to a SparsePauliOp.\n\n    suzuki_trotter's pauli_operator argument moved from a plain list of\n    dense PauliTerms (one Pauli per qubit, including identities) to a\n    SparsePauliOp (only non-identity qubits listed per term) - see\n    https://docs.classiq.io/latest/qmod-reference/language-reference/\n    classical-types/#hamiltonians.\n    Identity-only terms map to a SparsePauliTerm with an empty paulis\n    list, which SparsePauliOp accepts as a bare scalar contribution.\n\n    IndexedPauli.index counts qubits from the RIGHT (index 0 = last\n    tensor factor), the OPPOSITE convention from PauliTerm.pauli's list\n    position (position 0 = first/leftmost tensor factor). Confirmed by\n    comparing classiq.pauli_operator_to_matrix() output against an\n    independent NumPy tensor-product reconstruction of the same dense\n    Hamiltonian: using index=i directly produced a genuinely different\n    (wrong) matrix, not just a relabeling - hence the num_qubits-1-i\n    flip below.\n    \"\"\"\n    sparse_terms = [\n        SparsePauliTerm(\n            paulis=[\n                IndexedPauli(pauli=p, index=num_qubits - 1 - i)\n                for i, p in enumerate(term.pauli)\n                if p != Pauli.I\n            ],\n            coefficient=term.coefficient,\n        )\n        for term in pauli_terms\n    ]\n    return SparsePauliOp(terms=sparse_terms, num_qubits=num_qubits)\n\n\nevaluated_hamiltonian_sparse = dense_to_sparse_hamiltonian(\n    evaluated_hamiltonian, size\n)",
    null,
    {}
  ],
  [
    "markdown",
    "### 6.6. Hamiltonian Evolution in Time",
    false,
    {}
  ],
  [
    "markdown",
    "<div style=\"border: 2px solid orange; padding: 10px;\">\n\nSpecial care should be taken in setting `order` and\n`repetition` parameters of the `suzuki_trotter` as a\nfirst-order trotter would definitely lead to the appearance\nof states not relevant to our (physical) subspace of the\nintegral qubit space.\n\n**Guaranteed, not just observed:** first-order Trotter\nleaks nonzero probability into the mathematically-unphysical\npadding subspace (basis states $|101\\rangle, |110\\rangle,\n|111\\rangle$ for this $N{=}2$ system - real dimension 5, padded\nto 8 for the 3-qubit register) at *any* finite `repetitions`\n($r$), no matter how large. This is a structural guarantee, not\na numerical coincidence: each individual Pauli term in the\nHamiltonian couples the physical and padding blocks (verified\nbelow - every one of the 12 terms has a nonzero physical-padding\noff-diagonal block), even though their *sum* does not (the full\npadded Hamiltonian is exactly block-diagonal, so exact evolution\nnever leaks at all). Trotter's entire mechanism is applying\neach term's exponential *separately*, so every finite-`dt` step\nnecessarily passes through padding-mixing operators - the\nleaked amplitude shrinks with $dt$, but is never exactly zero\nfor finite $r$. Higher orders are not exempt either, for the\nsame structural reason (see the order-2/4 columns below) - they\njust suppress the leakage faster as $r$ grows. Checked directly\nby simulating `order` $\\in \\{1, 2, 4\\}$ against $r \\in\n\\{1, 4, 16, 64\\}$ at $t \\approx 10.76$ (see the code cell below) and\ncomparing each Trotterized state against the exact\n$e^{-i\\hat{H}t}|\\psi(0)\\rangle$:\n\n| order | $r=1$ | $r=4$ | $r=16$ | $r=64$ |\n|---|---|---|---|---|\n| 1 | 0.145638 | 0.087526 | 0.032694 | 0.005004 |\n| 2 | 0.815556 | 0.123176 | 0.009115 | 0.000038 |\n| 4 | 0.522497 | 0.567264 | 0.000001 | 0.000000 |\n\n(table entries are leaked probability $\\sum_{k \\ge 5} |\\langle\nk|\\psi_{\\text{Trotter}}(t)\\rangle|^2$; exact evolution gives exactly\n$0$ at every $r$, since the padded Hamiltonian is block-diagonal\nbetween the physical and padding subspaces - padding leakage is\npurely a finite-$r$ Trotter *approximation* artifact, not a property\nof the exact Hamiltonian)\n\nThe pattern is **not** \"first order leaks, higher orders don't\" - at\n$r{=}1$, 2nd and 4th order leak *more* than 1st order (0.82 and 0.52\nvs 0.15). What actually holds, confirmed by fitting leakage against\n$r$ over a wider sweep, is that leakage falls off as\n$O(r^{-2 \\cdot \\text{order}})$ - i.e. it scales with the same\nexponent as the Trotter formula's own known error order. So leakage\nis not a separate defect of low order specifically; it is the\ngeneral Trotter approximation error itself, observed in the padding\nbasis. Because 1st order's error falls off the slowest with $r$\n($r^{-2}$ vs $r^{-4}$ for 2nd order and $r^{-8}$ for 4th order), it\nrequires disproportionately more repetitions than a higher-order\nformula to bring padding-subspace leakage down to the same level.\n\n**Asymptotic behavior (order vs. repetitions):** the small-$r$\ntable above is not even reliably monotonic - at order 4,\nleakage goes UP from $r{=}1$ (0.522) to $r{=}4$ (0.567) before\ndropping sharply by $r{=}16$. So a clean falling trend cannot be\nread off directly from that table; a larger, more careful sweep\nis needed. The hypothesis worth testing is that\nleakage falls specifically as $O(r^{-2 \\cdot \\text{order}})$, the\nsame power as each order's own known Trotter error scaling. If\nthat is the exact asymptotic rate (not just an approximate\ntrend over the range already shown), then the rescaled quantity\n$\\text{leakage} \\cdot r^{2 \\cdot \\text{order}}$ should settle onto a\nconstant as $r$ grows, rather than keep drifting. Checked\ndirectly at $r = 50, 100, 200, 400, 800$:\n\n| $r$ | order 1: leak $\\cdot\\, r^{2}$ | order 2: leak $\\cdot\\, r^{4}$ | order 4: leak $\\cdot\\, r^{8}$ |\n|---|---|---|---|\n| 50 | 19.233 | 633.077 | 2765.790 |\n| 100 | 21.616 | 630.184 | 2743.952 |\n| 200 | 22.070 | 629.326 | 2738.545 |\n| 400 | 22.095 | 629.102 | 2737.196 |\n| 800 | 22.055 | 629.046 | 2736.846 |\n\nEach column visibly settles onto a constant as $r$ doubles\n(order 1: $19.2 \\to 21.6 \\to 22.1 \\to 22.1 \\to 22.1$, and similarly\nfor orders 2 and 4) rather than continuing to drift - confirming\n$O(r^{-2 \\cdot \\text{order}})$ is the actual asymptotic scaling at\neach order, not merely a rough fit over the small-$r$ range shown\nearlier.\n\nThe code cell below plots this on log-log axes (leakage vs\n$r$), where a power law becomes a straight line whose slope is\n$-2 \\cdot \\text{order}$ - a direct visual and numerical check of\nthe same claim (fitted slopes: $-1.96$, $-4.00$, $-8.00$ for\norder 1, 2, 4 respectively, matching theory to within 2%).\n\nThis is the concrete order-vs-repetitions tradeoff: doubling $r$\nat order 1 only cuts leakage by $2^2=4\\times$, while doubling $r$\nat order 4 cuts it by $2^8=256\\times$. So for a fixed leakage\ntarget, order 1 needs far more repetitions than order 4 - not\nbecause order 1 leaks more at a given $r$ (it often leaks less,\nsee the small-$r$ rows above), but because its leakage shrinks\nso much more slowly as $r$ grows. This is exactly why `order=4`\nwas chosen for this notebook's own `suzuki_trotter` calls (see\n§ 6.6.1 below) rather than a lower order compensated by a much\nlarger `repetitions`.\n\n**Why this connects to the error bounds derived in § 6.6.1:**\nthe same commutator-scaling bounds that set `repetitions` there\n(Propositions 16 and J.2 of Childs et al. 2021) bound the *overall*\ntrace-distance error of the Trotterized state against the exact one\n- and leakage into the padding subspace is, by definition, bounded\nabove by that same overall error, since padding-subspace population\nis just one component of the full state-vector discrepancy. In other\nwords: `repetitions` chosen to satisfy the rigorous target accuracy\nin § 6.6.1 automatically keeps padding-subspace leakage at or\nbelow that same target - no separate padding-specific bound is\nneeded. This is the precise, quantified version of \"special care\nshould be taken.\"\n\n</div>",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Verify padding-subspace leakage vs Trotter order/r\n#  - check_per_term_block_coupling(pauli_terms,\n#    physical_dim)\n#  - leakage_demo(t, physical_dim)\n#  - asymptotic_scaling_check(t, physical_dim)\n####################################################\n\n\n# Measure how much probability a Trotterized evolution leaks into\n# the mathematically-unphysical padding subspace (states >= index 5\n# for this N=2 system), at orders 1/2/4 and a range of repetitions,\n# compared against the exact e^{-iHt} evolution of the same padded\n# Hamiltonian. Uses evaluated_hamiltonian and initial_state defined\n# above - no new physical assumptions, just a direct NumPy/SciPy\n# cross-check of what suzuki_trotter approximates.\n\nfrom scipy.linalg import expm as _scipy_expm\n\n_pmat = {\n    Pauli.I: np.eye(2),\n    Pauli.X: np.array([[0, 1], [1, 0]]),\n    Pauli.Y: np.array([[0, -1j], [1j, 0]]),\n    Pauli.Z: np.array([[1, 0], [0, -1]]),\n}\n\n\ndef _term_to_matrix(term):\n    mat = _pmat[term.pauli[0]]\n    for p in term.pauli[1:]:\n        mat = np.kron(mat, _pmat[p])\n    return complex(term.coefficient) * mat\n\n\ndef check_per_term_block_coupling(pauli_terms, physical_dim=5):\n    \"\"\"Confirm each Pauli term individually couples the physical and\n    padding blocks, even though their sum does not (block-diagonal\n    full Hamiltonian). This is the structural reason 1st-order Trotter\n    is guaranteed to leak at any finite r: applying each term's\n    exponential separately (rather than the block-diagonal sum's\n    exponential) necessarily passes through padding-mixing operators.\n    \"\"\"\n    term_mats = [_term_to_matrix(term) for term in pauli_terms]\n    n_coupling = 0\n    for term, mat in zip(pauli_terms, term_mats):\n        off_block = mat[:physical_dim, physical_dim:]\n        if np.max(np.abs(off_block)) > 1e-10:\n            n_coupling += 1\n    h_full = sum(term_mats).real\n    h_off_block = h_full[:physical_dim, physical_dim:]\n    print(\n        f\"{n_coupling}/{len(pauli_terms)} individual Pauli terms \"\n        \"couple the physical/padding blocks\"\n    )\n    print(\n        \"full Hamiltonian's physical-padding block max|entry|: \"\n        f\"{np.max(np.abs(h_off_block)):.2e} (exactly block-diagonal)\"\n    )\n\n\ndef _trotter_step_1st_order(dt, term_mats):\n    U = np.eye(term_mats[0].shape[0], dtype=complex)\n    for mat in term_mats:\n        U = _scipy_expm(-1j * dt * mat) @ U\n    return U\n\n\ndef _trotter_step_2nd_order(dt, term_mats):\n    U = np.eye(term_mats[0].shape[0], dtype=complex)\n    for mat in term_mats:\n        U = _scipy_expm(-1j * (dt / 2) * mat) @ U\n    for mat in reversed(term_mats):\n        U = _scipy_expm(-1j * (dt / 2) * mat) @ U\n    return U\n\n\ndef _trotter_step_4th_order(dt, term_mats):\n    # Suzuki's recursive 4th-order construction from the 2nd-order\n    # step, same triple-product-with-negative-middle-step formula\n    # used in compute_alpha_comm_4th_order below.\n    p = 1 / (4 - 4 ** (1 / 3))\n    U_p = _trotter_step_2nd_order(p * dt, term_mats)\n    U_mid = _trotter_step_2nd_order((1 - 4 * p) * dt, term_mats)\n    return U_p @ U_p @ U_mid @ U_p @ U_p\n\n\n_STEP_FNS = {\n    1: _trotter_step_1st_order,\n    2: _trotter_step_2nd_order,\n    4: _trotter_step_4th_order,\n}\n\n\ndef _leakage_at(t, order, r, physical_dim=5):\n    term_mats = [_term_to_matrix(term) for term in evaluated_hamiltonian]\n    dim = term_mats[0].shape[0]\n    dt = t / r\n    u_step = _STEP_FNS[order](dt, term_mats)\n    u_total = np.eye(dim, dtype=complex)\n    for _ in range(r):\n        u_total = u_step @ u_total\n    psi = u_total @ initial_state\n    return np.sum(np.abs(psi[physical_dim:]) ** 2)\n\n\ndef leakage_demo(t, physical_dim=5):\n    # Print leaked probability into the padding subspace by order/r.\n    term_mats = [_term_to_matrix(term) for term in evaluated_hamiltonian]\n    dim = term_mats[0].shape[0]\n    h_full = sum(term_mats).real\n    psi_exact = _scipy_expm(-1j * h_full * t) @ initial_state\n\n    print(f\"{'order':>5} {'r':>5}  {'leakage':>10}  {'||err||':>10}\")\n    for order in (1, 2, 4):\n        for r in (1, 4, 16, 64):\n            dt = t / r\n            u_step = _STEP_FNS[order](dt, term_mats)\n            u_total = np.eye(dim, dtype=complex)\n            for _ in range(r):\n                u_total = u_step @ u_total\n            psi = u_total @ initial_state\n            leak = np.sum(np.abs(psi[physical_dim:]) ** 2)\n            err = np.linalg.norm(psi - psi_exact)\n            print(f\"{order:>5} {r:>5}  {leak:>10.6f}  {err:>10.4f}\")\n\n\ndef asymptotic_scaling_check(t, physical_dim=5):\n    \"\"\"Confirm leakage * r^(2*order) settles onto a constant as r\n    grows, for each order - i.e. that O(r^{-2*order}) is the exact\n    asymptotic scaling, not just an approximate fit over small r.\n    \"\"\"\n    r_values = (50, 100, 200, 400, 800)\n    header = f\"{'r':>5}\" + \"\".join(\n        f\"  order {o}: leak*r^{2 * o:<3}\" for o in (1, 2, 4)\n    )\n    print(header)\n    for r in r_values:\n        row = f\"{r:>5}\"\n        for order in (1, 2, 4):\n            leak = _leakage_at(t, order, r, physical_dim)\n            rescaled = leak * r ** (2 * order)\n            row += f\"  {rescaled:>18.3f}\"\n        print(row)\n\n\ncheck_per_term_block_coupling(evaluated_hamiltonian)\nprint()\nleakage_demo(t=10.762932)\nprint()\nasymptotic_scaling_check(t=10.762932)",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Log-log plot: leakage vs r, confirming the fitted\n# power-law slope matches -2*order\n#  - plot_leakage_scaling(t, r_values)\n####################################################\n\n\n# Log-log plot of leakage vs repetitions r, one line per order. A\n# power law leakage ~ C * r^(-2*order) becomes a straight line with\n# slope -2*order on log-log axes - a much more direct visual proof of\n# the exact exponent than the rescaled-constant table above, since\n# any deviation from a straight line (or a wrong slope) is immediately\n# visible, and the fitted slope can be compared to theory numerically.\n\n\ndef plot_leakage_scaling(t, r_values=(50, 100, 200, 400, 800)):\n    fig, ax = plt.subplots(figsize=(6, 5))\n    for order in (1, 2, 4):\n        leaks = [_leakage_at(t, order, r) for r in r_values]\n        ax.loglog(r_values, leaks, marker=\"o\", label=f\"order={order}\")\n\n        log_r = np.log(r_values)\n        log_leak = np.log(leaks)\n        slope, _ = np.polyfit(log_r, log_leak, 1)\n        print(\n            f\"order={order}: fitted slope={slope:.4f} \"\n            f\"(theory: {-2 * order})\"\n        )\n\n    ax.set_xlabel(r\"repetitions $r$\")\n    ax.set_ylabel(\"leaked probability\")\n    ax.set_title(\n        r\"Padding-subspace leakage vs $r$: slope $= -2 \\cdot \\mathrm{order}$\"\n    )\n    ax.legend()\n    ax.grid(True, which=\"both\", alpha=0.3)\n    plt.tight_layout()\n    plt.show()\n\n\nplot_leakage_scaling(t=10.762932)",
    null,
    {}
  ],
  [
    "markdown",
    "#### 6.6.1. How many Trotter repetitions does this actually need?\n\n**The intuition: Trotterization is an approximation, not an exact recipe.**\n\n`suzuki_trotter` doesn't compute $e^{-i\\hat H t}$ exactly - it can't,\nin general, because the Hamiltonian is a *sum* of several Pauli terms\nthat don't all commute with each other, and $e^{A+B} \\ne e^A e^B$\nunless $A$ and $B$ commute. Instead, it approximates the evolution by\nchopping the total time $t$ into `repetitions` ($r$) smaller steps of\nsize $t/r$, and within each small step, applying each Pauli term's\nown (exactly computable) exponential one after another. This is a\ngenuinely good approximation for small enough time steps - but the\napproximation error doesn't vanish on its own. It has to be driven\ndown by making $r$ large enough for the given $t$.\n\n**This matters because `repetitions` in this notebook was previously\nset arbitrarily** - a fixed constant (`4`) in one loop, `2 *\nloop_index` in the other - with no connection to how accurate the\nresult actually needs to be. Checked directly: at the largest time\npoint this notebook sweeps ($t\\approx10.76$), the old fixed\n`repetitions=4` gives a measured probability distribution with **L1\nerror $\\approx 0.46$** against the exact statevector reference\n(`scipy.linalg.expm`, an independent calculation with no\napproximation) - not shot noise, a genuinely wrong quantum state. At\nsmall $t$ the same fixed value is fine; the problem only shows up as\n$t$ grows, which is exactly the kind of bug that's easy to miss by\neyeballing a few early results.\n\n**The fix: a rigorous, published error bound - not a fitted heuristic.**\n\nHow many repetitions are *actually* needed for a given Hamiltonian\nand accuracy target is a genuinely active research question, not\nsettled textbook material - the naive bound (using the sum of each\nPauli term's coefficient magnitude, $\\Lambda = \\sum_i |c_i|$) is\nprovably correct but can be extremely loose, and how much tighter a\nbound can be made depends on exploiting how much the Hamiltonian's\nterms actually commute with each other. This notebook uses the\nrigorous **commutator-scaling** bound from Childs, Su, Tran, Wiebe,\nand Zhu, *\"Theory of Trotter Error with Commutator Scaling\"*, Phys.\nRev. X 11, 011020 (2021), [arXiv:1912.08854](https://arxiv.org/abs/1912.08854)\n- specifically their **Proposition 16**, the tight bound for the\n2nd-order (Strang) product formula:\n\n$$\n\\|\\mathscr{S}_2(t) - e^{-itH}\\| \\;\\le\\;\n\\frac{t^3}{12}\\sum_{\\gamma_1}\\Big\\|\\big[\\textstyle\\sum_{\\gamma_3>\\gamma_1} H_{\\gamma_3},\\,\n\\big[\\textstyle\\sum_{\\gamma_2>\\gamma_1} H_{\\gamma_2},\\, H_{\\gamma_1}\\big]\\big]\\Big\\|\n\\;+\\;\n\\frac{t^3}{24}\\sum_{\\gamma_1}\\Big\\|\\big[H_{\\gamma_1},\\,\n\\big[H_{\\gamma_1},\\,\\textstyle\\sum_{\\gamma_2>\\gamma_1} H_{\\gamma_2}\\big]\\big]\\Big\\|\n\\;=:\\; \\alpha_{\\rm comm}\\, t^3,\n$$\n\na sum of **nested commutators** between each term $H_{\\gamma_1}$ and\nthe \"tail\" of later terms in the sum, rather than a bound built from\nraw coefficient magnitudes alone. Terms that commute (or nearly\ncommute) with the rest of the Hamiltonian contribute little to\n$\\alpha_{\\rm comm}$, however large their own coefficient is - this is\nthe whole point of the commutator-scaling approach, and it's why it\ncan be substantially tighter than $\\Lambda$-based bounds. Checked\ndirectly for this notebook's Hamiltonian: 24 of the 66 pairs of Pauli\nterms have a nonzero commutator (the rest genuinely commute), and\n$\\alpha_{\\rm comm} \\approx 0.62$ versus a naive-bound-equivalent\n$\\Lambda^2 \\approx 13.2$ - about $3\\times$ tighter, purely from\nexploiting this Hamiltonian's actual structure rather than assuming\nthe worst case.\n\nSolving $\\alpha_{\\rm comm}\\,t^3/r^2 \\le \\epsilon$ for $r$ given a\ntarget error $\\epsilon$:\n\n$$\nr = \\left\\lceil \\sqrt{\\frac{\\alpha_{\\rm comm}\\,t^3}{\\epsilon}} \\right\\rceil.\n$$\n\nClassiq's actual circuits use `order=4` (a higher-order formula with\nbetter error scaling than the 2nd-order bound above), so using this\n2nd-order bound to choose $r$ is conservative - it asks for at least\nas many repetitions as truly needed, never fewer.\n\n**Verified against the real backend, not just the formula.**\n\nTwo independent checks confirm this is a genuine, non-vacuous bound,\nnot just a formula that looks reasonable: (1) computed the actual\nStrang-formula error directly (via `scipy.linalg.expm`) across\nseveral $(t, r)$ pairs and confirmed the Proposition 16 bound is\nnever violated - it always over-estimates the true error, as a valid\nupper bound must; (2) ran the **real Classiq simulator**, `order=4`,\nat $t\\approx10.76$ with the formula's recommended $r=125$: measured\nL1 probability error $\\approx 0.015$ against the exact reference -\nmore than $30\\times$ better than the old fixed `repetitions=4`\n(error $\\approx 0.46$), at a circuit depth of about 36000 gates (a\nreal cost, but a manageable one for this notebook's purposes).\n\n**A tighter, 4th-order-specific bound.**\n\nSince Classiq's circuits actually use `order=4`, not the 2nd-order\nformula Proposition 16 covers, a natural next question is whether a\nbound *specific* to the 4th-order (Suzuki) formula lets us use fewer\nrepetitions still. The same paper derives one: **Proposition J.2**\ngives an explicit 4th-order error bound for a Hamiltonian split into\n**three** internally-commuting groups $H = H_1 + H_2 + H_3$, as a\nweighted sum of nested 5-fold commutators\n$\\|[H_i,[H_j,[H_k,[H_l,H_m]]]]\\|$ with 81 coefficients given in the\npaper's Table 2 (the paper itself is explicit that, unlike\nPropositions 15/16, this higher-order bound is not rigorously proven\ntight - only empirically observed to be close, on the systems the\nauthors tested).\n\nThis notebook's 12-term Hamiltonian *can* be partitioned into exactly\nthree such internally-commuting groups - checked directly (treat each\npair of terms as an edge in a graph if they don't commute, then\ngraph-color it; a valid 3-coloring exists here, with every group\nverified pairwise-commuting by direct matrix computation, not just\nassumed):\n\n$$\nH_1 = \\{IXI, ZXZ, XIX, YIY\\}, \\quad\nH_2 = \\{XZX, YZY, IXZ, ZXI\\}, \\quad\nH_3 = \\{XZZ, XIZ, XZI, XII\\}\n$$\n\n(labels are Pauli strings, e.g. `IXI` means $I\\otimes X\\otimes I$).\nCorrectly transcribing all 81 five-index coefficients in Table 2 by\neye from the rendered PDF was judged too error-prone to trust (a\nwrong coefficient could silently produce an invalid, too-small\nbound) - so instead the exact coefficients were parsed\nprogrammatically from the paper's original $\\LaTeX$ source\n(`pf2k.tex`, the table environment defining `tab:pf4-3`), eliminating\ntranscription risk entirely rather than trying to read it more\ncarefully.\n\nThe resulting bound was verified the same two ways as Proposition 16\nabove: (1) it is never violated by directly-computed empirical error\nacross several $(t,r)$ points; (2) run for real, at $t\\approx10.76$\nit recommends $r=51$, and running that on Classiq's actual simulator\n(`order=4`) gives measured L1 error $\\approx 0.017$ - essentially\nmatching Proposition 16's $r=125$ result (error $\\approx 0.015$) at\n**less than half the circuit depth** (about 14800 gates vs 36000).\nSince both bounds are independently valid, `required_trotter_repetitions`\nbelow takes whichever gives the smaller (tighter) answer at each $t$\n- still always a safe, verified upper bound, just the better one\nwhen both are available.",
    false,
    {}
  ],
  [
    "code",
    "####################################################\n# Derive required Suzuki-Trotter repetitions from\n# real error bounds (Childs et al. 2021)\n#  - compute_alpha_comm_2nd_order(pauli_terms)\n#  - required_trotter_repetitions(t, target_error)\n#  - compute_alpha_comm_4th_order(pauli_terms)\n#  - required_trotter_repetitions_4th_order(t,\n#    target_error)\n####################################################\n\n\n# Compute the number of Suzuki-Trotter repetitions needed to hit a\n# target accuracy at a given evolution time t, using the RIGOROUS\n# commutator-scaling error bound for the 2nd-order Suzuki (Strang)\n# formula from Childs, Su, Tran, Wiebe, Zhu, \"A Theory of Trotter\n# Error\" (PRX 11, 011020 (2021); arXiv:1912.08854), Proposition 16 -\n# not an empirical fit, a provable upper bound. See markdown above\n# for the derivation and why a naive sum-of-coefficients bound is\n# much looser than this for our Hamiltonian.\n\n_pauli_matrix = {\n    Pauli.I: np.eye(2),\n    Pauli.X: np.array([[0, 1], [1, 0]]),\n    Pauli.Y: np.array([[0, -1j], [1j, 0]]),\n    Pauli.Z: np.array([[1, 0], [0, -1]]),\n}\n\n\ndef _pauli_term_to_matrix(term):\n    \"\"\"Build the dense matrix for one PauliTerm (tensor product of\n    single-qubit Pauli matrices, scaled by the term's coefficient).\"\"\"\n    m = np.array([[1]])\n    for p in term.pauli:\n        m = np.kron(m, _pauli_matrix[p])\n    return float(term.coefficient) * m\n\n\ndef _commutator(a, b):\n    return a @ b - b @ a\n\n\ndef compute_alpha_comm_2nd_order(pauli_terms):\n    \"\"\"The Proposition 16 commutator-scaling constant for a Hamiltonian\n    given as a list of PauliTerm summands H = sum_g H_g:\n\n      alpha_comm = (1/12) * sum_g || [tail_g, [tail_g, H_g]] ||\n                  + (1/24) * sum_g || [H_g, [H_g, tail_g]] ||\n\n    where tail_g = sum_{g' > g} H_g' (all later terms in the list).\n    The Trotter error bound is then\n      ||S_2(t) - exp(-iHt)|| <= alpha_comm * t^3 / r^2\n    for r repetitions of the 2nd-order formula (each of length t/r).\n    \"\"\"\n    H_matrices = [_pauli_term_to_matrix(term) for term in pauli_terms]\n    n = len(H_matrices)\n    term1 = 0.0\n    term2 = 0.0\n    for g in range(n):\n        tail = (\n            sum(H_matrices[g + 1:]) if g + 1 < n\n            else np.zeros_like(H_matrices[0])\n        )\n        inner1 = _commutator(tail, H_matrices[g])\n        term1 += np.linalg.norm(_commutator(tail, inner1), ord=2)\n        inner2 = _commutator(H_matrices[g], tail)\n        term2 += np.linalg.norm(_commutator(H_matrices[g], inner2), ord=2)\n    return term1 / 12.0 + term2 / 24.0\n\n\n_alpha_comm = compute_alpha_comm_2nd_order(evaluated_hamiltonian)\nprint(f\"alpha_comm (Proposition 16, this Hamiltonian) = {_alpha_comm:.4f}\")\n\n\ndef required_trotter_repetitions(t, target_error, alpha=_alpha_comm):\n    \"\"\"Repetitions r such that the Proposition-16 error bound is\n    <= target_error: alpha * t^3 / r^2 <= target_error, so\n    r = sqrt(alpha * t^3 / target_error).\n\n    Classiq's actual circuits use order=4 (steeper error scaling than\n    the 2nd-order formula this bound covers), so using this bound is\n    conservative (safe, not wasteful) - verified directly against the\n    real Classiq backend at t=10.76, order=4 (see markdown above).\n    \"\"\"\n    if t == 0:\n        return 1\n    r = np.sqrt(alpha * abs(t) ** 3 / target_error)\n    return max(1, int(np.ceil(r)))\n\n\n# Sanity-check across this notebook's actual time range.\nfor _t in (0.1, 1.0, 5.0, 10.762932):\n    print(\n        f\"t={_t:9.4f}  repetitions needed for target_error=0.05: \"\n        f\"{required_trotter_repetitions(_t, target_error=0.05)}\"\n    )\n\n# --- 4th-order-specific bound (Proposition J.2), now implemented ---\n# Classiq's circuits use order=4, not the 2nd-order formula Proposition\n# 16 covers - Proposition 16 is used above as a safe, general-purpose\n# bound. A tighter, 4th-order-specific bound exists (Proposition J.2,\n# same paper) for a Hamiltonian split into 3 mutually-commuting-\n# internally groups. Implemented here using the exact coefficient\n# table parsed programmatically from the paper's LaTeX source\n# (arXiv:1912.08854 source, pf2k.tex lines 180-206) - not transcribed\n# by eye, to avoid any risk of a silent typo in a 81-entry table.\n\n# The 3-group partition verified earlier (each group's terms checked\n# pairwise commuting) for this notebook's 12-term Hamiltonian:\n_group1_labels = {\"IXI\", \"ZXZ\", \"XIX\", \"YIY\"}\n_group2_labels = {\"XZX\", \"YZY\", \"IXZ\", \"ZXI\"}\n_group3_labels = {\"XZZ\", \"XIZ\", \"XZI\", \"XII\"}\n\n\ndef _pauli_term_label(term):\n    return \"\".join(p.name for p in term.pauli)\n\n\ndef _group_hamiltonian_matrix(pauli_terms, labels):\n    return sum(\n        _pauli_term_to_matrix(term)\n        for term in pauli_terms\n        if _pauli_term_label(term) in labels\n    )\n\n\n# Table 2 (Childs, Su, Tran, Wiebe, Zhu 2021), coefficients c_{i,j,k,l,m}\n# for the nested commutator [H_i,[H_j,[H_k,[H_l,H_m]]]] in the 4th-order,\n# 3-summand Trotter error bound. Parsed from the LaTeX source (not\n# transcribed by eye from the rendered PDF table).\n_TABLE_2 = {\n    (1,1,1,2,1): 0.0047, (1,1,1,3,1): 0.0047, (1,1,1,3,2): 0.0043,\n    (1,1,2,2,1): 0.0057, (1,1,2,3,1): 0.0057, (1,1,2,3,2): 0.0057,\n    (1,1,3,2,1): 0.0057, (1,1,3,3,1): 0.0057, (1,1,3,3,2): 0.0057,\n    (1,2,1,2,1): 0.0046, (1,2,1,3,1): 0.0046, (1,2,1,3,2): 0.0035,\n    (1,2,2,2,1): 0.0074, (1,2,2,3,1): 0.0070, (1,2,2,3,2): 0.0062,\n    (1,2,3,2,1): 0.0082, (1,2,3,3,1): 0.0082, (1,2,3,3,2): 0.0082,\n    (1,3,1,2,1): 0.0046, (1,3,1,3,1): 0.0046, (1,3,1,3,2): 0.0035,\n    (1,3,2,2,1): 0.0070, (1,3,2,3,1): 0.0058, (1,3,2,3,2): 0.0046,\n    (1,3,3,2,1): 0.0082, (1,3,3,3,1): 0.0074, (1,3,3,3,2): 0.0074,\n    (2,1,1,2,1): 0.0150, (2,1,1,3,1): 0.0150, (2,1,1,3,2): 0.0141,\n    (2,1,2,2,1): 0.0161, (2,1,2,3,1): 0.0161, (2,1,2,3,2): 0.0161,\n    (2,1,3,2,1): 0.0161, (2,1,3,3,1): 0.0161, (2,1,3,3,2): 0.0161,\n    (2,2,1,2,1): 0.0239, (2,2,1,3,1): 0.0239, (2,2,1,3,2): 0.0212,\n    (2,2,2,2,1): 0.0315, (2,2,2,3,1): 0.0306, (2,2,2,3,2): 0.0290,\n    (2,2,3,2,1): 0.0303, (2,2,3,3,1): 0.0303, (2,2,3,3,2): 0.0303,\n    (2,3,1,2,1): 0.0179, (2,3,1,3,1): 0.0179, (2,3,1,3,2): 0.0153,\n    (2,3,2,2,1): 0.0232, (2,3,2,3,1): 0.0206, (2,3,2,3,2): 0.0179,\n    (2,3,3,2,1): 0.0259, (2,3,3,3,1): 0.0241, (2,3,3,3,2): 0.0241,\n    (3,1,1,2,1): 0.0204, (3,1,1,3,1): 0.0204, (3,1,1,3,2): 0.0186,\n    (3,1,2,2,1): 0.0225, (3,1,2,3,1): 0.0225, (3,1,2,3,2): 0.0217,\n    (3,1,3,2,1): 0.0225, (3,1,3,3,1): 0.0225, (3,1,3,3,2): 0.0225,\n    (3,2,1,2,1): 0.0423, (3,2,1,3,1): 0.0423, (3,2,1,3,2): 0.0377,\n    (3,2,2,2,1): 0.0585, (3,2,2,3,1): 0.0571, (3,2,2,3,2): 0.0537,\n    (3,2,3,2,1): 0.0502, (3,2,3,3,1): 0.0502, (3,2,3,3,2): 0.0502,\n    (3,3,1,2,1): 0.0423, (3,3,1,3,1): 0.0423, (3,3,1,3,2): 0.0377,\n    (3,3,2,2,1): 0.0681, (3,3,2,3,1): 0.0641, (3,3,2,3,2): 0.0601,\n    (3,3,3,2,1): 0.0648, (3,3,3,3,1): 0.0621, (3,3,3,3,2): 0.0628,\n}\n\n\ndef compute_alpha_comm_4th_order(pauli_terms):\n    \"\"\"Proposition J.2's alpha (coefficient of t^5 in the error bound)\n    for our Hamiltonian split into the 3 verified-commuting groups.\"\"\"\n    H_list = [\n        _group_hamiltonian_matrix(pauli_terms, labels)\n        for labels in (_group1_labels, _group2_labels, _group3_labels)\n    ]\n    alpha = 0.0\n    for (i, j, k, l, m), c in _TABLE_2.items():\n        Hi, Hj, Hk, Hl, Hm = (\n            H_list[i - 1], H_list[j - 1], H_list[k - 1],\n            H_list[l - 1], H_list[m - 1],\n        )\n        nested = _commutator(\n            Hi, _commutator(Hj, _commutator(Hk, _commutator(Hl, Hm)))\n        )\n        alpha += c * np.linalg.norm(nested, ord=2)\n    return alpha\n\n\n_alpha_4th = compute_alpha_comm_4th_order(evaluated_hamiltonian)\nprint(f\"alpha_4th (Proposition J.2, this Hamiltonian) = {_alpha_4th:.4f}\")\n\n\ndef required_trotter_repetitions_4th_order(t, target_error, alpha=_alpha_4th):\n    \"\"\"Repetitions for Classiq's actual order=4 formula, using the\n    formula-specific Proposition J.2 bound: alpha * t^5 / r^4 <= eps.\n\n    Not a rigorously proven tight bound (the paper's own authors note\n    this - only proven for order <= 2), but verified here against the\n    real Classiq backend: at t=10.76, this gives r=51 with measured\n    L1 error ~0.017 against the exact reference, versus r=125 (and\n    error ~0.015) from the conservative Proposition 16 bound above -\n    less than half the circuit depth for comparable accuracy.\n    \"\"\"\n    if t == 0:\n        return 1\n    r = (alpha * abs(t) ** 5 / target_error) ** 0.25\n    return max(1, int(np.ceil(r)))\n\n\nfor _t in (0.1, 0.744077, 5.410031, 10.762932):\n    print(\n        f\"t={_t:9.4f}  repetitions (4th-order-specific, target_error=0.05): \"\n        f\"{required_trotter_repetitions_4th_order(_t, target_error=0.05)}\"\n    )\n\n\n# Both bounds are valid upper bounds; the 4th-order-specific one is\n# tighter for this Hamiltonian (verified above and against the real\n# backend). Redefine required_trotter_repetitions - the function\n# actually used by the driver loops below - to take the smaller\n# (tighter, still-safe) of the two.\n_required_trotter_repetitions_2nd_order = required_trotter_repetitions\n\n\ndef required_trotter_repetitions(t, target_error):\n    \"\"\"Repetitions needed for Classiq's order=4 circuits to hit\n    target_error, using whichever of the two verified bounds above\n    (Proposition 16, 2nd-order; Proposition J.2, 4th-order-specific)\n    gives the smaller (tighter) answer - both are valid upper bounds\n    for this Hamiltonian, so taking the minimum is still safe.\n    \"\"\"\n    return min(\n        _required_trotter_repetitions_2nd_order(t, target_error),\n        required_trotter_repetitions_4th_order(t, target_error),\n    )\n",
    null,
    {}
  ]
]
""")


def _cell(kind: str, source: str, collapsed, extra: dict) -> nbf.NotebookNode:
    if kind == "markdown":
        if collapsed is None:
            cell = md(source)
        else:
            cell = md(source, collapsed=collapsed)
    elif kind == "code":
        cell = code(source)
    else:
        raise ValueError(f"unknown cell type {kind!r}")
    if extra:
        cell.metadata.update(extra)
    return cell


def build_cells() -> list[nbf.NotebookNode]:
    cells: list[nbf.NotebookNode] = []
    cells.append(nav_md(OUT.name))
    cells.append(md("# N=2 Classiq pipeline"))
    cells.append(md(INTRO))
    for kind, source, collapsed, extra in _SLICES:
        cells.append(_cell(kind, source, collapsed, extra))
    cells.append(md(HANDOFF))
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
