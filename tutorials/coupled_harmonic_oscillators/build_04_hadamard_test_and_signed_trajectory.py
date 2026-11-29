#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Build notebook 04 (source of truth): Hadamard test and trajectory.

Run from the repository root or from this directory:

    python tutorials/coupled_harmonic_oscillators/build_04_hadamard_test_and_signed_trajectory.py

The generated notebook is
``04_hadamard_test_and_signed_trajectory.ipynb`` beside this
file. It holds subsections 6.7 through 7 of
``N_coupled_harmonic_oscillators_1_D_N_2.ipynb`` (cells 51–80),
plus the section 8 summary: the Hadamard test, the signed
trajectory, the magnitude-only readout, the analytical
comparison, and the summary. The wording of those cells is
that notebook's text, including the code cells. The Classiq
pipeline through subsection 6.6 is notebook 03. This notebook
continues that pipeline; it does not start over. This builder
does not edit the legacy notebook.

Heading cells keep ``jp-MarkdownHeadingCollapsed`` as stored on
the $N=2$ notebook. The magnitude-only plot cell keeps
``scrolled``. The series navigation line sits in the first
cell and the last cell.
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

OUT = Path(__file__).with_name("04_hadamard_test_and_signed_trajectory.ipynb")

INTRO = r"""
This notebook continues the Classiq pipeline from subsection 6.6 of
[`03_n2_classiq_pipeline.ipynb`](03_n2_classiq_pipeline.ipynb).
It is not a fresh start. It holds subsections 6.7 through 7 of
`N_coupled_harmonic_oscillators_1_D_N_2.ipynb`, plus the
section 8 summary: the Hadamard test, the signed trajectory,
the magnitude-only readout, and the analytical comparison.
The wording of those cells is that notebook's text, including
the code. They use names defined through subsection 6.6, the
same way those cells do in the legacy notebook. This notebook
calls Classiq. The map is
[`00_series_guide.ipynb`](00_series_guide.ipynb).

`build_04_hadamard_test_and_signed_trajectory.py` is the source
of truth; rebuild this file by running that generator.
"""

# N=2 notebook cells 51–80, in order. Each item is
# [cell_type, source, jp-MarkdownHeadingCollapsed or null, extra
# metadata]. Sources are the legacy cell text. ``md`` / ``code``
# apply the same end-whitespace normalization as notebooks 01 and 02.
_SLICES = json.loads(r"""
[
  [
    "markdown",
    "### 6.7. Recovering sign and phase: the Hadamard test\n",
    false,
    {}
  ],
  [
    "markdown",
    "#### 6.7.1. The problem: measurement only gives you probabilities\n\n`suzuki_trotter` evolves the prepared state unitarily, but measuring\nthe resulting circuit in the computational basis only ever yields\n**shot counts** - estimates of $|\\langle k|\\psi(t)\\rangle|^2$ for\neach basis state $|k\\rangle$. Taking a square root of a probability\nrecovers only the *magnitude* $|\\langle k|\\psi(t)\\rangle|$: both the\nsign and the phase are gone.\n\nThis matters physically. A coupled oscillator's displacement $y_i(t)$\nis a real, *signed* number - it swings positive and negative. A\nmagnitude-only readout can't tell the two apart: $y_i(t) = -0.5$ and\n$y_i(t) = +0.5$ produce the exact same measured probability\n$|y_i(t)|^2 = 0.25$, and therefore the exact same `abs(y0(t))` plot.\nThat's why the very first version of this notebook's plot honestly\nlabeled its output `abs(y0(t))`: the code never claimed to know a\nsign it had no way of measuring.\n",
    false,
    {}
  ],
  [
    "markdown",
    "#### 6.7.2. The fix: the Hadamard test\n\nThe standard technique for recovering a specific *complex* amplitude\n$\\langle k|\\psi(t)\\rangle$ - not just its magnitude - is the\n**Hadamard test**. The idea: add one extra (\"ancilla\") qubit, put it\nin superposition, use it to *conditionally* apply the evolution, and\nthen measure interference on the ancilla alone.\n\nThe Hadamard test for estimating $\\mathrm{Re}/\\mathrm{Im}$ of an amplitude is used as described in D. Aharonov, V. Jones, and Z. Landau, “A Polynomial Quantum Algorithm for Approximating the Jones Polynomial,” *Proc. 38th ACM Symp. on Theory of Computing (STOC)*, 2006, pp. 427–436 (arXiv:quant-ph/0511096).\n\nConcretely: with $\\hat V$ the \"prepare and evolve\" unitary (so\n$\\hat V|0\\rangle = |\\psi(t)\\rangle$) and $\\hat W$ the \"prepare basis\nstate $k$\" unitary (so $\\hat W|0\\rangle = |k\\rangle$), the circuit is:\n\n1. Start with the ancilla and the system both in $|0\\rangle$.\n2. Put the ancilla in superposition with a Hadamard gate.\n3. Apply $\\hat W^\\dagger \\hat V$ to the system, **controlled on the\n   ancilla being $|1\\rangle$**.\n4. Apply a second Hadamard gate to the ancilla.\n5. Measure the ancilla only.\n\nThe controlled step is what makes this work: when the ancilla is\n$|1\\rangle$, the system evolves; when it's $|0\\rangle$, it doesn't.\nThe second Hadamard turns that \"did it evolve or not\" information\ninto an interference pattern on the ancilla, and it turns out\n(derived in full below, for the curious) that\n\n$$\nP(\\text{anc}=0) - P(\\text{anc}=1) = \\operatorname{Re}\\langle k|\\psi(t)\\rangle.\n$$\n\nAdding an $S^\\dagger$ gate on the ancilla right before the second\nHadamard changes this to recover $\\operatorname{Im}\\langle\nk|\\psi(t)\\rangle$ instead. Run both variants for every basis state\n$k$ you care about, and you've reconstructed the full complex\namplitude - see the worked numeric example and rendered circuit\nbelow, then `decode_state_from_amplitudes` further down for how this\nnotebook turns those amplitudes into a signed trajectory.\n",
    false,
    {}
  ],
  [
    "code",
    "####################################################\n# Worked example: recover a known amplitude via the\n# Hadamard test\n####################################################\n\n\n# Worked example: recover a KNOWN real amplitude by hand, then verify\n# it against Classiq's simulator, before trusting the same machinery\n# on the real N=2 problem below.\n#\n# Take the single-qubit state |psi> = RY(-pi/3)|0>. RY's exact action\n# (Classiq's convention, verified against Classiq's own docs) is:\n#   RY(theta)|0> = cos(theta/2)|0> + sin(theta/2)|1>\n# so with theta = -pi/3:\n#   <0|psi> = cos(-pi/6) = cos(pi/6) = sqrt(3)/2 ~ 0.8660\n# a clean, exactly-known value - this is what we're trying to recover\n# using ONLY the Hadamard test's P(anc=0)-P(anc=1) measurement, as if\n# we didn't already know the answer.\n#\n# NOTE: this cell's `main` is a throwaway, self-contained example -\n# it gets fully overwritten by the real N=2 `main` defined a few\n# cells below, matching this notebook's existing pattern of\n# redefining `main` per use.\n\ntheta_example = -np.pi / 3\ntrue_amplitude = np.cos(theta_example / 2)\nprint(f\"True <0|psi> = cos(theta/2) = {true_amplitude:.4f}\")\n\n\n@qfunc\ndef main(ancilla: Output[QBit], q: Output[QBit]) -> None:\n    allocate(1, q)\n    allocate(1, ancilla)\n    H(ancilla)\n    control(ancilla == 1, lambda: RY(theta_example, q))\n    # W = identity here (k=0 is already |0>, so W^dagger V = V, no\n    # extra basis-state preparation/un-preparation needed).\n    H(ancilla)\n\n\nqmod_example = create_model(main)\nqmod_example = set_execution_preferences(\n    qmod_example,\n    ExecutionPreferences(\n        num_shots=8000,\n        backend_preferences=ClassiqBackendPreferences(\n            backend_name=\"simulator\"\n        ),\n    ),\n)\nqprog_example = synthesize(qmod_example)\nresult_example = execute(qprog_example).result()\ncounts_example = result_example[0].value.counts\ntotal_example = sum(counts_example.values())\np0_example = sum(\n    v for b, v in counts_example.items() if b[-1] == \"0\"\n) / total_example\np1_example = sum(\n    v for b, v in counts_example.items() if b[-1] == \"1\"\n) / total_example\n\nprint(f\"Measured counts: {counts_example}\")\nprint(f\"P(anc=0) = {p0_example:.4f}, P(anc=1) = {p1_example:.4f}\")\nprint(f\"P(anc=0) - P(anc=1) = {p0_example - p1_example:.4f}\")\nprint(f\"True <0|psi>        = {true_amplitude:.4f}\")\n",
    null,
    {}
  ],
  [
    "markdown",
    "#### 6.7.3. Seeing the circuit\n\nBefore running anything, the cell below draws the circuit by hand -\nit is small enough (2 qubits, 4-5 gates) to lay out directly, with\neach gate type color-coded and labeled:\n\n- **Hadamard** (blue): creates the ancilla superposition, then later\n  turns the \"did it evolve or not\" information into interference.\n- **Controlled unitary** (orange): the actual $\\hat V$ being probed -\n  here, $RY(\\theta)$ - fires only when the ancilla is $|1\\rangle$\n  (marked by the control dot).\n- **$S^\\dagger$** (green, imaginary-part variant only): an extra\n  phase shift on the ancilla that swaps which component of\n  $\\langle0|\\psi\\rangle$ the measurement recovers, real vs.\n  imaginary.\n- **Measurement** (grey): the ancilla is measured; the system qubit\n  is not.\n\nTracing the joint state through the real-part circuit's four stages\n(dropping normalization until the last row):\n\n| Stage | Joint state |\n|---|---|\n| Start | $\\lvert0\\rangle_{\\rm anc}\\lvert0\\rangle$ |\n| After 1st $H$ on ancilla | $\\big(\\lvert0\\rangle_{\\rm anc}+\\lvert1\\rangle_{\\rm anc}\\big)\\lvert0\\rangle$ |\n| After controlled-$RY(\\theta)$ | $\\lvert0\\rangle_{\\rm anc}\\lvert0\\rangle+\\lvert1\\rangle_{\\rm anc}\\lvert\\psi\\rangle$ |\n| After 2nd $H$ on ancilla | $\\lvert0\\rangle_{\\rm anc}\\big(\\lvert0\\rangle+\\lvert\\psi\\rangle\\big)+\\lvert1\\rangle_{\\rm anc}\\big(\\lvert0\\rangle-\\lvert\\psi\\rangle\\big)$ |\n| Measure ancilla | $P(0)=\\tfrac12+\\tfrac12\\langle0\\vert\\psi\\rangle$, $\\quad P(1)=\\tfrac12-\\tfrac12\\langle0\\vert\\psi\\rangle$ |\n\nThat last row is exactly $P(\\text{anc}{=}0)-P(\\text{anc}{=}1) =\n\\langle0\\vert\\psi\\rangle$ - the quantity this worked example verifies\nnumerically below. No basis-state-preparation gates are needed here\nsince $k=0$ needs no preparation from $\\lvert0\\rangle$, so $\\hat W$\nis just the identity and $\\hat V = RY(\\theta)$ directly. The\nimaginary-part variant (used later by `recover_imag=True` in the\ndriver loop) is identical except for the extra $S^\\dagger$ gate.\n\n`show(qprog_example)` (further below) renders the *actual\nsynthesized* circuit for this example, so you can compare Classiq's\ncompiled version against the hand-drawn diagram here.\n",
    false,
    {}
  ],
  [
    "code",
    "####################################################\n# Draw the Hadamard-test circuit (real and imaginary\n# part variants)\n#  - draw_hadamard_test_circuit(gates, title, ...)\n####################################################\n\n\n# Draw both Hadamard-test circuit variants by hand, colored and\n# labeled by gate role, so the circuit can be read before running\n# anything or opening Classiq's own renderer (see show(qprog_example)\n# further below for the actual synthesized circuit, for comparison).\n#\n# This notebook sets text.usetex=True (see the imports cell), so\n# every label below must be valid LaTeX - plain Unicode symbols like\n# theta/psi/dagger crash matplotlib's LaTeX backend with a cryptic\n# \"Unicode character not set up for use with LaTeX\" error.\n\n_GATE_COLORS = {\n    \"H\": \"#a8d5ff\",  # Hadamard: creates/undoes the ancilla superposition\n    \"V\": \"#ffd9a8\",  # the controlled unitary being probed (RY(theta))\n    \"S\": \"#c8f0c8\",  # S-dagger: selects Im part instead of Re\n    \"M\": \"#e8e8e8\",  # measurement\n}\n_GATE_LABELS = {\n    \"H\": r\"Hadamard (creates/undoes superposition)\",\n    \"V\": r\"Controlled unitary being probed (here: $RY(\\theta)$)\",\n    \"S\": r\"$S^\\dagger$ phase shift (selects Im part instead of Re)\",\n    \"M\": r\"Measurement\",\n}\n\n\ndef draw_hadamard_test_circuit(gates, title, wire_labels, legend_kinds):\n    \"\"\"Draw a small labeled circuit diagram from a simple gate list.\n\n    gates: list of tuples -\n      ('box', wire_index, x, label, kind) - a gate box\n      ('control', x, wire_from, wire_to)  - a control dot + link line\n      ('measure', wire_index, x)          - a measurement box\n    kind is a key into _GATE_COLORS/_GATE_LABELS ('H', 'V', 'S').\n    All label/title strings must be valid LaTeX (see note above).\n    \"\"\"\n    fig, ax = plt.subplots(figsize=(8.5, 2.8))\n    n_wires = len(wire_labels)\n    wire_y = {i: n_wires - 1 - i for i in range(n_wires)}\n    x_positions = [g[2] if g[0] != \"control\" else g[1] for g in gates]\n    x_min, x_max = 0, max(x_positions) + 1.5\n\n    for i, label in enumerate(wire_labels):\n        y = wire_y[i]\n        ax.plot([x_min, x_max], [y, y], color=\"black\", lw=1.2, zorder=1)\n        ax.text(\n            x_min - 0.3, y, rf\"{label}: $|0\\rangle$\",\n            ha=\"right\", va=\"center\", fontsize=11,\n        )\n\n    box_h = 0.5\n    for g in gates:\n        if g[0] == \"box\":\n            _, wire, x, label, kind = g\n            y = wire_y[wire]\n            w = 0.7 if len(label) <= 4 else 0.9\n            rect = plt.Rectangle(\n                (x - w / 2, y - box_h / 2), w, box_h,\n                facecolor=_GATE_COLORS[kind], edgecolor=\"black\", zorder=3,\n            )\n            ax.add_patch(rect)\n            ax.text(\n                x, y, label, ha=\"center\", va=\"center\",\n                fontsize=11, zorder=4,\n            )\n        elif g[0] == \"control\":\n            _, x, wire_ctrl, wire_target = g\n            y_ctrl, y_target = wire_y[wire_ctrl], wire_y[wire_target]\n            ax.plot(\n                [x, x], [y_ctrl, y_target], color=\"black\",\n                lw=1.2, zorder=2,\n            )\n            ax.add_patch(\n                plt.Circle((x, y_ctrl), 0.08, facecolor=\"black\", zorder=3)\n            )\n            ax.text(\n                x, y_ctrl + 0.28, \"control\", ha=\"center\", va=\"bottom\",\n                fontsize=8, style=\"italic\", color=\"#444444\",\n            )\n        elif g[0] == \"measure\":\n            _, wire, x = g\n            y = wire_y[wire]\n            w = 0.7\n            rect = plt.Rectangle(\n                (x - w / 2, y - box_h / 2), w, box_h,\n                facecolor=_GATE_COLORS[\"M\"], edgecolor=\"black\", zorder=3,\n            )\n            ax.add_patch(rect)\n            ax.plot(\n                [x - 0.15, x + 0.15], [y - 0.05, y - 0.05],\n                color=\"black\", lw=1,\n            )\n            ax.annotate(\n                \"\", xy=(x + 0.12, y + 0.15), xytext=(x - 0.1, y - 0.08),\n                arrowprops=dict(arrowstyle=\"->\", lw=1),\n            )\n\n    legend_handles = [\n        mpatches.Patch(\n            facecolor=_GATE_COLORS[k], edgecolor=\"black\",\n            label=_GATE_LABELS[k],\n        )\n        for k in legend_kinds\n    ]\n    ax.legend(\n        handles=legend_handles, loc=\"upper center\",\n        bbox_to_anchor=(0.5, -0.15),\n        ncol=1, fontsize=8.5, frameon=False,\n    )\n    ax.set_xlim(x_min - 1.3, x_max)\n    ax.set_ylim(-1.6, n_wires - 0.1)\n    ax.axis(\"off\")\n    ax.set_title(title, fontsize=12)\n    plt.tight_layout()\n    return fig\n\n\ngates_real = [\n    (\"box\", 0, 1, r\"$H$\", \"H\"),\n    (\"control\", 2, 0, 1),\n    (\"box\", 1, 2, r\"$RY(\\theta)$\", \"V\"),\n    (\"box\", 0, 3, r\"$H$\", \"H\"),\n    (\"measure\", 0, 4),\n]\ndraw_hadamard_test_circuit(\n    gates_real,\n    r\"Hadamard test (real part): \"\n    r\"$P(\\mathrm{anc}{=}0)-P(\\mathrm{anc}{=}1) = \"\n    r\"\\mathrm{Re}\\langle0|\\psi\\rangle$\",\n    wire_labels=(\"ancilla\", \"q\"),\n    legend_kinds=(\"H\", \"V\", \"M\"),\n)\nplt.show()\n\ngates_imag = [\n    (\"box\", 0, 1, r\"$H$\", \"H\"),\n    (\"control\", 2, 0, 1),\n    (\"box\", 1, 2, r\"$RY(\\theta)$\", \"V\"),\n    (\"box\", 0, 3, r\"$S^\\dagger$\", \"S\"),\n    (\"box\", 0, 4, r\"$H$\", \"H\"),\n    (\"measure\", 0, 5),\n]\ndraw_hadamard_test_circuit(\n    gates_imag,\n    r\"Hadamard test (imaginary part): \"\n    r\"$P(\\mathrm{anc}{=}0)-P(\\mathrm{anc}{=}1) = \"\n    r\"\\mathrm{Im}\\langle0|\\psi\\rangle$\",\n    wire_labels=(\"ancilla\", \"q\"),\n    legend_kinds=(\"H\", \"V\", \"S\", \"M\"),\n)\nplt.show()\n",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Render the actual synthesized worked-example\n# circuit\n####################################################\n\n\nshow(qprog_example)",
    null,
    {}
  ],
  [
    "markdown",
    "#### 6.7.4. For the curious: the full derivation\n\nIt is worth being precise about *why* the amplitude is complex at\nall, and about the exact interference argument behind\n$P(\\text{anc}=0)-P(\\text{anc}=1) = \\operatorname{Re}\\langle k|\\psi(t)\\rangle$.\n\nEven though $\\hat H_C$ here is a real, symmetric matrix and the\ninitial state $|\\psi(0)\\rangle$ is real, the time-evolution operator\n$e^{-i\\hat H_C t}$ is not real - for generic $t$,\n$|\\psi(t)\\rangle = e^{-i\\hat H_C t}|\\psi(0)\\rangle$ has a nonzero\nimaginary part in the computational basis, not merely an ambiguous\nsign. Recovering the physical (real) $y_i(t)$ therefore requires\nrecovering the full complex amplitude $\\langle k|\\psi(t)\\rangle$ for\neach relevant $k$, not just a single extra sign bit.\n\nTracking the circuit's statevector through each step:\n\n$$\n|0\\rangle_{\\text{anc}}|0\\rangle\n\\xrightarrow{H_{\\text{anc}}}\n\\frac{1}{\\sqrt2}\\left(|0\\rangle_{\\text{anc}} + |1\\rangle_{\\text{anc}}\\right)|0\\rangle\n\\xrightarrow{\\text{controlled-}(\\hat W^\\dagger \\hat V)}\n\\frac{1}{\\sqrt2}\\left(|0\\rangle_{\\text{anc}}|0\\rangle + |1\\rangle_{\\text{anc}} \\hat W^\\dagger\\hat V|0\\rangle\\right)\n\\xrightarrow{H_{\\text{anc}}}\n\\cdots\n$$\n\ngives, upon measuring the ancilla alone,\n$P(\\text{anc}=0) - P(\\text{anc}=1) = \\operatorname{Re}\\langle 0|\\hat W^\\dagger \\hat V|0\\rangle = \\operatorname{Re}\\langle k|\\psi(t)\\rangle$,\nmatching the worked example above (there, $\\hat W = I$ and\n$\\hat V = RY(\\theta)$, so $\\langle 0|\\hat W^\\dagger\\hat V|0\\rangle =\n\\langle 0|\\psi\\rangle$ directly).\n\n**A Classiq-specific implementation note:** `prepare_amplitudes` (used\nearlier in this notebook for the general-$N$ initial-state\npreparation) requires its output register to be freshly\nuninitialized, which is incompatible with being wrapped inside\n`control(...)` - Classiq raises `Variable 'state' should be\nuninitialized here` if you try. For this notebook's actual $N=2$\ncase, $|\\psi(0)\\rangle$ has exactly two nonzero real amplitudes,\n$\\pm 1/\\sqrt2$ on the first two basis states, which is exactly what a\nsingle controllable RY(-pi/2) gate on the lowest-order qubit\nprepares:\n$RY(-\\pi/2)|0\\rangle = \\frac{1}{\\sqrt2}(|0\\rangle - |1\\rangle)$. This\ncircuit was verified independently (outside Classiq, against a direct\nstatevector calculation in NumPy/SciPy) to reproduce every component\nof $\\langle k|\\psi(t)\\rangle$ to floating-point precision before being\nwritten here. It is specific to this notebook's two-nonzero-amplitude\ninitial state; a general $N$ or a general initial state would need a\ncontrollable multiplexed-rotation state preparation in place of the\nsingle `RY` gate - not implemented here.\n",
    false,
    {}
  ],
  [
    "markdown",
    "With the accuracy target from § 6.6.1 now available, this is the\nactual evolution circuit used by the Hadamard test below: it prepares\n$|\\psi(0)\\rangle$ and Trotterizes it forward to $|\\psi(t)\\rangle$\nusing `suzuki_trotter` with the derived `repetitions`.",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Hadamard-test circuit: state prep, evolution, main\n# qfunc\n#  - prepare_and_evolve_n2(state)\n#  - prepare_basis_state(state, k, n_qubits)\n#  - main(ancilla, state)\n####################################################\n\n\ndef prepare_and_evolve_n2(state: QArray) -> None:\n    \"\"\"Prepare |psi(0)> then Trotterize-evolve it to |psi(t)>.\n\n    N=2-specific: |psi(0)> = (|0> - |1>)/sqrt(2) on the lowest-order\n    qubit, tensored with |0> on the rest - exactly what a single\n    RY(-pi/2) gate on that qubit prepares (verified against\n    initial_state[0]=1/sqrt2, initial_state[1]=-1/sqrt2 above).\n    Deliberately avoids Classiq's prepare_amplitudes, which requires\n    an uninitialized target register and therefore cannot be wrapped\n    inside control(...) - see \"For the curious: the full derivation\"\n    below for why.\n    \"\"\"\n    RY(-np.pi / 2, state[0])\n    suzuki_trotter(\n        evaluated_hamiltonian_sparse,\n        evolution_coefficient=hadamard_test_t,\n        order=4,\n        repetitions=hadamard_test_repetitions,\n        qbv=state,\n    )\n\n\ndef prepare_basis_state(state: QArray, k: int, n_qubits: int) -> None:\n    \"\"\"Prepare the computational basis state |k> from |0...0>.\n\n    Applies X on every qubit position where k's binary representation\n    has a 1 bit, using the same lowest-qubit-first bit convention as\n    the rest of this notebook's state encoding.\n    \"\"\"\n    for position in range(n_qubits):\n        if (k >> position) & 1:\n            XGate(state[position])\n\n\n@qfunc\ndef main(ancilla: Output[QBit], state: Output[QArray]) -> None:\n    \"\"\"Hadamard-test circuit recovering Re<k|psi(t)> (imaginary part\n    uses the same circuit with an extra S-dagger on the ancilla, see\n    the driver-loop cell further down in Results and Figures).\n\n    hadamard_test_k, hadamard_test_t, hadamard_test_repetitions, and\n    hadamard_test_recover_imag are module-level globals set by that\n    driver loop before each create_model() call, matching this\n    notebook's existing pattern of redefining `main` per time point\n    (see the Hamiltonian Evaluation section above).\n    \"\"\"\n    allocate(size, state)\n    allocate(1, ancilla)\n    H(ancilla)\n    control(ancilla == 1, lambda: prepare_and_evolve_n2(state))\n    control(\n        ancilla == 1,\n        lambda: invert(\n            lambda: prepare_basis_state(state, hadamard_test_k, size)\n        ),\n    )\n    if hadamard_test_recover_imag:\n        SDG(ancilla)\n    H(ancilla)",
    null,
    {}
  ],
  [
    "markdown",
    "## 7. Results and Figures\n\nThe following cells generate visualization figures comparing quantum\nsimulation results with the analytical solution:\n\n- **Hadamard-test driver + decode + plot** (below): recovers the full\n  complex amplitude at every time point and decodes it into the\n  correctly **signed** `y0(t)`/`y1(t)` trajectory - this is the\n  physically meaningful result, and corresponds to the figure\n  `figures/hs_n_2_signed.png` if saved.\n\n- **Magnitude-only sweep + plot** (further below): the notebook's\n  original approach, which can only recover `abs(y0(t))`/`abs(y1(t))`\n  - included for comparison against the signed result above, and\n  corresponds to the figure `figures/hs_n_2.png` referenced in the\n  README.\n\n- **Analytical solution + plot** (further below): the independent,\n  purely classical-mechanics derivation of the same trajectory, used\n  throughout this notebook to verify the quantum results. Corresponds\n  to the figure `figures/ar_n_2.png` referenced in the README.\n\n**Note:** The figures are displayed using `plt.show()`. The figures in\nthe `figures/` directory are precomputed examples. To save figures\nprogrammatically, add `plt.savefig('figures/filename.png')` calls\nafter the plotting code. These plots require LaTeX for proper\nrendering of mathematical notation (see Software Requirements in the\nREADME).",
    false,
    {}
  ],
  [
    "markdown",
    "### 7.1. Running the Hadamard test: recovering the signed trajectory\n\nThe cell below runs the Hadamard-test circuit defined above for every\ncombination of basis state $k \\in \\{0, 1, 2, 3\\}$ (the four amplitudes\n`decode_state` actually needs - see its definition earlier in this\nnotebook: `vy` reads `amps[0:N]`, `y` reads `amps[N:2N]`, and index 4\nis unused padding), real/imaginary variant, and time point in\n`time_spans` (defined in the next section, reused here). All circuits\nrun on **Classiq's simulator** (`backend_name=\"simulator\"`), matching\nthe rest of this notebook - no real quantum hardware is used anywhere\nin this notebook.\n\n**Expect this cell to take roughly 27-40 minutes.** Each Hadamard-test\ncircuit costs about 10-15 seconds, dominated by Classiq's synthesis\nstep (not simulation itself, which is fast). With 4 basis states x 2\n(real, imaginary) x 20 time points = 160 circuits, that adds up. This\nis a direct, honest consequence of the Hadamard-test approach: it\nneeds one full extra circuit per amplitude component, unlike a\nstatevector simulator which could return every amplitude from a\nsingle run - but the whole point of this section is to demonstrate\nhow sign/phase recovery actually works on real measurement statistics\n(shot counts), which is what a real quantum computer gives you.\n\n**On the sign convention:** empirically, and confirmed against an\nindependent classical ODE solution (`scipy.integrate.solve_ivp` on\nthe same physical system - see the verification below), the physical,\nreal-valued trajectory corresponds to:\n\n$$\n\\dot y_i(t) = \\sqrt{2E}\\,\\operatorname{Re}\\langle i|\\psi(t)\\rangle,\n\\qquad\ny_i(t) = \\sqrt{2E}\\sqrt{M_i/K_{ii}}\\,\\operatorname{Im}\\langle N{+}i|\\psi(t)\\rangle.\n$$\n\nNote that $y_i(t)$ uses the **imaginary** part, not the real part -\nthis was not obvious in advance and was only confirmed by actually\ncomputing both a statevector-exact reference and an independent\nclassical-mechanics reference (solving the same coupled-oscillator\nODE directly) and checking which combination reproduces real,\ncorrectly-signed values. The underlying reason is structural: the\nencoding's $\\mathbf{B}$ block (see State Encoding above) couples the\n\"velocity\" ($k<N$) and \"position\" ($k \\geq N$) amplitude sectors\nthrough the Hamiltonian's off-diagonal structure in a way that\nintroduces a systematic relative $i$ phase between them under time\nevolution - both sectors individually being real at $t=0$ does not\nmean they stay aligned in phase for $t>0$.",
    false,
    {}
  ],
  [
    "code",
    "####################################################\n# Run the Hadamard test across all (t, basis state)\n# pairs\n#  - hadamard_test_amplitude(k, t, repetitions,\n#    num_shots)\n#  - checkpointed to hadamard_test_checkpoint.json\n#    - safe to interrupt/resume\n####################################################\n\n\ndef hadamard_test_amplitude(k, t, repetitions, num_shots=4000):\n    \"\"\"Recover the complex amplitude <k|psi(t)> via two Hadamard-test runs.\n\n    Runs the `main` qfunc defined above twice - once with\n    hadamard_test_recover_imag=False (recovers Re<k|psi(t)>) and once\n    with it True (recovers Im<k|psi(t)>) - each on Classiq's\n    simulator, and combines the two shot-statistics estimates\n    P(ancilla=0) - P(ancilla=1) into a single complex number.\n\n    The ancilla is the RIGHTMOST bit of each measured bitstring - this\n    convention was determined empirically by testing both orderings\n    against a known true value (an independent NumPy/SciPy statevector\n    calculation) and keeping the one that matched.\n    \"\"\"\n    global hadamard_test_k, hadamard_test_t, hadamard_test_repetitions\n    global hadamard_test_recover_imag\n    hadamard_test_k = k\n    hadamard_test_t = t\n    hadamard_test_repetitions = repetitions\n\n    parts = {}\n    for recover_imag in (False, True):\n        hadamard_test_recover_imag = recover_imag\n\n        qmod = create_model(main)\n        qmod = set_execution_preferences(\n            qmod,\n            ExecutionPreferences(\n                num_shots=num_shots,\n                backend_preferences=ClassiqBackendPreferences(\n                    backend_name=\"simulator\"\n                ),\n                job_name=f\"hadamard-test k={k} t={t} imag={recover_imag}\",\n            ),\n        )\n        qprog = synthesize(qmod)\n        result = execute(qprog).result()\n        counts = result[0].value.counts\n        total = sum(counts.values())\n        p0 = sum(v for bits, v in counts.items() if bits[-1] == \"0\") / total\n        p1 = sum(v for bits, v in counts.items() if bits[-1] == \"1\") / total\n        parts[\"im\" if recover_imag else \"re\"] = p0 - p1\n\n    return parts[\"re\"] + 1j * parts[\"im\"]\n\n\n# Recover the complex amplitude for every (time point, basis state) pair\n# needed by decode_state_from_amplitudes below. This reuses time_spans\n# from the next section's cell - defined here first since the driver\n# loop needs it; the magnitude-only loop later reuses the same array.\nspecific_points = [\n    0.744077, 1.471546, 2.272299, 3.048756, 3.849321, 4.658484,\n    5.410031, 6.188469, 6.912118, 7.637458, 8.40996, 9.156412,\n    9.965685, 10.762932,\n]\ninitial_linspace = np.linspace(0.1, 11, 20)\nfor point in specific_points:\n    closest_index = np.argmin(np.abs(initial_linspace - point))\n    initial_linspace[closest_index] = point\ntime_spans = np.sort(initial_linspace)\n\n# Each of the 2*N*len(time_spans) Hadamard-test circuits requires its own\n# Classiq synthesize()+execute() cloud round-trip (empirically ~15-35s each),\n# so the full sweep takes on the order of 27-40 minutes. To make that\n# runtime observable and resilient (a killed kernel or transient network\n# blip should not throw away completed work), results are checkpointed to\n# disk after every time point and reloaded here if a matching checkpoint\n# from a previous run already exists.\namplitude_checkpoint_path = \"hadamard_test_checkpoint.json\"\n\n\ndef _load_amplitude_checkpoint(expected_time_spans):\n    try:\n        with open(amplitude_checkpoint_path) as f:\n            data = json.load(f)\n    except (FileNotFoundError, json.JSONDecodeError):\n        return []\n    if data.get(\"time_spans\") != [float(t) for t in expected_time_spans]:\n        return []  # stale checkpoint from a different time grid - ignore it\n    return [\n        {int(k): complex(re, im) for k, (re, im) in row.items()}\n        for row in data[\"amplitude_results\"]\n    ]\n\n\ndef _save_amplitude_checkpoint(results, expected_time_spans):\n    with open(amplitude_checkpoint_path, \"w\") as f:\n        json.dump(\n            {\n                \"time_spans\": [float(t) for t in expected_time_spans],\n                \"amplitude_results\": [\n                    {str(k): [v.real, v.imag] for k, v in row.items()}\n                    for row in results\n                ],\n            },\n            f,\n        )\n\n\namplitude_results = _load_amplitude_checkpoint(time_spans)\nif amplitude_results:\n    print(\n        f\"Resuming from checkpoint: \"\n        f\"{len(amplitude_results)}/{len(time_spans)} \"\n        \"time points already computed.\"\n    )\n\n# Each call to hadamard_test_amplitude runs 2 actual Classiq circuits\n# (recover_imag=False then True) - the circuit count below reflects real\n# synthesize()+execute() round-trips, not (time point, basis state) pairs.\n_circuits_per_amplitude = 2\n_total_circuits = len(time_spans) * 2 * N * _circuits_per_amplitude\n_done_circuits = len(amplitude_results) * 2 * N * _circuits_per_amplitude\n_sweep_t0 = time.time()\n\nfor t in time_spans[len(amplitude_results):]:\n    amps = {}\n    # Repetitions scale with t to hold a fixed accuracy target across\n    # the whole sweep - see required_trotter_repetitions() above. A\n    # single fixed value (this cell previously used 4 for every t) is\n    # accurate at small t but genuinely wrong at large t: verified\n    # against the real Classiq backend, fixed repetitions=4 at\n    # t=10.76 gives L1 probability error ~0.46 against the exact\n    # statevector reference, vs ~0.0006 with the formula's r=48.\n    _reps_this_t = required_trotter_repetitions(t, target_error=0.05)\n    for k in range(2 * N):\n        _circuit_t0 = time.time()\n        amps[k] = hadamard_test_amplitude(\n            k, t, repetitions=_reps_this_t\n        )\n        _done_circuits += _circuits_per_amplitude\n        print(\n            f\"  t={t:.4f} k={k}: amplitude={amps[k]:.4f} | \"\n            f\"circuit {_done_circuits}/{_total_circuits} \"\n            f\"({time.time() - _circuit_t0:.1f}s, \"\n            f\"total elapsed {time.time() - _sweep_t0:.1f}s)\"\n        )\n    amplitude_results.append(amps)\n    _save_amplitude_checkpoint(amplitude_results, time_spans)\n    print(\n        f\"  -> checkpoint saved: {len(amplitude_results)}\"\n        f\"/{len(time_spans)} time points done\"\n    )",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Decode complex amplitudes into signed y(t),\n# dy/dt(t)\n#  - decode_state_from_amplitudes(amplitudes, N, M,\n#    K, E, values)\n####################################################\n\n\ndef decode_state_from_amplitudes(amplitudes, N, M, K, E, values):\n    \"\"\"Complex-amplitude analogue of decode_state (defined earlier in\n    this notebook), producing correctly signed, real y(t) and dy/dt(t)\n    instead of decode_state's magnitude-only |y(t)|.\n\n    Args:\n        amplitudes: dict mapping basis-state index k (0..2N-1) to the\n            complex amplitude <k|psi(t)>, as produced by\n            hadamard_test_amplitude above.\n        N, M, K, E: same meaning as in decode_state.\n        values: substitution dict for the symbolic mass/spring-constant\n            symbols in M, K (same dict used elsewhere in this notebook).\n\n    Returns:\n        (y, vy): both length-N real numpy arrays.\n\n    Note on the Re/Im split (see the markdown above the driver-loop\n    cell for the full explanation and independent verification against\n    both a statevector-exact reference and a direct classical ODE\n    solution): dy_i/dt comes from the REAL part of amplitude i, while\n    y_i comes from the IMAGINARY part of amplitude N+i - the two\n    \"velocity\" and \"position\" amplitude sectors pick up a relative i\n    phase from the Hamiltonian's structure under time evolution, even\n    though both sectors are purely real at t=0.\n    \"\"\"\n    vy = np.sqrt(2 * E) * np.array([amplitudes[i].real for i in range(N)])\n    y = np.sqrt(2 * E) * np.array([\n        np.sqrt(float(M[i].subs(values)) / float(K[i][0].subs(values)))\n        * amplitudes[N + i].imag\n        for i in range(N)\n    ])\n    return y, vy",
    null,
    {}
  ],
  [
    "markdown",
    "### 7.2. Signed simulation results (Hadamard-test recovery)\n\nThe plot below uses `decode_state_from_amplitudes` and the\n`amplitude_results` computed by the driver-loop cell above to show\nthe correctly signed $y_0(t)$, $y_1(t)$ - in contrast to the\nmagnitude-only $|y_0(t)|$, $|y_1(t)|$ plot in the next section, which\nuses the notebook's original `decode_state` and is kept for\ncomparison.",
    false,
    {}
  ],
  [
    "code",
    "####################################################\n# Plot the signed trajectory from Hadamard-test\n# amplitudes\n####################################################\n\n\n# Decode the signed trajectory from the Hadamard-test amplitudes\nE = 1.0\ny0_signed, y1_signed, v0_signed, v1_signed = [], [], [], []\nfor amps in amplitude_results:\n    y, vy = decode_state_from_amplitudes(amps, N, M, K, E, values)\n    y0_signed.append(y[0])\n    y1_signed.append(y[1])\n    v0_signed.append(vy[0])\n    v1_signed.append(vy[1])\n\nplt.figure(figsize=(10, 6))\nplt.plot(\n    time_spans, y0_signed, label='y0(t) (signed)',\n    linestyle='dotted', marker='o',\n)\nplt.plot(\n    time_spans, y1_signed, label='y1(t) (signed)',\n    linestyle='dotted', marker='x',\n)\nfor i in range(len(time_spans)):\n    plt.annotate(f'({time_spans[i]:.2f}, {y0_signed[i]:.2f})',\n                 (time_spans[i], y0_signed[i]), textcoords=\"offset points\",\n                 xytext=(0, 10), ha='center', fontsize=8)\nplt.margins(y=0.1)\nplt.margins(x=0.1)\nplt.xlabel('Time')\nplt.ylabel('Generalized Coordinates y (signed)')\nplt.legend()\nplt.title(\n    'Coupled Harmonic Oscillators - Signed Hamiltonian Simulation Result'\n)\nplt.grid(True)\nplt.show()",
    null,
    {}
  ],
  [
    "markdown",
    "### 7.3. Magnitude-Only Simulation Results\n\nThe cells below run the notebook's original approach: evolve the\nstate and read out `abs(y0(t))`/`abs(y1(t))` directly from shot\ncounts, with no sign or phase recovery. Included for direct\ncomparison against the signed result above.",
    false,
    {}
  ],
  [
    "code",
    "####################################################\n# Original magnitude-only Hamiltonian simulation\n# sweep\n#  - runs suzuki_trotter directly (no sign/phase\n#    recovery)\n#  - checkpointed to magnitude_loop_checkpoint.json\n#    - safe to interrupt/resume\n####################################################\n\n\n# Define the specific points to include\n# This is for verification purposes\n# root1 : 1.471546\n# root2 : 3.048756\n# root3 : 4.658484\n# root4 : 6.188469\n# root5 : 7.637458\n# root6 : 9.156412\n# root7 : 10.762932\n# critical point1 : (0.744077, 0.47477241025113104)\n# critical point2 : (2.272299, -0.5619497627546465)\n# critical point3 : (3.849321, 0.5936190812451946)\n# critical point4 : (5.410031, -0.5204723230705156)\n# critical point5 : (6.912118, 0.4584502489725713)\n# critical point6 : (8.40996, -0.5114210303285416)\n# critical point7 : (9.965685, 0.5903624428416214)\nspecific_points = [\n    0.744077, 1.471546, 2.272299, 3.048756, 3.849321, 4.658484,\n    5.410031, 6.188469, 6.912118, 7.637458, 8.40996, 9.156412,\n    9.965685, 10.762932,\n]\n# Generate the initial linspace\ninitial_linspace = np.linspace(0.1, 11, 20)\n# Replace the closest points in the linspace with the specific points\nfor point in specific_points:\n    closest_index = np.argmin(np.abs(initial_linspace - point))\n    initial_linspace[closest_index] = point\n# Sort the array to maintain order\ntime_spans = np.sort(initial_linspace)\n\n# Each time point below needs its own Classiq synthesize()+execute()\n# cloud round-trip (empirically ~10-60s each depending on load), so the\n# full 20-point sweep can take 5-15+ minutes. Same checkpointing pattern\n# as the Hadamard-test driver loop above: only the measurement counts\n# (a plain dict, JSON-serializable) are checkpointed to disk after every\n# time point and reloaded on a matching time grid, so a killed kernel or\n# transient network blip doesn't discard completed work. The full\n# ExecutionDetails result objects (`results`) are NOT checkpointed - only\n# result[0].value.counts is actually used downstream (printed here, and\n# nothing else in this notebook reads `results` again), so counts alone\n# are sufficient to resume from.\nmagnitude_checkpoint_path = \"magnitude_loop_checkpoint.json\"\n\n\ndef _load_magnitude_checkpoint(expected_time_spans):\n    try:\n        with open(magnitude_checkpoint_path) as f:\n            data = json.load(f)\n    except (FileNotFoundError, json.JSONDecodeError):\n        return []\n    if data.get(\"time_spans\") != [float(t) for t in expected_time_spans]:\n        return []  # stale checkpoint from a different time grid - ignore it\n    return data[\"counts_by_t\"]\n\n\ndef _save_magnitude_checkpoint(counts_by_t, expected_time_spans):\n    with open(magnitude_checkpoint_path, \"w\") as f:\n        json.dump(\n            {\n                \"time_spans\": [float(t) for t in expected_time_spans],\n                \"counts_by_t\": counts_by_t,\n            },\n            f,\n        )\n\n\ncounts_by_t = _load_magnitude_checkpoint(time_spans)\nif counts_by_t:\n    print(\n        f\"Resuming from checkpoint: {len(counts_by_t)}/{len(time_spans)} \"\n        \"time points already computed.\"\n    )\n    for t, counts in zip(time_spans, counts_by_t):\n        print(f\"  Result for evolution_coefficient {t}: {counts}\")\n\nnum_shots = 10000\n_magnitude_sweep_t0 = time.time()\nfor t in time_spans[len(counts_by_t):]:\n    _t0 = time.time()\n    # Repetitions scale with t to hold a fixed accuracy target - see\n    # required_trotter_repetitions() in the Hamiltonian Evaluation\n    # section above. The old repetitions=2*i (i = loop index) was\n    # arbitrary and, at large t, insufficient: verified against the\n    # real Classiq backend, fixed repetitions=4 at t=10.76 gives L1\n    # probability error ~0.46 against the exact statevector reference.\n    _reps_this_t = required_trotter_repetitions(t, target_error=0.05)\n\n    @qfunc\n    def main(state: Output[QArray]) -> None:\n        prepare_amplitudes(\n            amplitudes=initial_state.tolist(),\n            bound=0.01,\n            out=state)\n        suzuki_trotter(\n            evaluated_hamiltonian_sparse,\n            evolution_coefficient=t,\n            order=4,\n            repetitions=_reps_this_t,\n            qbv=state)\n\n    # Create the model\n    qmod = create_model(main)\n    qmod = set_preferences(qmod,\n                           preferences = Preferences(\n                               custom_hardware_settings =\n                               CustomHardwareSettings(basis_gates=[\"cx\", \"u\"]))\n                          )\n    qmod = set_execution_preferences(qmod,\n                                     ExecutionPreferences(\n                                         num_shots=num_shots,\n                                         job_name=f\"n-2 - {t} seconds\"\n                                     )\n                                   )\n\n    # Synthesize the model into a quantum program\n    qprog = synthesize(qmod)\n\n    # Execute the quantum program\n    result = execute(qprog).result()\n    counts_by_t.append(result[0].value.counts)\n    _save_magnitude_checkpoint(counts_by_t, time_spans)\n\n    # Process the result as needed\n    print(\n        f\"  Result for evolution_coefficient {t}: {result[0].value.counts} \"\n        f\"({time.time() - _t0:.1f}s, total elapsed \"\n        f\"{time.time() - _magnitude_sweep_t0:.1f}s)\"\n    )\n\n# dump info on the circuit. If the sweep was fully satisfied by the\n# checkpoint (nothing new executed this run), qmod/qprog/t from the loop\n# above are undefined - rebuild the LAST time point's model so this\n# diagnostic tail still works on a fully-resumed run.\nif \"qprog\" not in dir():\n    t = time_spans[-1]\n    _reps_this_t = required_trotter_repetitions(t, target_error=0.05)\n    @qfunc\n    def main(state: Output[QArray]) -> None:\n        prepare_amplitudes(\n            amplitudes=initial_state.tolist(),\n            bound=0.01,\n            out=state)\n        suzuki_trotter(\n            evaluated_hamiltonian_sparse,\n            evolution_coefficient=t,\n            order=4,\n            repetitions=_reps_this_t,\n            qbv=state)\n    qmod = create_model(main)\n    qmod = set_preferences(qmod,\n                           preferences = Preferences(\n                               custom_hardware_settings =\n                               CustomHardwareSettings(basis_gates=[\"cx\", \"u\"]))\n                          )\n    qprog = synthesize(qmod)\n\n# QuantumProgram.from_qprog() no longer exists in the current SDK -\n# synthesize() already returns a QuantumProgram directly. Accessing\n# qprog.transpiled_circuit.count_ops/.depth directly is ALSO\n# deprecated in favor of get_transpiled_circuit_metrics() (same\n# depth/count_ops fields, just via a dedicated accessor function).\ncircuit_metrics = get_transpiled_circuit_metrics(qprog)\ncx_count = circuit_metrics.count_ops.get('cx', 0)\nprint_depth_as_table(circuit_metrics.depth, cx_count)\n\nwrite_qmod(qmod, f\"N-2-dt-{t}\")\nshow(qprog)",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Plot the magnitude-only quantum simulation results\n####################################################\n\n\n# Generate Hamiltonian simulation results plot\n# This cell creates a plot comparing quantum simulation results\n# for y0(t) and y1(t)\n# The plot shows the evolution of generalized coordinates over time\n# To save: add plt.savefig('figures/hs_n_2.png') before plt.show()\n\n# Define time spans and results\n# counts_by_t already holds result[0].value.counts per time point\n# (see the checkpointed loop above) - no extra unpacking needed.\nstates = counts_by_t\n\n# Initialize lists for y and v values\ny0, y1, v0, v1 = [], [], [], []\n\n# Process results\nE = 1.0\nfor result in states:\n    y, vy = decode_state(result, N, M, K, E)\n    y0.append(y[0].subs(values))\n    y1.append(y[1].subs(values))\n    v0.append(vy[0])\n    v1.append(vy[1])\n\n# Plot results\nplt.figure(figsize=(10, 6))\nplt.plot(time_spans, y0, label='abs(y0(t))', linestyle='dotted', marker='o')\nplt.plot(time_spans, y1, label='abs(y1(t))', linestyle='dotted', marker='x')\n# Annotate each point with its coordinates\nfor i in range(len(time_spans)):\n    plt.annotate(f'({time_spans[i]:.2f}, {y0[i]:.2f})',\n                 (time_spans[i], y0[i]), textcoords=\"offset points\",\n                 xytext=(0,10), ha='center', fontsize=8)\n# Increase axes margin\nplt.margins(y=0.1)\nplt.margins(x=0.1)\nplt.xlabel('Time')\nplt.ylabel('Generalized Coordinates y')\nplt.legend()\nplt.title('Coupled Harmonic Oscillators - Hamiltonian Simulation Result')\nplt.grid(True)\nplt.show()",
    null,
    {
      "scrolled": true
    }
  ],
  [
    "markdown",
    "### 7.4. Analytical Solution",
    false,
    {}
  ],
  [
    "markdown",
    "Following is the general solution for $y_0(t)$ and $y_1(t)$ to compare with the results of Hamiltonian simulation.",
    null,
    {}
  ],
  [
    "markdown",
    "<div style=\"border: 2px solid orange; padding: 10px;\">\n    \nWhen an initial condition is created for the system, the system is reverted into one specific _normal mode_ at that moment and the resulting motion would be periodic if all ratios $\\omega_{\\alpha}/\\omega_{\\beta}$ are rational numbers.\n\n</div>",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Functions to prepare analytical solutions\n#  - prepare_analytical_solution_symbols(n)\n#  - prepare_amps_sys_eq(n, t, omega, AMPS, Y, A)\n#  - find_normal_modes(eqns, omega, AMPS, values)\n####################################################\n\n\n# Prepare symbols for analytical solutions for y\ndef prepare_analytical_solution_symbols(n):\n    \"\"\"Return all symbols required for deriving analytical results.\"\"\"\n    # Define symbols\n    t, omega = symbols('t omega', real=True)\n    AMPS = symbols(f'A0:{n}', real=True)\n    Y = [Function(f'y{i}')(t) for i in range(n)]\n    for i, symbol in enumerate(AMPS, start=0):\n        exec(f'A{i} = symbol')\n    # Amplitude symbols\n    phi = [symbols(f'phi{k}', real=True) for k in range(n)]\n    delta = [symbols(f'delta{k}', real=True) for k in range(n)]\n    # Return symbols\n    return t, omega, AMPS, Y, phi, delta\n\n\n# Prepare system of equations for amplitudes\ndef prepare_amps_sys_eq(n, t, omega, AMPS, Y, A):\n    \"\"\"Return the full system of equations of motion.\"\"\"\n    # Define the vector y\n    y = Matrix(Y)\n    # Define differential equations separately\n    eqns = []\n    for i in range(n):\n        eqn = Eq(\n            y[i].diff(t, t) / exp(j * omega * t),\n            (-A * y)[i] / exp(j * omega * t),\n        )\n        for k in range(n):\n            eqn = eqn.subs({y[k].diff(t, t): -omega**2 * y[k]})\n            eqn = eqn.subs({y[k]: AMPS[k] * exp(j * omega * t)})\n            # Simplify the equations\n        eqns.append(simplify(eqn))\n    # Return system of equations for y amplitudes\n    return eqns\n\n\n# Find eigenfrequencies and eigenvectors of the Omega matrix\ndef find_normal_modes(eqns, omega, AMPS, values):\n    \"\"\"Return a dictionary of eigenfrequencies and their\n    corresponding eigenvectors.\n    \"\"\"\n    UPSILON = Matrix([\n        [(eq.lhs - eq.rhs).coeff(AMPS[j]) for j in range(len(eqns))]\n        for eq in eqns\n    ]).subs(values)\n    normal_modes = {}\n    omega2_list = solve(UPSILON.det(), omega**2)\n    for omega2 in omega2_list:\n        OMEGA = (\n            UPSILON + (omega**2) * eye(UPSILON.shape[0])\n        ).subs({omega**2: omega2})\n        for eigenvalue, multiplicity, eigenvector in OMEGA.eigenvects():\n            if math.isclose(eigenvalue, omega2, rel_tol=1e-9):\n                normal_modes[eigenvalue] = eigenvector\n    return normal_modes\n\n\n# Find amplitudes on the basis of initial conditions\ndef find_c_alphas(normal_modes, phi, delta, initial_condition):\n    \"\"\"Return the full amplitudes.\"\"\"\n    omega2s = list(normal_modes.keys())\n    n = len(omega2s)\n    #\n    A_vec = {\n        i: [\n            normal_modes[omega2s[alpha]][0][i]\n            * delta[alpha] * exp(j * phi[alpha])\n            for alpha in range(n)\n        ]\n        for i in range(n)\n    }\n    V_vec = {\n        i: [\n            normal_modes[omega2s[alpha]][0][i] * j\n            * sqrt(omega2s[alpha]) * delta[alpha]\n            * exp(j * phi[alpha])\n            for alpha in range(n)\n        ]\n        for i in range(n)\n    }\n    A0 = [sum(A_vec[i]) for i in range(n)]\n    V0 = [sum(V_vec[i]) for i in range(n)]\n    #\n    eqns = [\n        Eq(initial_condition[i][l], A0[i] if l == 0 else V0[i])\n        for i in range(n)\n        for l in range(2)\n    ]\n    variables = [var for i in range(n) for var in (delta[i], phi[i])]\n    #\n    numerical_equations = [\n        lambdify(variables, eq.lhs - eq.rhs, 'numpy') for eq in eqns\n    ]\n    initial_guess = [1, np.pi / 2] * n\n    #\n    solution = fsolve(\n        lambda vars: [f(*vars).real for f in numerical_equations],\n        initial_guess,\n    )\n    return {variables[i]: solution[i] for i in range(len(solution))}\n\n\n# Define a function to find roots in a given interval\ndef find_roots_in_interval(f, interval, num_points=100):\n    x_vals = np.linspace(interval[0], interval[1], num_points)\n    roots = []\n    for x0 in x_vals:\n        root = fsolve(f, x0)\n        if interval[0] <= root <= interval[1]:\n            roots.append(root[0])\n    # Remove duplicates and sort\n    roots = np.unique(np.round(roots, decimals=6))\n    return roots",
    null,
    {}
  ],
  [
    "markdown",
    "Find the characteristic frequencies $\\omega_1$ and $\\omega_2$ and the corresponding eigenvectors :",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Analytical solution: normal modes, characteristic\n# freqs\n####################################################\n\n\n# Define the number of superposition terms\nn = 2\n\n# Define matrices B and A\nB = Matrix(B)\nA = B * B.H\n\n# Find characteristic frequencies\nt, omega, AMPS, Y, phi, delta = prepare_analytical_solution_symbols(n)\neqns = prepare_amps_sys_eq(n, t, omega, AMPS, Y, A)\nnormal_modes = find_normal_modes(eqns, omega, AMPS, values)\nfor i in range(n):\n    display(Markdown(f\"**Normal Mode {i+1} :**\"))\n    display(Markdown(rf\"$\\omega^2_{i}$ = {list(normal_modes.keys())[i]}\"))\n    display(list(normal_modes.values())[i][0])",
    null,
    {}
  ],
  [
    "markdown",
    "### 7.5. Analytical Solution Plot\n\nThe following cell generates the analytical solution plot for comparison with\nthe quantum simulation results. This plot shows the exact theoretical\nbehavior of the coupled harmonic oscillator system.",
    false,
    {}
  ],
  [
    "markdown",
    "Obtain $r_{\\alpha}\\exp(i\\phi_{\\alpha})$'s for the initial condition $y_0(0) = y_1(0) = 0$, $\\dot{y}_0(0) = 1$, and $\\dot{y}_1(0) = -1$ :",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Solve for integration constants from initial\n# condition\n####################################################\n\n\ninitial_condition = [\n    [0.0, 1.0],\n    [0.0, -1.0]\n]\nsol = find_c_alphas(normal_modes, phi, delta, initial_condition)",
    null,
    {}
  ],
  [
    "code",
    "####################################################\n# Plot the analytical solution for comparison\n####################################################\n\n\n# Generate analytical solution plot\n# This cell creates a plot of the analytical solution for\n# comparison\n# with the quantum simulation results\n# To save: add plt.savefig('figures/ar_n_2.png') before plt.show()\n\n# Time array\nt = np.linspace(0, 20, 1000)\n# Define the symbolic variable\nts = symbols('t')\n\nyc, yc_np, vc, vc_np = [], [], [], []\nfor i in range(n):\n    y_sym = sum(\n        list(normal_modes.values())[k][0][i] * delta[k]\n        * cos(sqrt(list(normal_modes.keys())[k]) * ts + phi[k])\n        for k in range(n)\n    ).subs(sol)\n    dy_dt = diff(y_sym, ts)\n    # Convert the symbolic expression to a numerical function\n    y_func = lambdify(ts, y_sym, 'numpy')\n    v_func = lambdify(ts, dy_dt, 'numpy')\n    yc_np.append(y_func)\n    vc_np.append(v_func)\n    yc.append(abs(y_func(t)))\n    vc.append(abs(v_func(t)))\n\n# Find the roots in the interval [0, 20]\ninterval = (0, 11)\nroots = find_roots_in_interval(yc_np[0], interval)\ncriticalpoints = find_roots_in_interval(vc_np[0], interval)\nprint(f\"Roots in the interval {interval}: \")\nfor i in range(len(roots)):\n    print(f'# root{i+1} : {roots[i]}')\nprint(f\"Critical points in the interval {interval}: \")\nen = 0\nfor c in criticalpoints:\n    en += 1\n    print(f\"# critical point{en} : ({c}, {yc_np[0](c)})\")\n\n# Plot the function\nplt.figure(figsize=(10, 6))\nfor i in range(len(yc)):\n    plt.plot(t, yc[i], label=fr'$\\left| y_{i}(t) \\right|$')\nplt.xlabel(r'Time ( $t$ )')\nplt.ylabel(r'Generalized Coordinates ( $y$ )')\nplt.title('Analytical Results')\nplt.legend()\nplt.grid(True)\nplt.show()",
    null,
    {}
  ],
  [
    "markdown",
    "## 8. Summary\n\nThis notebook demonstrated how to simulate the dynamics of coupled\nclassical harmonic oscillators using quantum Hamiltonian simulation.\nKey takeaways include:\n\n- Classical oscillator dynamics can be encoded in quantum states\n  using amplitude encoding, following Babbush, Berry, Kothari,\n  Somma, and Wiebe, *\"Exponential Quantum Speedup in Simulating\n  Coupled Classical Oscillators\"*, Phys. Rev. X 13, 041041 (2023)\n- The Hamiltonian for the system can be decomposed into Pauli terms,\n  making it suitable for quantum simulation\n- Suzuki-Trotter decomposition allows us to approximate time\n  evolution using a sequence of quantum gates, with the number of\n  repetitions derived from a rigorous, published error bound rather\n  than guessed\n- Quantum simulation results compare well with analytical solutions,\n  validating the approach\n\n**On the \"exponential speedup\" claim:** the cited paper's proven\nexponential speedup applies specifically to computing a single\n*global* observable (their example: the kinetic energy of one\noscillator at a given time) via oracle query complexity - not to\nreconstructing the full trajectory $y_i(t)$ for every oscillator\n$i$, which is what this notebook's Hadamard-test driver loop\n(Section 7) actually does. Extracting every individual amplitude\nthis way costs one Hadamard-test circuit per basis state per time\npoint - linear in the number of oscillators, not exponentially\ncheaper than a classical simulation of the same system. The\nexponential advantage is real, but it belongs to a different task\n(a single collective read-out) than the one this notebook\ndemonstrates (full state reconstruction) - conflating the two would\noverstate what this notebook itself achieves.\n\n## 9. Further Reading\n\n- [Exponential Quantum Speedup in Simulating Coupled Classical\n  Oscillators](https://journals.aps.org/prx/abstract/10.1103/PhysRevX.13.041041)\n  ([arXiv:2303.13012](https://arxiv.org/abs/2303.13012)) - see\n  especially the kinetic-energy-estimation application, which is\n  where the proven exponential speedup actually applies\n- [Theory of Trotter Error with Commutator Scaling](https://arxiv.org/abs/1912.08854) -\n  the rigorous Trotter-repetitions error bounds used in Section 6.6\n- [Suzuki-Trotter decomposition](https://arxiv.org/abs/math-ph/0506007v1)\n- Related notebooks: [Quantum Walk - path\n  graph](../quantum_walk/)\n",
    false,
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
    cells.append(md("# Hadamard test and signed trajectory"))
    cells.append(md(INTRO))
    for kind, source, collapsed, extra in _SLICES:
        cells.append(_cell(kind, source, collapsed, extra))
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
