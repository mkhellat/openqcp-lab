# Hamiltonian Simulation of Coupled Classical Oscillators

A quantum algorithm that delivers the dynamics of a 1-dimensional
system of $N$ coupled classical oscillators through Hamiltonian
simulation over time.

Start at `00_series_guide.ipynb`. That notebook is the Contents hub:
prerequisites, learning objectives, and clickable reading paths.
`build_00_series_guide.py` is the source of truth for the hub;
rebuild it by running the generator. `_nbutil.py` holds the roster
and the prev/Contents/next line. Notebooks 01, 02, 03, 04, 05,
and 06 use that line.
`build_01_algorithm_and_encoding.py` is the source of truth for
`01_algorithm_and_encoding.ipynb`; rebuild it by running that
generator. `build_02_pauli_decomposition_and_trotter.py` is the source of
truth for `02_pauli_decomposition_and_trotter.ipynb`; rebuild it
by running that generator.
`build_03_n2_classiq_pipeline.py` is the source of truth for
`03_n2_classiq_pipeline.ipynb`; rebuild it by running that
generator. `build_04_hadamard_test_and_signed_trajectory.py` is the source of
truth for `04_hadamard_test_and_signed_trajectory.ipynb`; rebuild
it by running that generator.
`build_05_arbitrary_n_paulikit_trotterkit.py` is the source of
truth for `05_arbitrary_n_paulikit_trotterkit.ipynb`; rebuild
it by running that generator.
`build_06_bridge_manifolds_and_product_formulas.py` is the source
of truth for `06_bridge_manifolds_and_product_formulas.ipynb`;
rebuild it by running that generator. The hub itself has no
navigation bar.


# Series

Notebooks 01, 02, 03, 04, 05, and 06 are extracted. Notebook
06 points at the manifolds series and at the product-formula
sections already written in this series; it does not restate
them. The two long notebooks below are still the original
files: present, not redirects, and not stubs. Notebook 05 is
the series copy of the arbitrary-$N$ lab. That legacy file is
unchanged.

| ID | Notebook | Arc |
|----|----------|-----|
| 00 | `00_series_guide.ipynb` | Contents, prerequisites, reading paths |
| 01 | `01_algorithm_and_encoding.ipynb` | Extracted. $N=2$ sections 1–3: algorithm and amplitude encoding |
| 02 | `02_pauli_decomposition_and_trotter.ipynb` | Extracted. $N=2$ sections 4–5: Pauli terms and Suzuki–Trotter |
| 03 | `03_n2_classiq_pipeline.ipynb` | Extracted. $N=2$ section 6 through 6.6, including the repetition bound (Classiq) |
| 04 | `04_hadamard_test_and_signed_trajectory.ipynb` | Extracted. $N=2$ sections 6.7–7 and the section 8 summary: Hadamard test and signed trajectory (Classiq) |
| 05 | `05_arbitrary_n_paulikit_trotterkit.ipynb` | Extracted. Arbitrary $N$ with paulikit and trotterkit (no Classiq): checked Pauli decomposition, coefficient-only Trotter bound, evolution, readout, Hadamard test |
| 06 | `06_bridge_manifolds_and_product_formulas.ipynb` | Extracted. Thin bridge to the manifolds series (exponential map, Lie–Trotter, notebook 07) and to the product-formula sections already in notebooks 02, 03, and 05 |

Reading paths, as linked trails in the hub:

1. **Theory.** 00 → 01 → 02
2. **N=2 labs.** 00 → 03 → 04
3. **Full $N=2$ trail.** 00 → 01 → 02 → 03 → 04
4. **Scale-up.** 00 → 05
5. **Bridge.** 00 → 06

Notebooks 03 and 04 keep the Classiq SDK path (Classiq's simulator
only). Notebook 05 keeps paulikit for the Hamiltonian and the Pauli
decomposition, and trotterkit for the statevector evolution and the
Hadamard test. Notebook 05 assumes the language of $N=2$ sections
1–5; the Classiq path stays in 03 and 04.

Legacy files, until the extracts replace them:

- `N_coupled_harmonic_oscillators_1_D_N_2.ipynb`
- `N_coupled_harmonic_oscillators_1_D_arbitrary_N.ipynb`


# Background

The dynamics of a 1-dimensional classical system of $N$ coupled
harmonic oscillators could be described in terms of _eigenfrequencies_
and _normal modes_.

To improve the time complexity of the required computations, a quantum
algorithm has been devised in [Exponential Quantum Speedup in
Simulating Coupled Classical
Oscillators](https://journals.aps.org/prx/abstract/10.1103/PhysRevX.13.041041)
([arXiv:2303.13012](https://arxiv.org/abs/2303.13012)). The quantum
algorithm relies on an amplitude encoding of the systems dynamical
variables in a normalized quantum state $| \psi(t) \rangle$. 
Consequently, finding a proper Hamiltonian, the behavior of the system
at time $\Delta t$ would be given by evolving $| \psi(t_0) \rangle$ to
$| \psi(t_0 + \Delta t) \rangle$.

**On the exponential speedup:** the cited paper's proven exponential
speedup applies specifically to computing a single *global* observable
(their example: one oscillator's kinetic energy at a given time) via
oracle query complexity - not to reconstructing the full trajectory
$y_i(t)$ for every oscillator $i$. The $N=2$ notebook's Hadamard-test
driver loop (used to recover the correctly signed trajectory, not just
its magnitude) does the latter: one circuit per basis state per time
point, linear in the number of oscillators, not exponentially cheaper
than a classical simulation of the same system. The exponential
advantage is real, but it belongs to a different task (a single
collective readout) than full-state reconstruction, which is what that
notebook demonstrates. The arbitrary-$N$ companion reconstructs
trajectories as well; the same distinction applies there.


# Implementation

Our strategy for Hamiltonian simulation would be to decompose the
Hamiltonian operator into Pauli terms of integral qubit size and to
evolve the decomposed Hamiltonian using the generalized [_Suzuki-Trotter
decomposition_](https://arxiv.org/abs/math-ph/0506007v1). The number of
Trotter repetitions is derived from a rigorous, published error bound
(rather than an arbitrary fixed value) - see [_Theory of Trotter Error
with Commutator
Scaling_](https://arxiv.org/abs/1912.08854), Childs, Su, Tran, Wiebe,
Zhu, Phys. Rev. X 11, 011020 (2021), applied both as a general-purpose
2nd-order bound and, where the Hamiltonian's terms can be split into
three internally-commuting groups, a tighter 4th-order-specific bound
matching the order-4 formula the $N=2$ notebook actually uses.

Measuring the evolved state's amplitude only recovers its *magnitude*
$|\langle k|\psi(t)\rangle|$, losing sign and phase - so a magnitude-only
readout can only ever plot $|y_i(t)|$, not the true signed trajectory.
The $N=2$ notebook additionally implements a Hadamard-test circuit to
recover the full complex amplitude and reconstruct the correctly signed
$y_i(t)$, verified against both an independent statevector calculation
and a direct classical-ODE solution of the same physical system. The
Hadamard test for estimating $\operatorname{Re}/\operatorname{Im}$ of
an amplitude is used as described in Aharonov, Jones, and Landau, “A
Polynomial Quantum Algorithm for Approximating the Jones Polynomial,”
STOC 2006 (arXiv:quant-ph/0511096).

The $N=2$ notebook performs that Pauli decomposition symbolically
(SymPy), which is fine for small $N$ but does not scale past roughly
$N=4$ in practice.

## Scaling to arbitrary $N$ (default $N=30$)

`05_arbitrary_n_paulikit_trotterkit.ipynb` is the series extract
(rebuilt by `build_05_arbitrary_n_paulikit_trotterkit.py`).
`N_coupled_harmonic_oscillators_1_D_arbitrary_N.ipynb` remains the
legacy companion to the $N=2$ notebook, unchanged, and takes the
same pipeline to any number of oscillators $N\ge2$. $N$ is set in
one parameter cell near the top
(`N = 30` by default, which is what CI runs; the cell is tagged
`parameters`, so papermill can set it too), and every other cell
derives from it. The pipeline:

- the Hamiltonian is built and Pauli-decomposed with
  [`paulikit`](https://pypi.org/project/paulikit/) (Fast
  Walsh-Hadamard Transform, $O(n\cdot4^n)$ for $n$ qubits), and every
  coefficient is checked by direct projection plus a Parseval
  completeness check;
- the Trotter-repetition count comes from a coefficient-only upper
  bound on the same Childs et al. 2nd-order bound that counts only the
  term pairs that anticommute - no per-term SVDs, and (at $N=30$)
  15,493 steps to $t \approx 10.76$ instead of the closed form's
  22,058;
- the evolution runs on the repository's `trotterkit` statevector
  simulator (matrix-free, native C backend by default, with a
  progress tracker on long runs) instead of Classiq;
- the trajectories are decoded from the evolved state and checked
  against the classical solution (at $N=30$: largest position error
  about $2\times10^{-7}$ over the whole window; total momentum,
  conserved for the free-ended chain, drifts by about
  $1.5\times10^{-7}$);
- signs and phases come from our own Hadamard test, also without
  Classiq: the controlled evolution on $n+1$ qubits ($n$ system
  qubits plus an ancilla; 10 at $N=30$) is checked against
  the uncontrolled one, measurement is emulated with shot noise (the
  error falls as $1/\sqrt{\text{shots}}$), and the exact circuit size is
  counted from our own gate list (400,128 CNOTs per controlled Trotter
  step at $N=30$).

Cost grows quickly with $N$ (qubits, Pauli terms and Trotter steps
all grow). Before any long cell, a cost-preview cell (§4.1) times a
few evolution steps at the chosen $N$ and prints the qubit counts, the
number of Pauli terms, the Trotter steps of the trajectory, and the
estimated run time of the remaining cells. If that estimate exceeds
about 15 minutes the notebook stops with an error saying how long it
would take; set `ALLOW_LONG_RUN = True` in the parameter cell to run
it anyway. At the default $N=30$ a full run takes about 3 to 4
minutes on a laptop, most of it the trajectory evolution.


# Software Requirements

The following Python packages are required to run these notebooks:

- `numpy`
- `scipy`
- `sympy`
- `matplotlib`
- `classiq` ($N=2$ notebook)
- `paulikit` (arbitrary-$N$ notebook)
- `trotterkit` (arbitrary-$N$ notebook), built from `tools/trotterkit`

**Note:** The `math` and `enum` modules are part of Python's standard
library and do not require installation. The other packages except
`trotterkit` are in the top-level `requirements.txt`; `trotterkit` is
built into the environment by `./bootstrap` or `make install` (or on
its own with `make tools`, which needs a C compiler). Run `make tools`
again after pulling changes under `tools/trotterkit`. If you have set
up the environment as described in the main README, no additional
installation is needed.

Apart from the above Python modules, since we have used `r''` formatting
strings for the legends and labels of the plots, you need to have a
working LaTeX installation as well as the `cm-super` package.


# Results

Our simulation results for $N=2$ with the physical parameters
$\{ m_0 = 1.0, m_1 = 2.0 \}$ , 
$k_{00} = 1.0$, 
$k_{01} = 2.0$, 
$k_{11} = 3.0$, 
and the initial condition
$\{ \dot{y}_0(0) = 1.0, \dot{y}_1(0) = -1.0, y_0(0) = 0.0, y_1(0) = 0.0 \}$ is as follows :

![Hamiltonian simulation for n=2](./figures/hs_n_2.png)

which compares quite well with the analytical results :

![Hamiltonian simulation for n=2](./figures/ar_n_2.png)

The plot above uses the notebook's original, magnitude-only readout
($|y_i(t)|$ - sign and phase are lost by measurement alone). The
notebook also implements a Hadamard-test-based readout that recovers
the correctly **signed** trajectory (see "Implementation" above and
Section 7 of the notebook), which shows real sign oscillation instead
of only positive cusps at each zero-crossing.

## Reproducing Results

To reproduce these figures, run the notebook
`N_coupled_harmonic_oscillators_1_D_N_2.ipynb` end to end (Section
numbers below refer to the notebook's own numbered headings, not fixed
cell indices, which shift as the notebook is edited):

- **Section 7.2** ("Signed simulation results"): generates the signed
  trajectory plot via the Hadamard-test driver loop (checkpointed to
  `hadamard_test_checkpoint.json` - safe to interrupt and resume; the
  full sweep takes on the order of 30-45 minutes due to the number of
  Classiq cloud synthesize/execute round-trips required)
- **Section 7.3** ("Magnitude-Only Simulation Results"): generates the
  original magnitude-only plot (`hs_n_2.png`), checkpointed to
  `magnitude_loop_checkpoint.json`
- **Section 7.4-7.5** ("Analytical Solution", "Analytical Solution
  Plot"): generates the analytical solution plot (`ar_n_2.png`)

By default, the plots are displayed using `plt.show()`. To save them to
the `figures/` directory, add `plt.savefig('figures/filename.png')` calls
before `plt.show()` in the respective cells.

**Note:** The figures in the `figures/` directory are precomputed examples
for reference. Running the notebook will generate new plots based on the
current execution results. All Classiq circuit execution in this
notebook runs on Classiq's **simulator** backend only - no real quantum
hardware is used anywhere.


# Contributors

- Mohammadreza Khellat: [send email](mailto:mkhellat@gmail.com?subject=Regarding%20Coupled%20Harmonic%20Oscillators%20Simulation)
- Omid Abbasi: [send email](mailto:o.abbasi1982@gmail.com?subject=Regarding%20Coupled%20Harmonic%20Oscillators%20Simulation)



# GNU GPL v3+

Copyright (C) 2024 Mohammadreza Khellat GNU GPL v3+

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 3, or (at your option)
any later version.

This program is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 59 Temple Place - Suite 330, Boston, MA 02111-1307,
USA.

See also https://www.gnu.org/licenses/gpl.html
