# openqcp-lab

A quantum-computing research and engineering lab with two tracks:
[educational tutorials](#tutorials) (Jupyter notebooks teaching
quantum algorithms) and [tools](#tools) (independent, installable
software — including original algorithmic and performance-engineering
work — developed in this project). Tools are sometimes motivated by a
tutorial's scaling needs and sometimes not; either way they're
developed, tested, and versioned as real software in their own right,
not as tutorial support material.

## Environment Setup

We recommend setting up a dedicated Python environment before running
the notebooks. The project includes a `requirements.txt` file that
specifies all necessary dependencies.

**Note:** `classiq` does not yet publish wheels for Python 3.13+, so
the environment must use Python 3.12. Setting up a plain `venv` with
whatever `python3` your system resolves to may not satisfy this if
your system's default Python is newer.

### Using `./bootstrap` (recommended)

The provided `bootstrap` script provisions a Python 3.12 interpreter
(via [uv](https://docs.astral.sh/uv/) by default, with automatic
fallback to pyenv or building from source) and creates `venv/` with
all dependencies installed and the repository's tools that the
tutorials use (`tools/trotterkit`) built into it:

```bash
./bootstrap
```

Run `./bootstrap --help` for provisioning options (`--with-python=uv|pyenv|source`).

### Using `Makefile` targets

Equivalently, if you have `make` installed:

```bash
make env
```

This runs `./bootstrap` under the hood. See `make help` for other
targets, including `make test` for running the test suite.

To refresh an existing environment, for example after pulling or when
a notebook reports a missing package:

```bash
make install   # requirements.txt, then the tools
make tools     # only the tools; run it after pulling changes under tools/
```

`make test` checks that the tools import, so a missing or broken build
shows up there before any notebook runs.

### Manual setup

If you already have a Python 3.12 interpreter available, you can set
up the environment yourself:

```bash
python3.12 -m venv venv
. venv/bin/activate  # On Windows: venv\\Scripts\\activate
pip install --upgrade pip
pip install -r requirements.txt
make tools     # builds tools/trotterkit into the venv (needs a C compiler)
```

## Run

After setting up the environment, start a Jupyter notebook server:

```bash
jupyter notebook
```

or if you have migrated to JupyterLab:

```bash
jupyter lab
```

From the web portal, Jupyter notebooks could be opened and executed.
In newer versions of Jupyter server, it is possible to open an
`.ipynb` file in `NbClassic`, `JupyterLab` or `Notebook`.

Most Jupyter notebooks contain python codes and hence Jupyter would
use the preinstalled `Python 3 (pykernel)` kernel to execute codes
within them. However, in case a notebook requires running codes in
other languages such as `Julia`, `R`, `SageMath`, `C`, and ..., it is
possible to install the [relevant
kernel](https://github.com/jupyter/jupyter/wiki/Jupyter-kernels) or
even to [make
kernels](https://jupyter-client.readthedocs.io/en/stable/kernels.html)
on need basis. Having the required kernel, one could then switch to
that kernel from the corresponding Jupyter web-portal. Also, to run
different types of codes within a single notebook, one could take
advantage of _magic_.

**Note:** If you have installed the dependencies from `requirements.txt`
and built the tools (`make install` does both), the notebooks should
run without requiring additional package installations. Each notebook's README also documents its specific
software requirements for reference.

For information on reproducing figures and results from the notebooks,
see [REPRODUCING_RESULTS.md](REPRODUCING_RESULTS.md).

Good luck and have fun using these tutorials!

## Tutorials

All tutorial notebooks live under [`tutorials/`](tutorials).

- [( 00 ) - Quantum Fourier Transform - Abelian groups case](tutorials/quantum_fourier_transform_abelian)  
  Learn the mathematical foundations of QFT over finite Abelian groups
  and its applications in phase estimation and Hadamard test.

- [( 01 ) - Quantum Machine Learning - minimize expectation value](tutorials/minimize_expectation_value)  
  Optimize variational quantum circuits using gradient descent to minimize
  expectation values of quantum observables.

- [( 02 ) - Discrete-Time Quantum Walk - path graph](tutorials/quantum_walk)  
  Implement quantum walk operators on graphs using coin and shift operators
  for a path graph with 16 nodes.

- [( 03 ) - Non-Unitary Quantum Computing - lcu](tutorials/nonunitary_quantum_computing)  
  Represent and manipulate non-unitary operations using Linear Combination
  of Unitaries (LCU) decomposition.

- [( 04 ) - Quantum Optimization - qubo and vqe](tutorials/quantum_variational_algorithms)  
  Solve Quadratic Unconstrained Binary Optimization (QUBO) problems using
  Variational Quantum Eigensolvers (VQE).

- [( 05 ) - Quantum Simulation - coupled harmonic oscillators](tutorials/coupled_harmonic_oscillators)  
  Simulate the dynamics of coupled classical harmonic oscillators using
  quantum Hamiltonian simulation with exponential speedup. Start at
  `00_series_guide.ipynb`. The older filenames
  `N_coupled_harmonic_oscillators_1_D_N_2.ipynb` and
  `N_coupled_harmonic_oscillators_1_D_arbitrary_N.ipynb` redirect
  there.

- [Foundations - Smooth manifolds, Lie groups, and the exponential map](tutorials/manifolds_lie_groups_quantum)  
  Series `00_series_guide.ipynb` through `07_bridge_product_formulas.ipynb`:
  charts and $C^\infty$ transitions, Lie algebras, and the matrix
  exponential, with Tier A/B/C applications (Bloch sphere through
  PQC off-ramp). Tier‑C is geometry-depth for Calabi–Yau, $G_2$,
  twistors ($\mathbb{CP}^{3}$ incidence), and elliptic / lattice
  tori. Foundations for the geometry of states, transformations, and
  parameters across the lab; notebook 07 bridges to product formulas in
  module ( 05 ). The old single-notebook filename redirects to the
  series guide.

- [Foundations - Twistor theory (geometry and Penrose transform)](tutorials/twistor_theory)  
  Graduate off-ramp from manifolds §C3: 2‑spinor coordinates, reality
  conditions for real Minkowski space, and a Penrose-transform sketch
  for massless fields (amplitudes / integrable systems stay maps).

- [Foundations - Special holonomy (Calabi–Yau and $G_2$)](tutorials/special_holonomy)  
  Graduate off-ramp from manifolds §C1–C2: holonomy as a DG tool,
  Calabi–Yau ($c_1=0$, Yau, $\mathrm{SU}(m)$), and $G_2$ via a parallel
  3-form ($\mathrm{Spin}(7)$ stays a map).

- [Foundations - Simplicial complexes and combinatorial manifolds](tutorials/simplicial_manifolds)  
  Graduate off-ramp from the smooth atlas in the manifolds series.
  Mother notebook `00_series_guide.ipynb`: when a finite simplicial
  $k$-complex is a combinatorial manifold, for $k = 1, \ldots, 5$.

- [Foundations - Quantum information and information theory](tutorials/quantum_information_theory)  
  Shannon and von Neumann entropies, relative entropy, channels,
  fidelity and trace distance, with a bridge toward code-based PQC
  (HQC named as destination). Complements the manifolds series;
  continues in the PQC / cryptology module for NIST and OQS.

- [Foundations - Post-quantum cryptography and cryptology](tutorials/post_quantum_cryptography)  
  NIST PQC portfolio (ML-KEM, ML-DSA, SLH-DSA; HQC as second KEM),
  KEM/signature interfaces and sizes, soft-gated Open Quantum Safe
  labs, and a hybrid TLS dig (RFC 10024 groups + ClientHello share
  sizes; soft-gated `oqs-provider` checks). Consumes the QI coding
  bridge and manifolds Tier‑C §C4 geometric invitation (lattices /
  ECC; not the twistor §C3).

## Tools

Standalone, installable Python packages, kept separate from the
tutorial notebooks since they're independently versioned software
rather than lesson material. Each originates and evolves on its own
terms — some start from a tutorial's practical need, others don't —
but none of them are tutorial support code; they're developed, tested,
and (where applicable) benchmarked as software in their own right.

- [`paulikit`](tools/paulikit) — an original, independently-derived
  Fast Walsh-Hadamard Transform algorithm for Pauli decomposition of
  Hermitian and non-Hermitian operators, with a Cython/C++ native
  kernel (oneTBB-parallelized) and a `meson-python` build matching
  NumPy/SciPy's own model; its results are cross-checked against
  PennyLane's `qml.pauli_decompose` in its tests. Originated from
  module ( 05 )'s Hamiltonian-simulation tutorial hitting its
  symbolic decomposition's practical scaling limit (~N=4), but has
  since grown well past being tutorial-support code.
  It is now maintained as a standalone package,
  [paulikit on PyPI](https://pypi.org/project/paulikit/), which the
  tutorials install (`requirements.txt`); `tools/paulikit` is the
  original research copy, kept with the corrected coupled-oscillator
  Hamiltonian as version `0.1.0+hamiltonianfix`.
- [`trotterkit`](tools/trotterkit) — product-formula (Trotter-Suzuki)
  evolution of Pauli-sum Hamiltonians: per-term (as a circuit runs)
  and grouped exact exponentials of XOR-offset slices. In
  development: Python reference plus C, C++ and Rust backends that
  agree to the bit; C is the default, chosen from a measured
  comparison of the three.

## Contributing

Development happens on GitHub,
https://github.com/mkhellat/openqcp-lab: open pull requests and
issues there. https://codeberg.org/mkhellat/openqcp-lab mirrors
`main`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## GNU GPL v3+

Copyright (C) 2023 Mohammadreza Khellat GNU GPL v3+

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
