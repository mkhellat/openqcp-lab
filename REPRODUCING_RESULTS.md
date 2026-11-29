# Reproducing Results

This guide explains how to reproduce the main figures and results from the
notebooks in this repository.

## Prerequisites

Before reproducing results, ensure you have:

1. Set up the Python environment as described in the main `README.md`
2. Installed all required dependencies from `requirements.txt` and
   built the repository's tools (`make install` does both; `./bootstrap`
   does it for a new environment)
3. For notebooks that generate figures with LaTeX rendering, ensure you have
   a working LaTeX installation and the `cm-super` package

## Notebooks with Generated Figures

### Coupled Harmonic Oscillators

**Notebook:** `tutorials/coupled_harmonic_oscillators/04_hadamard_test_and_signed_trajectory.ipynb`

The older filename
`N_coupled_harmonic_oscillators_1_D_N_2.ipynb` redirects to
`00_series_guide.ipynb`. The signed trajectory, the magnitude-only
plot, and the analytical comparison are notebook 04 (sections 7.2,
7.3, and 7.4–7.5).

**Generated Figures:**
- `figures/hs_n_2.png` - Hamiltonian simulation results (notebook 04, section 7.3)
- `figures/ar_n_2.png` - Analytical solution comparison (notebook 04, sections 7.4–7.5)

**To Reproduce:**
1. Navigate to the `tutorials/coupled_harmonic_oscillators/` directory
2. Run `04_hadamard_test_and_signed_trajectory.ipynb`
3. The plots will be displayed using `plt.show()`
4. To save figures, add `plt.savefig('figures/filename.png')` before
   `plt.show()` in the respective cells

**Note:** The figures in the `figures/` directory are precomputed examples.
Running the notebook will generate new plots based on current execution
results, which may differ slightly due to quantum measurement statistics.

**Expected Runtime:** The notebook performs multiple quantum simulations
over different time spans, so execution time depends on the number of shots
and time points. Expect several minutes for full execution.

**Companion notebook:** `05_arbitrary_n_paulikit_trotterkit.ipynb`
takes the same pipeline to any $N\ge2$ (default $N=30$ in its
parameter cell). `N_coupled_harmonic_oscillators_1_D_arbitrary_N.ipynb`
redirects to the series guide. The lab uses `paulikit` and the
repository's `trotterkit` statevector simulator, with no Classiq: Pauli
decomposition, Trotter bound, evolution, trajectory readout (§7) and
its own Hadamard test (§8). `trotterkit` is built into the environment
by `./bootstrap` or `make install`; after pulling changes under
`tools/trotterkit`, run `make tools` again. At the default $N=30$ a
full run takes about 3 to 4 minutes on a laptop, most of it the
trajectory evolution in §7 (about 160 s; it shows a progress line
with an ETA). Larger $N$ costs more: a cost-preview cell (§4.1) times
a few steps at the chosen $N$, prints the estimated run time, and
stops above about 15 minutes unless `ALLOW_LONG_RUN = True` is set in
the parameter cell.

## Notebooks with Generated Quantum Model Files

Several notebooks generate `.qmod` (quantum model) files:

### Coupled Harmonic Oscillators
- **Files:** `N-2-dt-*.qmod` and `N-2-dt-*.qprog` (where `*` is the time step)
- **Location:** `tutorials/coupled_harmonic_oscillators/` directory
- **Generated in:** Cell containing `write_qmod(qmod, f"N-2-dt-{t}")`

### Quantum Fourier Transform
- **File:** `qft-expvalue.qmod`
- **Location:** `tutorials/quantum_fourier_transform_abelian/` directory
- **Generated in:** Cell containing `write_qmod(create_model(main), "qft-expvalue")`

### Non-Unitary Quantum Computing (LCU)
- **File:** `lcu-2x2.qmod`
- **Location:** `tutorials/nonunitary_quantum_computing/` directory
- **Generated in:** Cell containing `write_qmod(quantum_model, "lcu-2x2")`

**Note:** These `.qmod` files are generated when the corresponding cells are
executed. They are not required for the notebooks to run, but they allow you
to save and reuse quantum circuit models.

## Execution Order

The notebooks are designed to be independent and can be run in any order.
However, if you want to follow a logical learning progression:

1. **Quantum Fourier Transform** (`tutorials/quantum_fourier_transform_abelian/`) -
   Fundamental concepts
2. **Quantum Walk** (`tutorials/quantum_walk/`) - Graph-based algorithms
3. **Non-Unitary Quantum Computing** (`tutorials/nonunitary_quantum_computing/`) -
   Advanced techniques
4. **Minimize Expectation Value** (`tutorials/minimize_expectation_value/`) -
   Optimization basics
5. **Quantum Variational Algorithms** (`tutorials/quantum_variational_algorithms/`) -
   VQE and QUBO
6. **Coupled Harmonic Oscillators** (`tutorials/coupled_harmonic_oscillators/`) -
   Hamiltonian simulation

## Troubleshooting

### Figures Not Rendering Properly

If mathematical notation in plots appears incorrectly:

1. Ensure LaTeX is installed: `which latex` or `which pdflatex`
2. Install `cm-super` package for your LaTeX distribution
3. Check that `plt.rcParams['text.usetex'] = True` is set in the notebook

### Quantum Model Files Not Generated

If `.qmod` files are not created:

1. Ensure you have write permissions in the notebook's directory
2. Check that the `write_qmod` cell executed without errors
3. Verify Classiq authentication is configured (if required)

### Execution Errors

If notebooks fail to execute:

1. Verify all dependencies are installed and the tools are built:
   `make install`, then `make test-import`
2. Check that you're using Python 3.12 (classiq has no wheels for newer
   versions yet)
3. Ensure you're running from the correct working directory
4. For Classiq notebooks, verify API authentication is set up

## Additional Notes

- Some notebooks may produce slightly different results on each run due to
  quantum measurement randomness. This is expected behavior.
- Execution times vary significantly depending on:
  - Number of quantum shots
  - Complexity of the quantum circuit
  - Whether quantum hardware or simulators are used
- For best reproducibility, consider setting random seeds where available
  (e.g., `np.random.seed()` for classical randomness, `random_seed` parameter
  for quantum execution)
