# Truncated Majorana Shutter — Archival Verification Suite (`v1.3.0`)

Companion computational archive for *"A Truncated Majorana Shutter"* (Ali Vahedi, Department of Physics, Kharazmi University; extended version of `arXiv:2608.30723`).

- **Zenodo Archival DOI (`v1.3.0`):** `10.5281/zenodo.24905946`
- **Initial snapshot (`v1.0.0`):** `10.5281/zenodo.24865835`
- **Zenodo Concept DOI (all versions):** `10.5281/zenodo.24865834`
- **License:** MIT (`LICENSE` at repository root and in `code/`)

> **Scope note:** These ten unit-test suites verify exact algebraic, operator, ODE, and discrete-time lattice identities within the idealized multiplication and finite-band models analyzed in the paper. They establish mathematical consistency within those models rather than microscopic device realism.

## Quick Start

```bash
cd code
pip install -r requirements.txt
python3 reproduce_majorana_shutter.py
python3 audit_spectral_flow.py
```

## Ten Archival Unit-Test Suites (`reproduce_majorana_shutter.py`)

1. **Test 1 (independent RK4 ODE):** Integrates a smooth Gaussian mass barrier $m(x)$ and verifies $S = R[\operatorname{gd}(g)]$ (contrasted with singular point splitting $2\arctan(g/2)$).
2. **Test 2:** Mellin spectral normalization consistency across mean, pair variance, bulk overlap exponent, and partner entropy.
3. **Test 3:** Random-matrix Bogoliubov CAR and odd-sector identity $\Delta N_q = 1 - 2\langle p\rangle_\xi$.
4. **Test 4 (independent lattice):** Finite-lattice verification of $F_{q,R} = 1 - \frac{1}{3}s^2$ and $\operatorname{Cov}(N_R,N_L)/\langle N_R\rangle = \cos^2(\Delta\theta/2)$.
5. **Test 5:** Scale-invariant channel-resolved Pauli depletion ($\Delta N_R < 0$, $\Delta N_L \ge 0$).
6. **Test 6 (independent lattice):** Fixed-$\delta t$ Nyquist-seam doubling ($2s^2/\pi^2$) and exact removal under smooth UV passband filtering ($s^2/\pi^2$).
7. **Test 7 (independent lattice):** Spectral-flow finite-difference audit comparing site-centred edges (locking onto $2\beta^2$) against half-site edges (drifting toward the two-sector near-zero crossover).
8. **Test 8 (independent lattice):** $O(M\log M)$ canonical antiperiodic lattice check of Pauli depletion at $N=65536$ ($\Delta N_q = -0.2757$ at $\Delta\theta=2.5, w=3$; $\Delta N_q = -0.4265$ at $\Delta\theta=\pi, w=3$).
9. **Test 9 (exact Fock + lattice):** Verifies Theorem 7.1 ($\langle 0_b|\ee^{\ii\xi Q_R/e}|0_b\rangle = (\cos\xi)^{N_R}$, $\kappa_4(Q_R) = e^4[3\operatorname{Var}(N_R)-2\langle N_R\rangle]$, and $\operatorname{Cov}(Q_R^2,Q_L^2) = e^4\operatorname{Cov}(N_R,N_L)$) to $<10^{-15}$ in 16D Jordan--Wigner Fock space and on finite antiperiodic lattices.

10. **Test 10 (independent real-space tight-binding Hamiltonian, McMillan–Frederiksen–Giedke framework, `arXiv:2609.07820`):** Reproduces the $n=400$ truncated-Lorentzian leviton benchmark ($N_e=1.0003$, $\Delta N_e=0.0229$, top eigenvalue $0.9999$) and verifies real-space Pauli depletion on an $n=1600$ open-boundary dispersive two-Majorana tight-binding chain ($\Delta N_q=-0.0880$, $\Delta N_1=-0.0970$, $\Delta N_2=+0.0090$ at $\Delta\theta=\pi$; $\Delta N_1=-0.0808$ at $\Delta\theta=2.5$).
