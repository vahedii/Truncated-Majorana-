# Truncated Majorana Shutter — Archival Verification Suite (`v1.2.0`)

Companion computational archive for *"A Truncated Majorana Shutter: Channel-Resolved Statistics, Topological Vacuum Orthogonality, and Pauli-Blocked Quasiparticle Depletion"* (Ali Vahedi, Department of Physics, Kharazmi University; extended version of `arXiv:2608.30723`).

- **Zenodo Archival DOI (`v1.2.0`):** `10.5281/zenodo.24869191`
- **Zenodo Archival DOI (`v1.0.0`):** `10.5281/zenodo.24865835`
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
8. **Test 8 (time-lattice regularization of the kernel):** $O(M\log M)$ canonical antiperiodic lattice check of Pauli depletion at $N=65536$ ($\Delta N_q = -0.2757$ at $\Delta\theta=2.5, w=3$; $\Delta N_q = -0.4265$ at $\Delta\theta=\pi, w=3$).
9. **Test 9 (exact Fock + lattice):** Verifies Theorem 7.1 ($\langle 0_b|\ee^{\ii\xi Q_R/e}|0_b\rangle = (\cos\xi)^{N_R}$, $\kappa_4(Q_R) = e^4[3\operatorname{Var}(N_R)-2\langle N_R\rangle]$, and $\operatorname{Cov}(Q_R^2,Q_L^2) = e^4\operatorname{Cov}(N_R,N_L)$) to $<10^{-15}$ in 16D Jordan--Wigner Fock space and on finite antiperiodic lattices.
10. **Test 10 (independent real-space tight-binding ring, `tb_majorana_ring.py`):** Critical Majorana chain with a sign-changing junction bond $J_0=J\tan(\pi/4-\theta/2)$ (cf. McMillan, Frederiksen & Giedke, arXiv:2609.07820). Gives $\Delta N_q=-0.137$ vs. $-0.135$ (IR) at $\Delta\theta=\pi$, $w=2$, and monotone convergence toward the IR law at $w=3$. The full $N=2^{14}$ to $2^{16}$ scan runs with `python3 tb_majorana_ring.py --scan` (about 15 minutes).
