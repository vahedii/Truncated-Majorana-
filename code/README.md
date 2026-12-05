# Truncated Majorana Shutter — Archival Verification Suite (`v1.0.0`)

Companion computational archive for *"A Truncated Majorana Shutter: Soft-Pair Memory, Topological Vacuum Orthogonality, and Pauli Depletion"* (Ali Vahedi, Department of Physics, Kharazmi University; replacing `arXiv:2608.30723`).

## Quick Start

```bash
pip install -r requirements.txt
python3 reproduce_majorana_shutter.py
python3 audit_spectral_flow.py
```

## Contents & Manuscript Mapping

| File | Purpose | Linked Manuscript Sections / Tables / Figures |
|---|---|---|
| `reproduce_majorana_shutter.py` | Runs all 7 archival unit-test suites and writes `verification_results.json` | Secs. 2–7; Tables 1–5 |
| `audit_spectral_flow.py` | Clean finite-difference spectral-flow determinant & singular-value audit (removes legacy sum column) | Sec. 5.3; Appendix E; Fig. 5 |
| `verification_results.json` | Machine-readable verification outputs for every benchmark | Tables 3–5 |
| `requirements.txt` | Exact Python environment (`numpy==1.26.3`, `scipy==1.12.0`, `matplotlib==3.6.0`) | Reproducibility |
| `CITATION.cff` / `LICENSE` | Machine-readable citation metadata & MIT license | Archival release |

## Changelog for `v1.0.0` (Addressing Second Referee Report)
1. **Removed legacy `slope(sum, ignore)` column:** `audit_spectral_flow.py` now computes only exact finite-difference determinant slopes `-Delta ln|det T_N| / Delta ln N` and local singular-value exponents `-Delta ln(s_min^2) / Delta ln N`.
2. **Added single-channel Fano factor & cross-channel covariance unit test (Test 4):** Numerically verifies `F_{q,R} = 1 - (1/3) sin^2(Delta theta / 2)` and `Cov(N_R, N_L)/<N_R> = cos^2(Delta theta / 2)`.
3. **Added channel-resolved odd-sector Pauli depletion test (Test 5):** Reconciles negative total `Delta N_q = Delta N_R + Delta N_L < 0` with channel-resolved counts (showing `Delta N_L >= 0` identically for symmetric packets while `Delta N_R < 0` drives net depletion, whereas earlier `N <= 2048` lattice runs in `chan_shutter.py` remained in the `<p>_xi < 1/2` regime with `Delta N_q = +0.16`).
4. **Zenodo DOI Archiving:** Tag this repository state as `v1.0.0` on GitHub with Zenodo GitHub integration enabled to mint the permanent archival DOI and paste it into `CITATION.cff` and the manuscript Data Availability section.
