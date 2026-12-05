# Truncated Majorana Shutter (`v1.2.0`)

Archival verification suite and final journal submission package for *"A Truncated Majorana Shutter: Channel-Resolved Statistics, Topological Vacuum Orthogonality, and Pauli-Blocked Quasiparticle Depletion"* (Ali Vahedi, Department of Physics, Kharazmi University; extended version of `arXiv:2608.30723`).

- **Versioned Zenodo DOI (`v1.2.0`):** [10.5281/zenodo.24869191](https://doi.org/10.5281/zenodo.24869191)
- **Versioned Zenodo DOI (`v1.0.0`):** [10.5281/zenodo.24865835](https://doi.org/10.5281/zenodo.24865835)
- **All-versions Concept DOI:** [10.5281/zenodo.24865834](https://doi.org/10.5281/zenodo.24865834)
- **License:** MIT (`LICENSE`)

## Directory Layout
- `manuscript/` — 34-page journal-ready LaTeX source, compiled PDF (0 warnings, 0 overfull hboxes), `build.sh`, and 7 vector figures (`fig/`).
- `code/` — All active verification scripts (`reproduce_majorana_shutter.py` running 9 unit-test suites, fixed `audit_spectral_flow.py`), `verification_results.json`, and pinned `requirements.txt`.
- `response/` — Point-by-point Response to Referees & Consensus Audit (`.pdf`, `.tex`, `.md`).
- `.zenodo.json`, `CITATION.cff`, `LICENSE` — Archival metadata ensuring Zenodo displays MIT license and `Vahedi, Ali` (Kharazmi University) automatically on future releases.

## Legacy scripts
The Python scripts at the repository root (`audit_*.py`, `chan_*.py`, `charge_fcs.py`, `fastfcs.py`, `ratio_vs_L.py`) and `v90.5/` are earlier exploratory audits kept for the record. The maintained versions are in `code/`.
