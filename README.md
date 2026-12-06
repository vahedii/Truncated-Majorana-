# Truncated Majorana Shutter (`v1.3.1`)

Archival verification suite and final journal submission package for *"A Truncated Majorana Shutter"* (Ali Vahedi, Department of Physics, Kharazmi University; extended version of `arXiv:2608.30723`).

- **Versioned Zenodo DOI (`v1.3.0`):** [10.5281/zenodo.24905946](https://doi.org/10.5281/zenodo.24905946)
- **Initial snapshot (`v1.0.0`):** [10.5281/zenodo.24865835](https://doi.org/10.5281/zenodo.24865835)
- **All-versions Concept DOI:** [10.5281/zenodo.24865834](https://doi.org/10.5281/zenodo.24865834)
- **License:** MIT (`LICENSE`)
- **Author ORCID:** [0000-0001-9769-232X](https://orcid.org/0000-0001-9769-232X)

## Directory Layout
- `manuscript/` — 34-page journal-ready LaTeX source, compiled PDF (0 warnings, 0 overfull hboxes), `build.sh`, and 7 vector figures (`fig/`).
- `code/` — All active verification scripts (`reproduce_majorana_shutter.py` running 10 unit-test suites, fixed `audit_spectral_flow.py`), `verification_results.json`, and pinned `requirements.txt`.
- `.zenodo.json`, `CITATION.cff`, `LICENSE` — Archival metadata ensuring Zenodo displays MIT license and `Vahedi, Ali` (Kharazmi University) automatically on future releases.
