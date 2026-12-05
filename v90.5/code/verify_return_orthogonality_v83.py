#!/usr/bin/env python3
"""Independent Nyström check of the Majorana square-window comparison overlap.

This is deliberately a comparison-kernel calculation, not a complete canonical
microscopic regulator or a detector FCS calculation.

Single edge: B_L=(s/pi) T_L, T_L(u,v)=1/[2 cosh((u-v)/2)].
Two-edge smooth return: multiply the log-coordinate kernel by the tanh-edge
form factor Q(q tau) and [1-exp(i D q)], q=Omega(exp(-u)+exp(-v)).
For the two-channel Majorana block the pair-vacuum probability is
P0_comp=det(1-B^* B); the channel multiplicity cancels the square root in the
canonical determinant convention.
"""
import csv
import numpy as np
from pathlib import Path
from scipy.linalg import eigvalsh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

def gamma_bulk(s):
    return float(np.arcsin(s)**2 / np.pi**2)

def grid_kernel(L, n):
    du = L / n
    u = (np.arange(n) + 0.5) * du
    d = u[:, None] - u[None, :]
    # Nyström matrix of the truncated Carleman convolution.
    T = du / (2.0 * np.cosh(d / 2.0))
    return u, du, T

def logP_single(L, n, s):
    _, _, T = grid_kernel(L, n)
    B = (s / np.pi) * T
    lam = eigvalsh(B.T @ B, check_finite=False)
    if lam[-1] >= 1:
        raise RuntimeError("comparison contraction lost: eigenvalue >= 1")
    return float(-np.log1p(-lam).sum()), float(lam[-1])

def q_tanh(q, tau):
    x = np.pi * q * tau / 2.0
    out = np.empty_like(x)
    small = x < 30.0
    out[small] = x[small] / np.sinh(x[small])
    out[~small] = 2.0 * x[~small] * np.exp(-x[~small])
    return out

def logP_return(D, s, Omega=5.0, eta=1.0, tau=1.0, points_per_L=80):
    mu = eta / D
    L = float(np.log(Omega / mu))
    n = int(np.ceil(points_per_L * L))
    u, du, _ = grid_kernel(L, n)
    w = Omega * np.exp(-u)
    q = w[:, None] + w[None, :]
    d = u[:, None] - u[None, :]
    T = 1.0 / (2.0 * np.cosh(d / 2.0))
    # Smooth tanh edge: Q(q tau)=pi q tau/[2 sinh(pi q tau/2)].
    Q = q_tanh(q, tau)
    phase = np.exp(1j * D * q)
    B = (s / np.pi) * du * T * Q * (1.0 - phase)
    lam = eigvalsh(B.conj().T @ B, check_finite=False)
    if lam[-1] >= 1:
        raise RuntimeError(f"comparison contraction lost at D={D}: {lam[-1]}")
    return L, n, float(lam[-1]), float(-np.log1p(-lam).sum())

def main():
    # One-edge finite-section convergence, including a deliberately broad angle.
    single_rows = []
    for s in (0.25, 0.50, float(np.sin(np.pi/4)), 0.90):
        for L in (8., 12., 16., 20., 24.):
            n = int(80 * L)
            logp, lmax = logP_single(L, n, s)
            single_rows.append({"s": s, "L": L, "n": n, "minus_logP": logp,
                                "minus_logP_over_L": logp/L, "lambda_max": lmax,
                                "gamma_exact": gamma_bulk(s)})
    with (DATA / "single_edge_overlap_v83.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=single_rows[0].keys()); w.writeheader(); w.writerows(single_rows)

    # Two-edge smooth return pulse at fixed eta=mu D.  s=1/2 means delta=pi/3.
    s = 0.5
    return_rows = []
    for D in (10., 20., 40., 80., 160., 320., 640., 1280.):
        L, n, lmax, logp = logP_return(D, s, points_per_L=80)
        return_rows.append({"D_over_tau": D, "eta_muD": 1.0, "Omega_tau": 5.0,
                            "L_log_OmegaD_over_eta": L, "n_log_grid": n,
                            "lambda_max": lmax, "minus_logP_comparison": logp,
                            "local_slope": ""})
    for j in range(1, len(return_rows)):
        dx = return_rows[j]["L_log_OmegaD_over_eta"] - return_rows[j-1]["L_log_OmegaD_over_eta"]
        dy = return_rows[j]["minus_logP_comparison"] - return_rows[j-1]["minus_logP_comparison"]
        return_rows[j]["local_slope"] = dy/dx
    with (DATA / "two_edge_return_overlap_v83.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=return_rows[0].keys()); w.writeheader(); w.writerows(return_rows)

    print("Single-edge exact gamma(s=.5):", f"{gamma_bulk(.5):.12f}")
    rows = [r for r in single_rows if abs(r["s"]-.5)<1e-12]
    x = np.array([r["L"] for r in rows]); y = np.array([r["minus_logP"] for r in rows])
    slope, intercept = np.linalg.lstsq(np.c_[x, np.ones_like(x)], y, rcond=None)[0]
    print("Single-edge fitted slope over L=8..24:", f"{slope:.12f}")
    print("Two-edge predicted slope 2 gamma:", f"{2*gamma_bulk(.5):.12f}")
    print("Two-edge return local slopes:")
    for r in return_rows[1:]:
        print(f"D={r['D_over_tau']:6.0f}  L={r['L_log_OmegaD_over_eta']:.6f}  "
              f"-logP={r['minus_logP_comparison']:.9f}  "
              f"slope={r['local_slope']:.9f}  lambda_max={r['lambda_max']:.6f}")
    print("Data written to", DATA)

if __name__ == "__main__":
    main()
