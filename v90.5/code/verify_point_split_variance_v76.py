#!/usr/bin/env python3
"""Finite-M variance check for the antiperiodic point-split Majorana detector.

The script evaluates the exact finite-dimensional second derivative using
kappa_2(M) = 1/2 ||P_- A P_+||_HS^2, with
A_j = f_R(t_j) S(theta_j)^T J_13 S(theta_j).
It resolves the two logarithmic contributions at the zero-frequency and
Nyquist boundaries of the positive-frequency half-band.  No dense 3N x 3N
Bogoliubov matrix is formed.

Requires NumPy. Writes point_split_variance_v76.csv beside this script.
"""
import csv
import math
from pathlib import Path
import numpy as np


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x*x*C, x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, c + y*y*C, y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, c + z*z*C],
    ])


def variance_row(M, dt, tau, dtheta):
    N = M // 2
    T = M * dt
    R = T / 8.0
    t = (np.arange(M) + 0.5 - M/2.0) * dt
    theta = 0.5 * dtheta * (1.0 + np.tanh(t/tau))

    at = np.abs(t)
    f = np.ones(M)
    f[at >= 2.0*R] = 0.0
    mask = (at > R) & (at < 2.0*R)
    z = (at[mask] - R) / R
    f[mask] = 1.0 - 10.0*z**3 + 15.0*z**4 - 6.0*z**5

    # J_13 = d R_13(alpha)/d alpha at alpha=0, with R_13=rotation about y.
    J13 = np.array([[0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0],
                    [-1.0, 0.0, 0.0]])
    A = np.empty((M, 3, 3), dtype=float)
    for j, (th, fj) in enumerate(zip(theta, f)):
        S = rotation((0.0, 0.0, 1.0), th)
        A[j] = fj * (S.T @ J13 @ S)

    coeff = np.fft.fft(A, axis=0) / M
    norms2 = np.sum(np.abs(coeff)**2, axis=(1, 2))
    k = np.arange(1, N + 1)
    ell = np.arange(1, N)
    zero_edge_hs2 = float(np.sum(k * norms2[k]))
    nyquist_edge_hs2 = float(np.sum(ell * norms2[M-ell]))
    hs2 = zero_edge_hs2 + nyquist_edge_hs2
    kappa2 = 0.5 * hs2
    prediction = 2.0 * math.sin(dtheta/2.0)**2 / math.pi**2
    return {
        "M_time_sites": M,
        "N_positive_modes_per_species": N,
        "T": T,
        "R": R,
        "dt_uv": dt,
        "tau_switch": tau,
        "dtheta": dtheta,
        "zero_edge_kappa2": 0.5 * zero_edge_hs2,
        "nyquist_edge_kappa2": 0.5 * nyquist_edge_hs2,
        "kappa2_total": kappa2,
        "local_slope_vs_logN": "",
        "predicted_slope": prediction,
        "kappa2_over_logN": kappa2 / math.log(N),
    }



def finite_difference_check(M, dt=0.2, tau=1.0, dtheta=math.pi/2, eps=1e-3):
    """Compare the trace formula with a finite difference of log|chi_M|."""
    N = M // 2
    T = M * dt
    R = T / 8.0
    t = (np.arange(M) + 0.5 - M/2.0) * dt
    theta = 0.5 * dtheta * (1.0 + np.tanh(t/tau))
    at = np.abs(t)
    f = np.ones(M)
    f[at >= 2.0*R] = 0.0
    mask = (at > R) & (at < 2.0*R)
    z = (at[mask] - R) / R
    f[mask] = 1.0 - 10.0*z**3 + 15.0*z**4 - 6.0*z**5

    def log_abs_chi(xi):
        O = np.empty((M, 3, 3), dtype=float)
        for j, (th, fj) in enumerate(zip(theta, f)):
            S = rotation((0.0, 0.0, 1.0), th)
            C = rotation((0.0, 1.0, 0.0), xi*fj)
            O[j] = S.T @ C @ S
        coeff = np.fft.fft(O, axis=0) / M
        alpha = np.empty((3*N, 3*N), dtype=np.complex128)
        for m in range(N):
            for n in range(N):
                alpha[3*m:3*m+3, 3*n:3*n+3] = coeff[(n-m) % M]
        phase, logdet = np.linalg.slogdet(alpha)
        return 0.5*float(logdet)

    fd = -(log_abs_chi(eps) + log_abs_chi(-eps)
           - 2.0*log_abs_chi(0.0)) / eps**2
    exact = variance_row(M, dt, tau, dtheta)["kappa2_total"]
    return fd, exact, abs(fd-exact)

def main():
    dt, tau = 0.2, 1.0
    sizes = [256, 512, 1024, 2048, 4096, 8192, 16384]
    angles = [math.pi/2, math.pi/3]
    rows = []
    for angle in angles:
        previous = None
        for M in sizes:
            row = variance_row(M, dt, tau, angle)
            if previous is not None:
                row["local_slope_vs_logN"] = (
                    (row["kappa2_total"] - previous["kappa2_total"])
                    / math.log(row["N_positive_modes_per_species"]
                               / previous["N_positive_modes_per_species"])
                )
            rows.append(row)
            previous = row
    out = Path(__file__).with_name("point_split_variance_v76.csv")
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["dtheta"], row["M_time_sites"],
              row["zero_edge_kappa2"], row["nyquist_edge_kappa2"],
              row["kappa2_total"], row["local_slope_vs_logN"],
              row["predicted_slope"])
    print("Wrote", out)
    print("Finite-difference checks (M, finite-difference kappa2, trace kappa2, abs. error):")
    for M in (32, 64):
        fd, exact, error = finite_difference_check(M)
        print(M, fd, exact, error)


if __name__ == "__main__":
    main()
