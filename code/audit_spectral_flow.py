#!/usr/bin/env python3
"""
Fixed Spectral-Flow & Finite-Section Singular-Value Audit
for "A Truncated Majorana Shutter" (v1.0.0 archival release).

Replaces the legacy diagnostic column completely with exact finite-difference
determinant slopes:
    slope_det = -(ln|det T_{N_2}| - ln|det T_{N_1}|) / ln(N_2 / N_1)
and local singular-value scaling exponents:
    exp_sv    = -(ln(s_min(N_2)^2) - ln(s_min(N_1)^2)) / ln(N_2 / N_1).

License: MIT
"""
import numpy as np
from scipy import linalg

def build_two_edge_toeplitz(N, h=5.0, w=2.0, offset=0.0):
    """Scalar Toeplitz block T_N(e^{-i theta}) on M=2N time circle with integer plateau half-width."""
    M = 2 * N
    j = np.arange(M)
    t = j - M / 2.0
    a = round(M / 6.0) + offset  # exact site-centred edge when offset=0 and 3 | N
    theta = 0.5 * h * (np.tanh((t + a) / w) - np.tanh((t - a) / w))
    u = np.exp(-1j * theta)
    u_hat = np.fft.fft(u) / M
    first_col = np.array([u_hat[k % M] for k in range(N)])
    first_row = np.array([u_hat[(-k) % M] for k in range(N)])
    return linalg.toeplitz(first_col, first_row)

def run_audit(N_list=(96, 192, 384, 768), h=5.0, w=2.0, offset=0.0):
    rows = []
    for N in N_list:
        T_N = build_two_edge_toeplitz(N, h=h, w=w, offset=offset)
        svals = linalg.svdvals(T_N)
        smin2 = float(svals[-1] ** 2)
        neg_log_det = float(-np.sum(np.log(svals)))
        rows.append((N, smin2, neg_log_det, float(svals[-2])))
    print(f"Spectral-flow audit (h={h}, w={w}, offset={offset}) -- exact differenced slopes:")
    print(f"{'N':>6} {'s_min^2':>14} {'-ln|det T_N|':>14} {'slope_det(diff)':>16} {'exp_smin^2':>12} {'s_2':>10}")
    for i, (N, smin2, nld, s2) in enumerate(rows):
        if i == 0:
            print(f"{N:6d} {smin2:14.6e} {nld:14.6f} {'--':>16} {'--':>12} {s2:10.6f}")
        else:
            N_prev, smin2_prev, nld_prev, _ = rows[i - 1]
            dlogN = np.log(N / N_prev)
            slope_det = (nld - nld_prev) / dlogN
            exp_sv = -(np.log(smin2) - np.log(smin2_prev)) / dlogN
            print(f"{N:6d} {smin2:14.6e} {nld:14.6f} {slope_det:16.6f} {exp_sv:12.6f} {s2:10.6f}")
    return rows

if __name__ == "__main__":
    run_audit()
