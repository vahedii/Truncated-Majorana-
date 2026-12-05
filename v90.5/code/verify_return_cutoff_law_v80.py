#!/usr/bin/env python3
"""Numerical check of the linear infrared-cutoff law for a completed tanh pulse.

This is a continuum Fourier-kernel quadrature, not a detector-FCS calculation.
It compares [N_out(0)-N_out(mu)]/mu with the coefficient
(4 pi^2)^(-1) int_0^infty ||G(q)||_F^2/q^2 dq for a fixed-separation return pulse.
Requires NumPy and SciPy.
"""
import math
import csv
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss

DELTA = -math.pi / 2
TAU = 1.0
D = 20.0
OMEGA_MAX = 30.0
Q_MIN = 1.0e-4
NQ = 8000
NT = 1800


def sech2(x):
    y = np.tanh(x)
    return 1.0 - y*y


def main():
    # Gauss-Legendre time quadrature over a window containing both edges
    # and exponentially small tails.
    z, w = leggauss(NT)
    tmax = D/2 + 24*TAU
    t = tmax*z
    wt = tmax*w
    f_plus = 0.5*(1.0 + np.tanh((t + D/2)/TAU))
    f_minus = 0.5*(1.0 + np.tanh((t - D/2)/TAU))
    theta = DELTA*(f_plus - f_minus)
    theta_dot = DELTA/(2*TAU)*(sech2((t + D/2)/TAU)-sech2((t-D/2)/TAU))
    a = -np.sin(theta)*theta_dot
    b = np.cos(theta)*theta_dot

    logq = np.linspace(math.log(Q_MIN), math.log(OMEGA_MAX), NQ)
    q = np.exp(logq)
    A = np.empty(NQ, dtype=complex)
    B = np.empty(NQ, dtype=complex)
    chunk = 100
    for i in range(0, NQ, chunk):
        qq = q[i:i+chunk]
        phase = np.exp(1j*np.outer(qq, t))
        A[i:i+chunk] = phase @ (wt*a)
        B[i:i+chunk] = phase @ (wt*b)
    norm2 = 2.0*(np.abs(A)**2 + np.abs(B)**2)
    integrand_log = norm2/q  # dq * ||G||^2/q^2 = d(log q) * ||G||^2/q
    # G(q)=i q M_1+O(q^2), so ||G(q)||^2/q^2 -> ||M_1||_F^2.
    m1_a = np.sum(wt*t*a)
    m1_b = np.sum(wt*t*b)
    g0 = 2.0*(m1_a*m1_a + m1_b*m1_b)
    coefficient_integral = np.trapezoid(integrand_log, logq) + g0*Q_MIN
    coefficient = coefficient_integral/(4*math.pi**2)

    # Use the exact cutoff-difference identity; the first omitted interval
    # is included from the small-q limit of ||G(q)||^2/q^2.
    print(f"D/tau={D/TAU:g}; estimated linear coefficient={coefficient:.10f}")
    print("mu\t[N_out(0)-N_out(mu)]/mu\trelative deviation")
    rows = []
    for mu in (0.02, 0.01, 0.005, 0.0025):
        mask = q >= mu
        qmu = q[mask]
        fmu = norm2[mask]
        logmu = np.log(qmu)
        tail = np.trapezoid(fmu/qmu, logmu)
        # Integral_0^mu ||G||^2/q dq is O(mu^2); use the low-q limit.
        first = 0.5*g0*mu**2
        ratio = (first/mu + tail)/(4*math.pi**2)
        rel = abs(ratio/coefficient-1)
        print(f"{mu:.3g}\t{ratio:.10f}\t{rel:.3e}")
        rows.append({"D_over_tau": D/TAU, "mu": mu, "linear_coefficient": coefficient,
                     "finite_mu_ratio": ratio, "relative_deviation": rel})
    out = Path(__file__).with_name("return_cutoff_law_v80.csv")
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print("Wrote", out)

if __name__ == "__main__":
    main()
