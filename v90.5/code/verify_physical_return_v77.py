#!/usr/bin/env python3
"""Numerically test the one-sided tanh return-pulse crossover kernel.

The test evaluates the exact single-edge Fourier transform by Gauss-Legendre
quadrature in time, then evaluates the oscillatory interference integral in
frequency.  It checks J_D -> H(0) * integral_eta^infty
(1-eta/x) cos(x)/x dx, which is the nontrivial term in the physical
outgoing-band theorem.  It is a separated-edge continuum-kernel check, not a
finite-dimensional detector-FCS calculation and not a replacement for the
analytic overlap estimate in the Supplementary Material.

Requires NumPy and SciPy.
"""
from pathlib import Path
import csv
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import sici

DELTA = -math.pi / 2
TAU = 1.0
OMEGA = 5.0
ETA = 1.0

# Gauss-Legendre representation of the exact tanh-edge Fourier transform.
nt = 800
z, w = leggauss(nt)
t = 20.0 * z
wt = 20.0 * w
theta = DELTA * (1.0 + np.tanh(t / TAU)) / 2.0
dot_theta = DELTA / (2.0 * TAU) / np.cosh(t / TAU) ** 2
avec = -np.sin(theta) * dot_theta
bvec = np.cos(theta) * dot_theta


def H_of_q(q):
    q = np.atleast_1d(np.asarray(q, dtype=float))
    phase = np.exp(1j * np.outer(q, t))
    A = phase @ (wt * avec)
    B = phase @ (wt * bvec)
    # For G=[[A,B],[-B,A]], Tr(G G^T)=2(A^2+B^2).
    return 2.0 * (A * A + B * B)


def target_integral(eta):
    si, ci = sici(eta)
    # I(eta) = -Ci(eta)-cos(eta)+eta*(pi/2-Si(eta)).
    return -ci - math.cos(eta) + eta * (math.pi / 2.0 - si)


def compute(D):
    mu = ETA / D
    x = np.arange(ETA, OMEGA * D, 0.01)
    q = x / D
    H = H_of_q(q)
    integrand = (1.0 - ETA / x) * np.real(np.exp(-1j * x) * H) / x
    j1 = np.trapezoid(integrand, x)

    # The tanh form factor is exponentially small here; retain the tail
    # explicitly to verify that it is numerically negligible.
    qtail = np.linspace(OMEGA, 15.0, 20001)
    Htail = H_of_q(qtail)
    tail = (OMEGA - mu) * np.real(np.exp(-1j * qtail * D) * Htail) / qtail**2
    j2 = np.trapezoid(tail, qtail)
    return j1 + j2, j1, j2


def main():
    H0 = float(np.real(H_of_q(np.array([0.0]))[0]))
    target = H0 * target_integral(ETA)
    rows = []
    for D in (10, 20, 50, 100):
        value, low, high = compute(D)
        rows.append({
            "D_over_tau": D / TAU,
            "eta_muD": ETA,
            "H0": H0,
            "J_D": value,
            "J_low_frequency": low,
            "J_uv_tail": high,
            "target_H0_I_eta": target,
            "absolute_error": abs(value - target),
        })
    out = Path(__file__).with_name("physical_return_tanh_reference.csv")
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("D/tau       J_D                 target              abs.error")
    for r in rows:
        print(f"{r['D_over_tau']:>5.0f}  {r['J_D']: .12f}  "
              f"{r['target_H0_I_eta']: .12f}  {r['absolute_error']:.3e}")
    print("Wrote", out)


if __name__ == "__main__":
    main()
