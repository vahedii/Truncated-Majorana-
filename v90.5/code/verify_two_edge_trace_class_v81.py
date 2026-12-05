#!/usr/bin/env python3
"""Finite-section diagnostic for the oscillatory Schatten bounds in the
 two-edge FCS proof.

This tests the scale-invariant endpoint model a(q)=1/q, not a full pulse
profile and not the proof itself.  Nyström discretization uses uniform
frequency nodes and trapezoidal weights.  The resolution is increased in
proportion to D so that the phase exp(+-i D(omega+nu)/2) is resolved.
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from scipy.linalg import svdvals

ETA = 1.0
OMEGA_STAR = 1.0
OVERSAMPLE = 16
SEPARATIONS = (10, 20, 40, 80)


def trace_norm(a: np.ndarray) -> float:
    return float(np.sum(svdvals(a)))


def evaluate(D: float) -> dict[str, float]:
    mu = ETA / D
    n = max(160, int(np.ceil(OVERSAMPLE * D * OMEGA_STAR)))
    omega = np.linspace(mu, OMEGA_STAR, n)
    d_omega = omega[1] - omega[0]
    weights = np.full(n, d_omega)
    weights[[0, -1]] *= 0.5
    sw = np.sqrt(weights)
    q = omega[:, None] + omega[None, :]
    phase = np.exp(-0.5j * D * q)
    # Nyström matrices for B_+ and B_- with a(q)=1/q.
    Bp = sw[:, None] * sw[None, :] * phase / q
    Bm = sw[:, None] * sw[None, :] * np.conjugate(phase) / q
    X = Bp.conj().T @ Bm
    P = Bp.conj().T @ Bp
    Q = Bm.conj().T @ Bm
    return {
        "D": D,
        "mu": mu,
        "D_mu": D * mu,
        "nodes": n,
        "trace_norm_X": trace_norm(X),
        "trace_norm_PQ": trace_norm(P @ Q),
        "op_norm_B": float(np.linalg.norm(Bp, 2)),
        "trace_P": float(np.trace(P).real),
    }


def main() -> None:
    rows = [evaluate(float(D)) for D in SEPARATIONS]
    out = Path(__file__).with_name("two_edge_trace_class_v81.csv")
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("D  nodes  ||B+*B-||_1  ||P Q||_1  ||B+||  Tr(P)")
    for r in rows:
        print(f"{r['D']:g} {int(r['nodes']):5d} {r['trace_norm_X']:.8f} "
              f"{r['trace_norm_PQ']:.8f} {r['op_norm_B']:.8f} {r['trace_P']:.8f}")
    print("Wrote", out)

if __name__ == "__main__":
    main()
