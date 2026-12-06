#!/usr/bin/env python3
"""
Unit Test 10: independent real-space tight-binding check of odd-sector Pauli depletion
(Truncated Majorana, Sec. "Pauli blocking ..."; cf. McMillan, Frederiksen & Giedke, arXiv:2609.07820).

Run the full N = 2^14..2^16 scan of Table "tab:tb-pauli":  python3 tb_majorana_ring.py --scan
Author: Ali Vahedi.  License: MIT.

Model: spatial Majorana tight-binding ring (critical Kitaev / Ising chain)
    H = (i/4) sum_{nm} A_nm g_n g_m ,  A_{n,n+1} = J_n = -A_{n+1,n},  antiperiodic BC, J = 1 (v = 2J).
Low energy: right movers near k = pi, left movers near k = 0 (massless Majorana, two chiral channels).
Junction: one bond J0(t) = J tan(pi/4 - theta(t)/2). Its band-centre S-matrix is an O(2) rotation by theta
(cos theta = 2x/(1+x^2), x = J0/J), so theta: 0 -> pi passes a sign change of the bond through full reflection.
Protocol (as in Test 8): theta(t) = (dth/2)[tanh(t/tau) - tanh((t-D)/tau)]; packet arrives at t = 0.
Heisenberg evolution g(t) = O(t) g(0), O = T exp int A. For Psi = a^dag(xi)|Omega>,
    Delta N_q = 1 - 2 p,  p = || P_-^{final} O xi ||^2  (exact; final H is the uniform ring).
Nothing from the multiplication-operator kernel is used: this is real-space lattice dynamics only.
"""
import sys, json, time
import numpy as np
from scipy import sparse, integrate
from scipy.sparse.linalg import expm_multiply

def build_A(M, J0):
    n = np.arange(M - 1)
    Jb = np.ones(M - 1); Jb[M // 2 - 1] = J0
    rows = np.concatenate([n, n + 1, [M - 1, 0]])
    cols = np.concatenate([n + 1, n, [0, M - 1]])
    vals = np.concatenate([Jb, -Jb, [-1.0, 1.0]])          # antiperiodic closing bond
    return sparse.csr_matrix((vals, (rows, cols)), shape=(M, M))

def theta_of_t(t, dth, tau, D):
    return 0.5 * dth * (np.tanh(t / tau) - np.tanh((t - D) / tau))

def J0_of_theta(th):
    return np.tan(np.pi / 4 - th / 2)

def run(M, dth, w, tau=1.5, om0=None, dt=0.1, edge=8.0):
    n = np.arange(M)
    k = 2 * np.pi * (np.arange(M) + 0.5) / M
    eps = -2.0 * np.sin(k)
    D = M / 4.0 - 4 * edge * tau                  # second edge before outgoing waves wrap (v=2)
    if om0 is None:                                # log-centre of the scale-free band [10/D, 0.1/tau]
        om0 = np.sqrt((10.0 / D) * (0.1 / tau))
    q = k - np.pi
    right_pos = (q > 0) & (q < np.pi / 2)
    c = np.zeros(M, complex)
    e = eps[right_pos]
    xi = e ** -0.5 * np.exp(-0.5 * (np.log(e / om0) / w) ** 2)
    c[right_pos] = xi * np.sqrt(2 * np.cos(q[right_pos]))
    xJ = M / 2 - 0.5
    t0 = -edge * tau
    c *= np.exp(-1j * k * xJ) * np.exp(-1j * eps * t0)
    c /= np.linalg.norm(c)
    tw = np.exp(1j * np.pi * n / M)
    v = tw * np.sqrt(M) * np.fft.ifft(c)

    def ramp(v, ta, tb):
        steps = int(np.ceil((tb - ta) / dt)); h = (tb - ta) / steps
        for s in range(steps):
            tm = ta + (s + 0.5) * h
            v = expm_multiply(build_A(M, J0_of_theta(theta_of_t(tm, dth, tau, D))) * h, v)
        return v

    t_start = time.time()
    v = ramp(v, t0, edge * tau)                                  # first edge (packet arrives)
    Ap = build_A(M, J0_of_theta(dth))
    T_pl = D - 2 * edge * tau
    nchunk = int(np.ceil(T_pl / 2000.0))
    for _ in range(nchunk):
        v = expm_multiply(Ap * (T_pl / nchunk), v)               # plateau, theta = dth
    v = ramp(v, D - edge * tau, D + edge * tau)                  # second edge
    cf = np.fft.fft(np.conj(tw) * v) / np.sqrt(M)
    P = np.abs(cf) ** 2
    norm = P.sum()
    R_pos = (k > np.pi) & (k < 1.5 * np.pi); R_neg = (k > 0.5 * np.pi) & (k < np.pi)
    L_pos = (k > 1.5 * np.pi);               L_neg = (k < 0.5 * np.pi)
    p = P[R_neg].sum() + P[L_neg].sum()
    out = dict(M=M, dth=float(dth), w=w, tau=tau, D=D, om0=om0, band_efolds=float(np.log((0.1 / tau) / (10.0 / D))),
               norm_err=float(abs(norm - 1)), p=float(p), dNq=float(1 - 2 * p),
               dNR=float(P[R_pos].sum() - P[R_neg].sum()), dNL=float(P[L_pos].sum() - P[L_neg].sum()),
               secs=round(time.time() - t_start, 1))
    out.update(IR(dth, w))
    return out

def IR(dth, w):
    s2 = np.sin(dth / 2) ** 2; c2 = 1 - s2
    g = lambda f: integrate.quad(lambda x: w / np.sqrt(np.pi) * np.exp(-(w * x) ** 2) * f(x), -10, 10)[0]
    S = g(lambda x: 1 / np.cosh(np.pi * x) ** 2); T = g(lambda x: np.tanh(np.pi * x) ** 2)
    return dict(p_IR=s2 * S, dNq_IR=1 - 2 * s2 * S, dNR_IR=np.cos(dth) + 2 * s2 * s2 * T, dNL_IR=2 * s2 * c2 * T)

SCAN = [(dth, w, M) for dth in (2.5, np.pi) for w in (1.5, 2.0, 2.5, 3.0) for M in (16384, 32768, 65536)]

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--scan":
        with open("tb_ring_scan.jsonl", "w") as f:
            for dth, w, M in SCAN:
                r = run(M, dth, w); print(json.dumps(r), flush=True); f.write(json.dumps(r) + "\n")
    else:
        M = int(sys.argv[1]); dth = float(eval(sys.argv[2], {"pi": np.pi})); w = float(sys.argv[3])
        print(json.dumps(run(M, dth, w)), flush=True)
