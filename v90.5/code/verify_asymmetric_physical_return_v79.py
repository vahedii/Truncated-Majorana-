#!/usr/bin/env python3
"""FFT check of the physical one-sided return-pulse crossover for an asymmetric edge.

Uses F(s)=1/2[1+tanh(s+a(1-exp(-s^2)))], a=0.35.  This profile is smooth,
monotone, exponentially localized, and not time-reversal symmetric.  The test
compares the exact two-edge rotation with the sum of its two isolated edges
at fixed eta=mu D, using the unrestricted-partner one-sided phase-space weight.
It is a continuum Fourier-kernel diagnostic, not a detector-FCS calculation.
Requires NumPy and SciPy.
"""
import csv, math
from pathlib import Path
import numpy as np
from scipy.special import sici

DELTA = -math.pi/2
TAU = 1.0
OMEGA = 5.0
ETA = 1.0
ASYM = 0.35
DT = 0.01


def F_and_derivative(s):
    h = s + ASYM*(1.0-np.exp(-s*s))
    hp = 1.0 + 2.0*ASYM*s*np.exp(-s*s)
    th = np.tanh(h)
    F = 0.5*(1.0+th)
    Fp = 0.5*(1.0-th*th)*hp
    return F, Fp


def dS(theta, theta_dot):
    c, s = np.cos(theta), np.sin(theta)
    # dR/dt = theta_dot * [[-sin,-cos],[cos,-sin]]
    out = np.empty((theta.size,2,2), dtype=float)
    out[:,0,0] = -s*theta_dot
    out[:,0,1] = -c*theta_dot
    out[:,1,0] =  c*theta_dot
    out[:,1,1] = -s*theta_dot
    return out


def fourier_positive(t, deriv):
    n = t.size
    dt = t[1]-t[0]
    q = 2.0*np.pi*np.fft.fftfreq(n, d=dt)
    G = dt*n*np.fft.ifft(deriv, axis=0)
    sel = q >= 0
    q, G = q[sel], G[sel]
    order = np.argsort(q)
    q, G = q[order], G[order]
    norm = np.sum(np.abs(G)**2, axis=(1,2))
    return q, norm


def physical_count(q, norm, mu):
    # Linear interpolation at the physical band endpoints.
    nmu = float(np.interp(mu, q, norm))
    nw = float(np.interp(OMEGA, q, norm))
    mask1 = (q > mu) & (q < OMEGA)
    q1 = np.concatenate(([mu], q[mask1], [OMEGA]))
    n1 = np.concatenate(([nmu], norm[mask1], [nw]))
    val1 = np.trapezoid((q1-mu)*n1/q1**2, q1)
    mask2 = q > OMEGA
    q2 = np.concatenate(([OMEGA], q[mask2]))
    n2 = np.concatenate(([nw], norm[mask2]))
    val2 = (OMEGA-mu)*np.trapezoid(n2/q2**2, q2)
    return (val1+val2)/(4.0*np.pi**2)


def main():
    rows=[]
    for D in (20.0, 40.0, 80.0):
        T = 100.0*D
        n = int(round(T/DT))
        t = (np.arange(n)-n/2)*DT
        Fp, Fpd = F_and_derivative((t+D/2)/TAU)
        Fm, Fmd = F_and_derivative((t-D/2)/TAU)
        F0, F0d = F_and_derivative(t/TAU)
        theta_ret = DELTA*(Fp-Fm)
        dot_ret = DELTA*(Fpd-Fmd)/TAU
        theta_plus = DELTA*F0
        dot_plus = DELTA*F0d/TAU
        theta_minus = DELTA*(1.0-F0)
        dot_minus = -DELTA*F0d/TAU
        q, nr = fourier_positive(t, dS(theta_ret,dot_ret))
        _, np_ = fourier_positive(t, dS(theta_plus,dot_plus))
        _, nm = fourier_positive(t, dS(theta_minus,dot_minus))
        mu = ETA/D
        Nret = physical_count(q,nr,mu)
        Nplus = physical_count(q,np_,mu)
        Nminus = physical_count(q,nm,mu)
        Cedge = (1.0-math.cos(DELTA))/math.pi**2
        si, ci = sici(ETA)
        R = ci+math.cos(ETA)-ETA*(math.pi/2.0-si)
        predicted = 2.0*Cedge*R
        observed = Nret-Nplus-Nminus
        rows.append({"D_over_tau":D/TAU,"eta_muD":ETA,"N_return":Nret,
                     "N_outward_edge":Nplus,"N_return_edge":Nminus,
                     "interference_observed":observed,
                     "interference_prediction":predicted,
                     "absolute_error":abs(observed-predicted),
                     "q_spacing":q[1]-q[0],"q_max":q[-1]})
        print(f"D/tau={D:5.1f}  observed={observed:+.9f}  prediction={predicted:+.9f}  error={abs(observed-predicted):.3e}")
    out=Path(__file__).with_name("asymmetric_physical_return_v79.csv")
    with out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("Wrote",out)

if __name__ == "__main__":
    main()
