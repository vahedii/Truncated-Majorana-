#!/usr/bin/env python3
"""Independent finite-regulator check of the three-Majorana point-split contact FCS.

M=2N antiperiodic time sites, three Majorana species per site.  The measured
current generates C_{xi f_R(t)} and the shutter-conjugated orthogonal map is
O_j=S(theta_j)^T C_j S(theta_j).  The positive-frequency block is assembled
from the exact discrete Fourier coefficients. The antiperiodic DFT differs
from the ordinary DFT by diagonal site/mode phases; the site phase commutes
with each on-site O_j and the mode phase commutes with P_+, so the compressed
block is unitarily equivalent and has the same determinant.  The finite-dimensional
Majorana Gaussian identity gives log|chi| = (1/2) log|det alpha|.

Requires NumPy. Writes point_split_contact_fcs_v76.csv beside this script.
"""
import csv, math
from pathlib import Path
import numpy as np

def rotation(axis, angle):
    axis=np.asarray(axis,dtype=float); axis/=np.linalg.norm(axis)
    x,y,z=axis; c=math.cos(angle); s=math.sin(angle); C=1-c
    return np.array([[c+x*x*C,x*y*C-z*s,x*z*C+y*s],
                     [y*x*C+z*s,c+y*y*C,y*z*C-x*s],
                     [z*x*C-y*s,z*y*C+x*s,c+z*z*C]])

def contact_symbol_samples(M,dt,R,tau,dtheta,xi):
    t=(np.arange(M)+0.5-M/2.0)*dt
    theta=dtheta*(1+np.tanh(t/tau))/2
    at=np.abs(t); f=np.ones(M); f[at>=2*R]=0
    mask=(at>R)&(at<2*R); z=(at[mask]-R)/R
    f[mask]=1-10*z**3+15*z**4-6*z**5
    O=np.empty((M,3,3))
    for j,(th,fj) in enumerate(zip(theta,f)):
        S=rotation((0,0,1),th)
        C=rotation((0,1,0),xi*fj)
        O[j]=S.T@C@S
    return O

def positive_frequency_block(O):
    M=O.shape[0]
    if M%2: raise ValueError("M must be even")
    N=M//2; coeff=np.fft.fft(O,axis=0)/M
    alpha=np.empty((3*N,3*N),dtype=np.complex128)
    for m in range(N):
        for n in range(N):
            alpha[3*m:3*m+3,3*n:3*n+3]=coeff[(n-m)%M]
    return alpha

def run():
    dt,tau=0.2,1.0
    sizes=[256,512,1024,2048]
    params=[(math.pi/2,math.pi/3),(math.pi/3,math.pi/3)]
    rows=[]
    for dtheta,xi in params:
        y=abs(math.sin(dtheta/2)*math.sin(xi/2))
        vartheta=4*math.asin(y); beta2=(vartheta/(2*math.pi))**2
        prev=None
        for M in sizes:
            N=M//2; T=M*dt; R=T/8
            O=contact_symbol_samples(M,dt,R,tau,dtheta,xi)
            alpha=positive_frequency_block(O)
            phase,logdet=np.linalg.slogdet(alpha)
            logchi=0.5*float(logdet)
            slope="" if prev is None else (logchi-prev[1])/math.log(N/prev[0])
            rows.append({
                "dtheta":dtheta,"xi":xi,"M_time_sites":M,
                "N_positive_modes_per_species":N,"T":T,"R":R,
                "dt_uv":dt,"tau_switch":tau,"vartheta_composite":vartheta,
                "beta_squared":beta2,"comparison_prediction_slope":-beta2/2,
                "point_split_prediction_slope":-beta2,
                "log_abs_det_alpha":float(logdet),"log_abs_chi":logchi,
                "det_phase_real":float(np.real(phase)),
                "det_phase_imag":float(np.imag(phase)),
                "local_slope_vs_logN":slope})
            prev=(N,logchi)
    out=Path(__file__).with_name("point_split_contact_fcs_v76.csv")
    with out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("Wrote",out)
    for r in rows:
        print(r["dtheta"],r["xi"],r["N_positive_modes_per_species"],
              r["log_abs_chi"],r["local_slope_vs_logN"],
              r["point_split_prediction_slope"],r["comparison_prediction_slope"])

if __name__=="__main__": run()
