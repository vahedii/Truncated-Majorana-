#!/usr/bin/env python3
"""Check the finite-dimensional Majorana Gaussian overlap identity for six Majoranas.

For three complex modes, construct Jordan-Wigner Majorana matrices, generate
random SO(6) transformations O=exp(A), and compare the exact Fock vacuum
overlap with |det(alpha)|^(1/2), where alpha is the positive-frequency block
for the polarization c_a=(gamma_{a,0}+i gamma_{a,1})/2.

Requires NumPy and SciPy.
"""
import numpy as np
from scipy.linalg import expm

I=np.eye(2,dtype=complex)
X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]],complex)
Z=np.array([[1,0],[0,-1]],complex)

def kron_all(xs):
    out=xs[0]
    for x in xs[1:]: out=np.kron(out,x)
    return out

gamma=[]
for mode in range(3):
    for P in (X,Y):
        gamma.append(kron_all([Z]*mode+[P]+[I]*(2-mode)))

def trial(A):
    O=expm(A)
    generator=np.zeros((8,8),complex)
    for i in range(6):
        for j in range(6):
            generator += -0.25*A[i,j]*(gamma[i]@gamma[j])
    U=expm(generator)
    vacuum=np.zeros(8,complex); vacuum[0]=1
    exact=abs(np.vdot(vacuum,U@vacuum))

    F=np.array([1,-1j])/np.sqrt(2)
    alpha=np.empty((3,3),complex)
    for a in range(3):
        for b in range(3):
            block=O[np.ix_([2*a,2*a+1],[2*b,2*b+1])]
            alpha[a,b]=np.vdot(F,block@F)
    gaussian=abs(np.linalg.det(alpha))**0.5
    return exact,gaussian

def main():
    rng=np.random.default_rng(7)
    errors=[]
    for _ in range(12):
        X=rng.normal(size=(6,6))
        A=0.12*(X-X.T)
        exact,gaussian=trial(A)
        errors.append(abs(exact-gaussian))
    print("trials:",len(errors))
    print("maximum absolute error:",max(errors))
    assert max(errors)<2e-13

if __name__=="__main__": main()
