#!/usr/bin/env python3
"""Finite-Fock-space cross-checks of the odd-sector blocking identities.

Two pair slots (four fermionic modes) are represented with Jordan-Wigner
operators. For 100 random slot probabilities and normalized incident packets,
compare (i) the incident state with the blocked-slot decomposition,
(ii) the excess total occupation with 1-2 sum_j q_j p_j, and
(iii) the occupation generating function with its closed form.
This is a numerical check of finite-dimensional identities, not a proof.
"""
import numpy as np


def creation_ops(n_modes):
    dim = 1 << n_modes
    ops = []
    for k in range(n_modes):
        op = np.zeros((dim, dim), dtype=complex)
        for state in range(dim):
            if not ((state >> k) & 1):
                sign = (-1) ** sum((state >> j) & 1 for j in range(k))
                op[state | (1 << k), state] = sign
        ops.append(op)
    return ops


def run(seed=2, trials=100):
    rng = np.random.default_rng(seed)
    max_state_residual = 0.0
    max_excess_residual = 0.0
    max_generator_residual = 0.0
    m, n_modes = 2, 4
    dim = 1 << n_modes
    create = creation_ops(n_modes)
    annih = [op.conj().T for op in create]
    vacuum = np.zeros(dim, dtype=complex)
    vacuum[0] = 1.0
    identity = np.eye(dim, dtype=complex)

    for _ in range(trials):
        p = rng.uniform(0.0, 0.95, size=m)
        Omega = vacuum.copy()
        pair_ops = [create[2*j] @ create[2*j+1] for j in range(m)]
        for j in range(m):
            Omega = (np.sqrt(1-p[j])*identity - np.sqrt(p[j])*pair_ops[j]) @ Omega
        Omega /= np.linalg.norm(Omega)

        c = [np.sqrt(1-p[j])*annih[2*j] + np.sqrt(p[j])*create[2*j+1]
             for j in range(m)]
        ct = [np.sqrt(1-p[j])*annih[2*j+1] - np.sqrt(p[j])*create[2*j]
              for j in range(m)]
        packet = rng.normal(size=2*m) + 1j*rng.normal(size=2*m)
        packet /= np.linalg.norm(packet)
        x, xt = packet[::2], packet[1::2]
        incident_creation = sum(
            (x[j]*c[j].conj().T + xt[j]*ct[j].conj().T for j in range(m)),
            np.zeros((dim, dim), dtype=complex))
        state = incident_creation @ Omega

        blocked_state = np.zeros(dim, dtype=complex)
        for j in range(m):
            one_particle = (x[j]*create[2*j] + xt[j]*create[2*j+1]) @ vacuum
            rest_operator = identity.copy()
            for l in range(m):
                if l != j:
                    rest_operator = (np.sqrt(1-p[l])*rest_operator
                                     - np.sqrt(p[l])*pair_ops[l] @ rest_operator)
            blocked_state += rest_operator @ one_particle
        max_state_residual = max(max_state_residual,
                                 np.linalg.norm(state-blocked_state))

        number = sum((create[k] @ annih[k] for k in range(n_modes)),
                    np.zeros((dim, dim), dtype=complex))
        excess_exact = (np.vdot(state, number @ state).real
                        - np.vdot(Omega, number @ Omega).real)
        q = np.abs(x)**2 + np.abs(xt)**2
        excess_formula = 1.0 - 2.0*np.dot(q, p)
        max_excess_residual = max(max_excess_residual,
                                  abs(excess_exact-excess_formula))

        z = rng.uniform(-1.0, 1.0)
        occupations = np.array([state_index.bit_count()
                               for state_index in range(dim)])
        exact_gf = np.vdot(state, np.diag(np.exp(z*occupations)) @ state)
        slot_gf = np.prod(1.0+(np.exp(2*z)-1.0)*p)
        odd_gf = np.exp(z)*slot_gf*np.sum(q/(1.0+(np.exp(2*z)-1.0)*p))
        max_generator_residual = max(max_generator_residual,
                                    abs(exact_gf-odd_gf))

    print(f"trials={trials}; seed={seed}; modes=4; slots=2")
    print(f"max blocked-state residual: {max_state_residual:.3e}")
    print(f"max excess-number residual: {max_excess_residual:.3e}")
    print(f"max generating-function residual: {max_generator_residual:.3e}")
    return max_state_residual, max_excess_residual, max_generator_residual


if __name__ == '__main__':
    run()
