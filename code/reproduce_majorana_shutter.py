#!/usr/bin/env python3
"""
Archival Verification & Reproduction Suite (v1.3.2) for:
"A Truncated Majorana Shutter: Channel-Resolved Statistics, Topological Vacuum
Orthogonality, and Pauli-Blocked Quasiparticle Depletion"

Scope note: These ten unit-test suites verify exact algebraic, operator,
ODE, and discrete-time lattice identities within the idealized multiplication
and finite-band models analyzed in the manuscript. They validate mathematical
consistency within those models rather than microscopic device realism.

Author: Ali Vahedi
License: MIT
Zenodo Archive: doi:10.5281/zenodo.24865834 (all versions)

Run:
    python3 reproduce_majorana_shutter.py
"""
import json
import numpy as np
from scipy import integrate, linalg
from scipy.linalg import solve_banded
from spectral_flow import build_two_edge_toeplitz

def smooth_ramp(x):
    ax = np.abs(x)
    out = np.zeros_like(ax)
    out[ax <= 1.0] = 1.0
    mask = (ax > 1.0) & (ax < 2.0)
    u = ax[mask] - 1.0
    out[mask] = 1.0 - 10*u**3 + 15*u**4 - 6*u**5
    return out

def compute_G_tanh(q_arr, dtheta, tau=1.0):
    T = 28.0 * tau
    t = np.linspace(-T, T, 3001)
    dt = t[1] - t[0]
    th = 0.5 * dtheta * (1.0 + np.tanh(t / tau))
    dth = 0.5 * dtheta / (tau * np.cosh(t / tau)**2)
    fp = -1j * dth * np.exp(-1j * th)
    fm =  1j * dth * np.exp( 1j * th)
    phase = np.exp(1j * np.outer(q_arr, t))
    return (phase @ fp) * dt, (phase @ fm) * dt

def solve_finite_width_contact_ode(g, W=1.0, N_steps=1600):
    """Independent RK4 integration of d_x [chi_R, chi_L]^T = m(x) sigma_x [chi_R, chi_L]^T."""
    L_box = 8.0 * W
    x = np.linspace(-L_box, L_box, N_steps + 1)
    dx = x[1] - x[0]
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    T = np.eye(2)
    def m_func(xv):
        return (g / (np.sqrt(np.pi) * W)) * np.exp(-(xv / W)**2)
    for i in range(N_steps):
        xm = 0.5 * (x[i] + x[i+1])
        k1 = m_func(x[i]) * (sx @ T)
        k2 = m_func(xm) * (sx @ (T + 0.5*dx*k1))
        k3 = m_func(xm) * (sx @ (T + 0.5*dx*k2))
        k4 = m_func(x[i+1]) * (sx @ (T + dx*k3))
        T = T + (dx/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    return np.array([
        [T[0,0] - T[0,1]*T[1,0]/T[1,1], T[0,1]/T[1,1]],
        [-T[1,0]/T[1,1],                 1.0/T[1,1]]
    ])

def lattice_pauli_depletion(dtheta, w, om0_tau=1e-3, N=65536, tau_dt=2.0):
    """Independent O(M log M) canonical antiperiodic time-lattice Bogoliubov check."""
    M = 2 * N
    j = np.arange(M)
    t = j + 0.5 - M / 2.0
    D = M / 2.0
    t_edge = -D / 2.0
    th = 0.5 * dtheta * (np.tanh((t - t_edge) / tau_dt) - np.tanh((t + t_edge) / tau_dt))
    cos_t, sin_t = np.cos(th), np.sin(th)
    twist = np.exp(-1j * np.pi * j / M)

    n_idx = np.arange(N)
    omega = (2.0 * np.pi / M) * (n_idx + 0.5)
    om0 = om0_tau / tau_dt
    j_edge = M / 4.0 - 0.5
    xi = (1.0 / np.sqrt(omega)) * np.exp(-0.5 * (np.log(omega / om0) / w)**2) * np.exp(1j * omega * j_edge)
    xi /= np.linalg.norm(xi)

    c = np.zeros(M, dtype=complex); c[:N] = xi
    psi_t = (twist * np.fft.fft(c)) / np.sqrt(M)

    def t2f_pos(ft):
        return (np.sqrt(M) * np.fft.ifft(np.conj(twist) * ft))[:N]

    aRR = t2f_pos(cos_t * psi_t)
    aLR = t2f_pos(-sin_t * psi_t)
    bRR = t2f_pos(cos_t * np.conj(psi_t))
    bLR = t2f_pos(-sin_t * np.conj(psi_t))
    norm_a = float(np.linalg.norm(aRR)**2 + np.linalg.norm(aLR)**2)
    norm_b = float(np.linalg.norm(bRR)**2 + np.linalg.norm(bLR)**2)
    assert abs(norm_a + norm_b - 1.0) < 1e-12
    dNR = float(np.linalg.norm(aRR)**2 - np.linalg.norm(bRR)**2)
    dNL = float(np.linalg.norm(aLR)**2 - np.linalg.norm(bLR)**2)
    return {"p_xi": norm_b, "Delta_NR": dNR, "Delta_NL": dNL, "Delta_Nq": dNR + dNL}

def jordan_wigner_ops(n_modes):
    dim = 1 << n_modes
    ops = []
    for k in range(n_modes):
        c = np.zeros((dim, dim), dtype=complex)
        for s in range(dim):
            if (s >> k) & 1:
                parity = bin(s & ((1 << k) - 1)).count("1")
                c[s ^ (1 << k), s] = -1.0 if (parity % 2) else 1.0
        ops.append(c)
    return ops

def run_all_tests():
    results = {"version": "1.3.1", "unit_tests": {}}

    # Test 1: Independent RK4 finite-width Gudermannian contact vs singular point-splitting
    contact_check = {}
    for g in [0.5, 1.0, 2.0, 5.0]:
        S_fw = solve_finite_width_contact_ode(g)
        th_gd = 2.0 * np.arctan(np.tanh(g / 2.0))
        R_gd = np.array([[np.cos(th_gd), np.sin(th_gd)], [-np.sin(th_gd), np.cos(th_gd)]])
        assert np.allclose(S_fw, R_gd, atol=1e-9)
        th_ps = 2.0 * np.arctan(g / 2.0)
        S_ps = np.linalg.solve(np.array([[1.0, -g/2.0], [g/2.0, 1.0]]),
                               np.array([[1.0, g/2.0], [-g/2.0, 1.0]]))
        R_ps = np.array([[np.cos(th_ps), np.sin(th_ps)], [-np.sin(th_ps), np.cos(th_ps)]])
        assert np.allclose(S_ps, R_ps, atol=1e-14)
        contact_check[f"g={g}"] = {"theta_fw_gd": float(th_gd), "theta_ps_2arctan": float(th_ps)}
    gp0, gm0 = compute_G_tanh(np.array([0.0]), -np.pi/2)
    assert abs(abs(gp0[0])**2 + abs(gm0[0])**2 - 4.0) < 1e-12
    results["contact_regularization_check"] = contact_check
    results["unit_tests"]["test1_finite_width_gd_and_point_splitting"] = "PASS"

    # Test 2: Mellin spectral normalization consistency
    mellin_check = {}
    for name, dth in [("pi/3", np.pi/3), ("pi/2", np.pi/2), ("2.5", 2.5)]:
        s = np.sin(dth / 2.0)
        mp, _ = integrate.quad(lambda k: (s**2 / np.cosh(np.pi*k)**2)/(2*np.pi), -15, 15)
        vp, _ = integrate.quad(lambda k: (s**2 / np.cosh(np.pi*k)**2)*(1 - s**2/np.cosh(np.pi*k)**2)/(2*np.pi), -15, 15)
        gb, _ = integrate.quad(lambda k: -np.log(1 - s**2/np.cosh(np.pi*k)**2)/(2*np.pi), -15, 15)
        cS, _ = integrate.quad(lambda k: (-(s**2/np.cosh(np.pi*k)**2)*np.log(max(1e-300, s**2/np.cosh(np.pi*k)**2))
                                          -(1 - s**2/np.cosh(np.pi*k)**2)*np.log(max(1e-300, 1 - s**2/np.cosh(np.pi*k)**2)))/(2*np.pi), -10, 10)
        assert abs(2*mp - (1 - np.cos(dth))/np.pi**2) < 1e-13
        assert abs(vp - (s**2 - (2/3)*s**4)/np.pi**2) < 1e-13
        assert abs(gb - (dth/(2*np.pi))**2) < 1e-13
        mellin_check[name] = {"C_qp": 2*mp, "kappa2_pair": vp, "gamma_bulk": gb, "c_S": cS}
    results["mellin_check"] = mellin_check
    results["unit_tests"]["test2_mellin_normalization"] = "PASS"

    # Test 3: Bogoliubov CAR & Odd-sector identity
    rng = np.random.default_rng(2026)
    d = 8
    H = rng.normal(size=(2*d, 2*d)); H = H - H.T
    O = linalg.expm(H)
    W = np.block([[np.eye(d), 1j*np.eye(d)], [np.eye(d), -1j*np.eye(d)]]) / np.sqrt(2)
    U = W @ O @ W.conj().T
    alpha, beta = U[:d, :d], U[:d, d:]
    assert np.allclose(alpha @ alpha.conj().T + beta @ beta.conj().T, np.eye(d), atol=1e-13)
    assert np.allclose(alpha @ beta.T + beta @ alpha.T, 0.0, atol=1e-13)
    xi = rng.normal(size=d) + 1j * rng.normal(size=d); xi /= np.linalg.norm(xi)
    assert abs((np.linalg.norm(alpha @ xi)**2 - np.linalg.norm(beta @ xi.conj())**2)
               - (1.0 - 2.0*np.linalg.norm(beta @ xi.conj())**2)) < 1e-14
    results["unit_tests"]["test3_bogoliubov_car_and_odd_sector"] = "PASS"

    # Test 4: Independent finite-lattice single-channel Fano factor F_{q,R} = 1 - (1/3)s^2
    fano_check = {}
    for name, dth in [("pi/2", np.pi/2), ("2.5", 2.5), ("pi", np.pi)]:
        s2 = np.sin(dth/2)**2
        rows = []
        for N in [256, 512]:
            M = 2 * N
            t = np.arange(M) + 0.5 - M/2.0
            D = M / 2.0
            th = 0.5 * dth * (np.tanh((t + D/2)/2.0) - np.tanh((t - D/2)/2.0))
            j = np.arange(M)[:, None]; n = np.arange(N)[None, :]
            U_pos = np.exp(-2j * np.pi * (j + 0.5) * (n + 0.5) / M) / np.sqrt(M)
            U_neg = U_pos.conj()
            c_t, s_t = np.cos(th), np.sin(th)
            a_RR = U_pos.conj().T @ (c_t[:, None] * U_pos)
            a_RL = U_pos.conj().T @ (s_t[:, None] * U_pos)
            b_RR = U_pos.conj().T @ (c_t[:, None] * U_neg)
            b_RL = U_pos.conj().T @ (s_t[:, None] * U_neg)
            n_RR = b_RR @ b_RR.conj().T + b_RL @ b_RL.conj().T
            F_RR = a_RR @ b_RR.T + a_RL @ b_RL.T
            mR = float(np.real(np.trace(n_RR)))
            t1 = float(np.real(np.trace(n_RR) - np.sum(np.abs(n_RR)**2)))
            t2 = float(np.sum(np.abs(F_RR)**2))
            rows.append((mR, t1, t2))
        dm = rows[1][0] - rows[0][0]
        dt1 = rows[1][1] - rows[0][1]
        dt2 = rows[1][2] - rows[0][2]
        FqR_num = (dt1 + dt2) / dm
        FqR_pred = 1.0 - (1.0/3.0) * s2
        assert abs(FqR_num - FqR_pred) < 5e-3
        fano_check[name] = {
            "F_pair": 1.0 - (2.0/3.0)*s2,
            "Fq_tot": 2.0*(1.0 - (2.0/3.0)*s2),
            "Fq_R_analytic": FqR_pred,
            "Fq_R_numeric": FqR_num,
            "Cov_RL_over_NR": float(np.cos(dth/2)**2),
        }
    results["fano_channel_check"] = fano_check
    results["unit_tests"]["test4_single_channel_fano_and_covariance"] = "PASS"

    # Test 5: Channel-resolved Pauli depletion (scale-invariant Mellin)
    chan_dep = {}
    for dth, w in [(2.0, 3.0), (2.5, 3.0), (2.5, 6.0), (np.pi, 3.0)]:
        a = dth / 2.0
        dNR, _ = integrate.quad(lambda k: (w/np.sqrt(np.pi))*np.exp(-(w*k)**2) * ((np.cos(a)**2 + np.sin(a)**2*np.tanh(np.pi*k))**2 - (np.sin(a)**2/np.cosh(np.pi*k))**2), -15, 15)
        dNL, _ = integrate.quad(lambda k: (w/np.sqrt(np.pi))*np.exp(-(w*k)**2) * ((np.sin(a)*np.cos(a)*(1 - np.tanh(np.pi*k)))**2 - (np.sin(a)*np.cos(a)/np.cosh(np.pi*k))**2), -15, 15)
        assert dNL >= -1e-14 and dNR + dNL < 0.0
        chan_dep[f"dth={dth:.2f}_w={w:.1f}"] = {"Delta_NR": dNR, "Delta_NL": dNL, "Delta_Nq": dNR + dNL}
    results["channel_resolved_depletion_IR"] = chan_dep
    results["unit_tests"]["test5_channel_resolved_pauli_depletion_IR"] = "PASS"

    # Test 6: Independent Zero vs Nyquist seam decomposition & smooth UV restoration
    def nyq_run(smooth_uv):
        rows = []
        for M in [4096, 8192, 16384]:
            N = M // 2; R = N / 4.0
            t = np.arange(M) + 0.5 - M / 2.0
            fR = smooth_ramp(t / R)
            th = (np.pi / 4.0) * (1.0 + np.tanh(t / 2.0))
            A2 = 2.0 * (np.abs(np.fft.fft(fR*np.cos(th))/M)**2 + np.abs(np.fft.fft(fR*np.sin(th))/M)**2)
            ks0, ksN = np.arange(1, N+1), np.arange(1, N)
            if not smooth_uv:
                k0 = float(0.5*np.sum(ks0*A2[ks0])); kN = float(0.5*np.sum(ksN*A2[M-ksN]))
            else:
                w = smooth_ramp(((np.arange(N)+0.5)/N)/0.35)
                Wp = np.convolve(w, w)
                k0 = float(0.5*np.sum(Wp[ks0-1]*A2[ks0])); kN = float(0.5*np.sum(Wp[M-ksN-1]*A2[M-ksN]))
            rows.append((M, k0, kN, k0 + kN))
        slope = (rows[-1][3] - rows[-2][3]) / np.log(2.0)
        return rows[-1], slope

    last_sh, sl_sh = nyq_run(False)
    last_sm, sl_sm = nyq_run(True)
    pred_BO = np.sin(np.pi/4)**2 / np.pi**2
    assert abs(sl_sh - 2*pred_BO) < 5e-4 and abs(sl_sm - pred_BO) < 5e-4 and last_sm[2] < 1e-6
    results["nyquist_seam_check"] = {
        "sharp_M16384": {"k2_0": last_sh[1], "k2_Nyq": last_sh[2], "slope": sl_sh, "pred_2BO": 2*pred_BO},
        "smooth_uv_M16384": {"k2_0": last_sm[1], "k2_Nyq": last_sm[2], "slope": sl_sm, "pred_BO": pred_BO},
    }
    results["unit_tests"]["test6_nyquist_seam_and_smooth_uv"] = "PASS"

    # Test 7: Independent spectral-flow check: site-centred (2*beta^2) vs half-site drift
    sf_check = {}
    for label, off in [("site_centred", 0.0), ("half_site", 0.5)]:
        T384 = build_two_edge_toeplitz(384, h=5.0, w=2.0, offset=off)
        T768 = build_two_edge_toeplitz(768, h=5.0, w=2.0, offset=off)
        sv384 = linalg.svdvals(T384); sv768 = linalg.svdvals(T768)
        nld384 = -np.sum(np.log(sv384)); nld768 = -np.sum(np.log(sv768))
        sf_check[label] = {
            "differenced_det_slope_384_768": float((nld768 - nld384) / np.log(2.0)),
            "sv_local_exp_384_768": float(-(np.log(sv768[-1]**2) - np.log(sv384[-1]**2)) / np.log(2.0)),
        }
    assert abs(sf_check["site_centred"]["differenced_det_slope_384_768"] - 2.0*(5.0/(2*np.pi))**2) < 0.005
    assert abs(sf_check["half_site"]["differenced_det_slope_384_768"] - 2.0*(5.0/(2*np.pi))**2) > 0.03
    results["spectral_flow_check"] = sf_check
    results["unit_tests"]["test7_spectral_flow_site_vs_halfsite"] = "PASS"

    # Test 8: Independent N=65536 discrete-time antiperiodic lattice check of Pauli depletion
    lat_dep = {
        "dth=2.5_w=3.0_N65536": lattice_pauli_depletion(2.5, 3.0, om0_tau=1e-3, N=65536),
        "dth=2.5_w=6.0_N65536": lattice_pauli_depletion(2.5, 6.0, om0_tau=1e-3, N=65536),
        "dth=pi_w=3.0_N65536":  lattice_pauli_depletion(np.pi, 3.0, om0_tau=1e-3, N=65536),
        "dth=pi_w=6.0_N65536":  lattice_pauli_depletion(np.pi, 6.0, om0_tau=1e-3, N=65536),
    }
    for v in lat_dep.values():
        assert v["Delta_Nq"] < -0.25 and v["Delta_NR"] < -0.30 and v["Delta_NL"] > 0.0
    results["lattice_pauli_depletion_N65536"] = lat_dep
    results["unit_tests"]["test8_independent_lattice_pauli_depletion"] = "PASS"

    # Test 9: Exact All-Orders Channel-to-Contact Operator Map (Theorem 7.1)
    # 9a. Full 16D Jordan-Wigner Fock space operator check: <0_b| exp(i xi Q_R/e) |0_b> == (cos xi)^{N_R}
    a0, a1, d0, d1 = jordan_wigner_ops(4)
    N_R_jw = a0.conj().T @ a0 + a1.conj().T @ a1
    Q_R_jw = 1j * (a0.conj().T @ d0 + a0 @ d0.conj().T + a1.conj().T @ d1 + a1 @ d1.conj().T)
    P_d0 = np.zeros((16, 4), dtype=complex)
    for s in range(4):
        P_d0[s, s] = 1.0
    N_R_sub = P_d0.conj().T @ N_R_jw @ P_d0
    assert np.linalg.norm(P_d0.conj().T @ (Q_R_jw @ Q_R_jw) @ P_d0 - N_R_sub) < 1e-14
    assert np.linalg.norm(P_d0.conj().T @ np.linalg.matrix_power(Q_R_jw, 4) @ P_d0 - (3*N_R_sub@N_R_sub - 2*N_R_sub)) < 1e-14
    max_jw_err = 0.0
    for xi_t in [0.3, 0.9, 1.4]:
        E_sub = P_d0.conj().T @ linalg.expm(1j * xi_t * Q_R_jw) @ P_d0
        target = np.diag([np.cos(xi_t)**bin(s).count("1") for s in range(4)])
        max_jw_err = max(max_jw_err, float(np.linalg.norm(E_sub - target)))
    assert max_jw_err < 1e-14
    # 9a-bis. Verify Corollary 7.1 (odd-sector electrical shot-noise quieting & defect-mode noise floor)
    vac16 = np.zeros(16, dtype=complex); vac16[0] = 1.0
    p_slot = 0.85
    Omega16 = np.sqrt(1.0 - p_slot) * vac16 - np.sqrt(p_slot) * (a0.conj().T @ a1.conj().T @ vac16)
    Psi_odd16 = (np.sqrt(1.0 - p_slot) * a0.conj().T + np.sqrt(p_slot) * a1) @ Omega16
    var_Q_vac = float(np.real(Omega16.conj() @ (Q_R_jw @ Q_R_jw) @ Omega16))
    var_Q_odd = float(np.real(Psi_odd16.conj() @ (Q_R_jw @ Q_R_jw) @ Psi_odd16))
    mean_Q_odd = float(np.real(Psi_odd16.conj() @ Q_R_jw @ Psi_odd16))
    assert abs(mean_Q_odd) < 1e-15 and abs((var_Q_odd - var_Q_vac) - (1.0 - 2.0 * p_slot)) < 1e-14
    Def16 = a0.conj().T @ vac16
    var_Q_def = float(np.real(Def16.conj() @ (Q_R_jw @ Q_R_jw) @ Def16))
    assert abs(var_Q_def - 1.0) < 1e-15

    # 9b. Finite antiperiodic lattice check of <e^{i xi Q_R/e}> == <(cos xi)^{N_R}>,
    #     kappa_4(Q_R) == 3 Var(N_R) - 2 <N_R>, and Cov(Q_R^2, Q_L^2) == Cov(N_R, N_L)
    N_c = 32; M_c = 2 * N_c
    t_c = np.arange(M_c) + 0.5 - M_c / 2.0
    D_c = M_c / 2.0
    j_c = np.arange(M_c)[:, None]; n_c = np.arange(N_c)[None, :]
    U_pos_c = np.exp(-2j * np.pi * (j_c + 0.5) * (n_c + 0.5) / M_c) / np.sqrt(M_c)
    U_neg_c = U_pos_c.conj()
    W_c = U_pos_c @ U_pos_c.conj().T

    contact_map_check = {"max_jw_fock_err": max_jw_err, "odd_sector_shot_noise_quieting_delta_varQ": float(var_Q_odd - var_Q_vac), "defect_mode_varQ_floor": var_Q_def, "lattice_checks": {}}
    for name, dth in [("pi/2", np.pi/2), ("2.5", 2.5)]:
        th_c = 0.5 * dth * (np.tanh((t_c + D_c/2)/2.0) - np.tanh((t_c - D_c/2)/2.0))
        ct, st = np.cos(th_c), np.sin(th_c)
        def blk(v):
            return U_pos_c.conj().T @ (v[:, None] * U_pos_c)
        aRR = blk(ct); aRL = blk(st)
        bRR = U_pos_c.conj().T @ (ct[:, None] * U_neg_c)
        bRL = U_pos_c.conj().T @ (st[:, None] * U_neg_c)
        alpha_c = np.block([[aRR, aRL], [-aRL, aRR]])
        beta_c  = np.block([[bRR, bRL], [-bRL, bRR]])
        n_out_c = beta_c @ beta_c.conj().T
        F_anom_c = alpha_c @ beta_c.T
        nRR = n_out_c[:N_c, :N_c]; FRR = F_anom_c[:N_c, :N_c]
        mNR = float(np.real(np.trace(nRR)))
        vNR = float(np.real(np.trace(nRR @ (np.eye(N_c) - nRR)) + np.sum(np.abs(FRR)**2)))
        vTot = float(np.real(np.trace(n_out_c @ (np.eye(2*N_c) - n_out_c)) + np.sum(np.abs(F_anom_c)**2)))
        cov_NL = 0.5 * (vTot - 2.0 * vNR)

        # Exact Cov(Q_R^2, Q_L^2) via 4-Majorana Wick contraction
        CRL = np.sin(th_c[:, None] - th_c[None, :]) * W_c
        cov_Q2 = float(np.real(-np.trace(CRL.T @ W_c @ CRL @ W_c.T) + np.trace(CRL.T @ W_c @ CRL @ W_c)))
        assert abs(cov_Q2 - cov_NL) < 1e-13

        # All-orders CF match <e^{i xi Q_R/e}> vs <(cos xi)^{N_R}>
        K_c = np.linalg.solve(alpha_c.conj().T, beta_c.T)
        I2N_c = np.eye(2*N_c)
        log_norm_c = 0.5 * np.linalg.slogdet(I2N_c + K_c.conj().T @ K_c)[1]
        max_cf_err = 0.0
        for xi_v in [0.2, 0.7, 1.2]:
            cx, sx = np.cos(xi_v), np.sin(xi_v)
            A3 = np.block([
                [blk(ct**2*cx + st**2), blk(ct*st*(cx-1)), blk(ct*sx)],
                [blk(ct*st*(cx-1)), blk(st**2*cx + ct**2), blk(st*sx)],
                [-blk(ct*sx), -blk(st*sx), np.eye(N_c)*cx]
            ])
            cf_contact = float(np.exp(0.5 * np.linalg.slogdet(A3)[1]))
            E_mat = np.diag(np.concatenate([np.full(N_c, cx), np.ones(N_c)]))
            cf_NR = float(np.exp(0.5 * np.linalg.slogdet(I2N_c + K_c.conj().T @ E_mat @ K_c @ E_mat)[1] - log_norm_c))
            max_cf_err = max(max_cf_err, abs(cf_contact - cf_NR))
        assert max_cf_err < 1e-13
        contact_map_check["lattice_checks"][name] = {
            "max_all_orders_cf_err": max_cf_err,
            "cov_Q2_minus_cov_NRL": float(abs(cov_Q2 - cov_NL)),
            "mean_NR": mNR,
            "3_VarNR_minus_2_meanNR": float(3*vNR - 2*mNR),
        }
    results["channel_to_contact_map_check"] = contact_map_check
    results["unit_tests"]["test9_exact_channel_to_contact_operator_map"] = "PASS"


    # Test 10: Independent real-space 1D tight-binding Hamiltonian check
    #          following McMillan, Frederiksen & Giedke (arXiv:2609.07820, Sep 2026)
    def run_mfg_leviton_benchmark(n=400, tau=4.0, n_steps=320, g_hop=1.0):
        H0 = np.zeros((n, n), dtype=float)
        idx = np.arange(n - 1)
        H0[idx, idx + 1] = -g_hop; H0[idx + 1, idx] = -g_hop
        _, evecs = linalg.eigh(H0)
        n_occ = n // 2
        V_occ, V_emp = evecs[:, :n_occ], evecs[:, n_occ:]
        diag_L = np.zeros(n, dtype=float); diag_L[:n_occ] = 1.0
        Tcut = n / (8.0 * g_hop)
        times = np.linspace(-Tcut, Tcut, n_steps + 1); dt = times[1] - times[0]
        states = V_occ.astype(complex)
        off_rhs = (0.5j * dt * g_hop) * np.ones(n - 1, dtype=complex)
        ab = np.zeros((3, n), dtype=complex)
        ab[0, 1:] = -0.5j * dt * g_hop; ab[2, :-1] = -0.5j * dt * g_hop
        for l in range(n_steps):
            t_mid = 0.5 * (times[l] + times[l + 1])
            dV = (2.0 * tau / (t_mid**2 + tau**2)) * diag_L
            rhs = (1.0 - 0.5j * dt * dV)[:, None] * states
            rhs[:-1] += off_rhs[:, None] * states[1:]
            rhs[1:]  += off_rhs[:, None] * states[:-1]
            ab[1, :] = 1.0 + 0.5j * dt * dV
            states = solve_banded((1, 1), ab, rhs)
        sv = linalg.svdvals(V_emp.conj().T @ states)
        pe = sv**2
        return {"n": n, "Ne": float(np.sum(pe)), "dNe": float(np.sqrt(np.sum(pe * (1.0 - pe)))),
                "top_eval": float(pe[0])}

    def run_realspace_tb_majorana_pauli(n=1600, dtheta=np.pi, tau=1.0, n_steps=960, g_hop=1.0, om0=0.012, w=2.5):
        H0 = np.zeros((n, n), dtype=float)
        idx = np.arange(n - 1)
        H0[idx, idx + 1] = -g_hop; H0[idx + 1, idx] = -g_hop
        evals, evecs = linalg.eigh(H0)
        n_occ = n // 2
        V_occ, V_emp = evecs[:, :n_occ], evecs[:, n_occ:]
        E_emp = evals[n_occ:]
        k_emp = np.arccos(-E_emp / (2.0 * g_hop))
        diag_L = np.zeros(n, dtype=float); diag_L[:n_occ] = 1.0
        Tcut = n / (8.0 * g_hop)
        times = np.linspace(-Tcut, Tcut, n_steps + 1); dt = times[1] - times[0]
        j_sites = np.arange(1, n + 1)
        c_E = (1.0 / np.sqrt(E_emp)) * np.exp(-0.5 * (np.log(E_emp / om0) / w)**2)
        phi_0 = np.exp(1j * np.outer(j_sites - n/2.0, k_emp)) @ c_E
        coeff_0 = V_emp.T @ phi_0; coeff_0 /= np.linalg.norm(coeff_0)
        xi_init = V_emp @ (coeff_0 * np.exp(1j * E_emp * Tcut))
        psi_p, psi_m = xi_init.copy(), xi_init.copy()
        off_rhs = (0.5j * dt * g_hop) * np.ones(n - 1, dtype=complex)
        ab_p = np.zeros((3, n), dtype=complex); ab_p[0, 1:] = -0.5j * dt * g_hop; ab_p[2, :-1] = -0.5j * dt * g_hop
        ab_m = ab_p.copy()
        for l in range(n_steps):
            t_mid = 0.5 * (times[l] + times[l + 1])
            dV = ((dtheta / (2.0 * tau)) / (np.cosh(t_mid / tau)**2)) * diag_L
            rhs_p = (1.0 - 0.5j * dt * dV) * psi_p
            rhs_p[:-1] += off_rhs * psi_p[1:]; rhs_p[1:] += off_rhs * psi_p[:-1]
            ab_p[1, :] = 1.0 + 0.5j * dt * dV
            psi_p = solve_banded((1, 1), ab_p, rhs_p)
            rhs_m = (1.0 + 0.5j * dt * dV) * psi_m
            rhs_m[:-1] += off_rhs * psi_m[1:]; rhs_m[1:] += off_rhs * psi_m[:-1]
            ab_m[1, :] = 1.0 - 0.5j * dt * dV
            psi_m = solve_banded((1, 1), ab_m, rhs_m)
        a_p, b_p = V_emp.conj().T @ psi_p, V_occ.conj().T @ psi_p
        a_m, b_m = V_emp.conj().T @ psi_m, V_occ.conj().T @ psi_m
        a_11, a_21 = 0.5 * (a_p + a_m), -0.5j * (a_p - a_m)
        b_11, b_21 = 0.5 * (b_p + b_m), -0.5j * (b_p - b_m)
        assert abs(np.linalg.norm(a_11)**2 + np.linalg.norm(a_21)**2 + np.linalg.norm(b_11)**2 + np.linalg.norm(b_21)**2 - 1.0) < 1e-12
        dN1 = float(np.linalg.norm(a_11)**2 - np.linalg.norm(b_11)**2)
        dN2 = float(np.linalg.norm(a_21)**2 - np.linalg.norm(b_21)**2)
        return {"n": n, "dtheta": float(dtheta), "p_xi": float(np.linalg.norm(b_11)**2 + np.linalg.norm(b_21)**2),
                "Delta_N1": dN1, "Delta_N2": dN2, "Delta_Nq": dN1 + dN2}

    mfg_bench = run_mfg_leviton_benchmark(n=400, tau=4.0, n_steps=320)
    assert abs(mfg_bench["Ne"] - 1.0) < 5e-3 and mfg_bench["dNe"] < 0.05 and mfg_bench["top_eval"] > 0.999
    tb_pi = run_realspace_tb_majorana_pauli(n=1600, dtheta=np.pi, tau=1.0, n_steps=960)
    tb_25 = run_realspace_tb_majorana_pauli(n=1600, dtheta=2.5, tau=1.0, n_steps=960)
    assert tb_pi["Delta_Nq"] < -0.05 and tb_pi["Delta_N1"] < -0.08 and tb_pi["Delta_N2"] > 0.0
    assert tb_25["Delta_N1"] < -0.05 and tb_25["Delta_N2"] > 0.0
    results["realspace_tight_binding_mfg_check"] = {
        "mfg_leviton_n400": mfg_bench,
        "two_majorana_chain_n1600_dth_pi": tb_pi,
        "two_majorana_chain_n1600_dth_2p5": tb_25,
    }
    results["unit_tests"]["test10_realspace_tight_binding_hamiltonian_mfg"] = "PASS"

    with open("verification_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("ALL 10 ARCHIVAL UNIT-TEST SUITES PASSED.")
    return results

if __name__ == "__main__":
    run_all_tests()
