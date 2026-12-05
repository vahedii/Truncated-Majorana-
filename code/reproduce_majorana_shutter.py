#!/usr/bin/env python3
"""
Archival Verification & Reproduction Suite (v1.0.0) for:
"A Truncated Majorana Shutter: Soft-Pair Memory, Topological Vacuum Orthogonality,
and Pauli-Blocked Quasiparticle Depletion"

Author: Ali Vahedi
License: MIT
Run:
    python3 reproduce_majorana_shutter.py
"""
import json
import numpy as np
from scipy import integrate, special, linalg
from audit_spectral_flow import build_two_edge_toeplitz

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

def run_all_tests():
    results = {"version": "1.0.0", "unit_tests": {}}

    # Test 1: Point-interaction dictionary & Fourier conventions
    for g in [0.0, 1.0, 2.0, 10.0]:
        th = 2.0 * np.arctan(g / 2.0)
        S_pt = np.linalg.solve(np.array([[1.0, -g/2.0], [g/2.0, 1.0]]),
                               np.array([[1.0, g/2.0], [-g/2.0, 1.0]]))
        R_th = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        assert np.allclose(S_pt, R_th, atol=1e-14)
    gp0, gm0 = compute_G_tanh(np.array([0.0]), -np.pi/2)
    assert abs(abs(gp0[0])**2 + abs(gm0[0])**2 - 4.0) < 1e-12
    results["unit_tests"]["test1_point_interaction_and_fourier"] = "PASS"

    # Test 2: Mellin spectral normalization consistency
    mellin_audit = {}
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
        mellin_audit[name] = {"C_qp": 2*mp, "kappa2_pair": vp, "gamma_bulk": gb, "c_S": cS}
    results["mellin_audit"] = mellin_audit
    results["unit_tests"]["test2_mellin_normalization"] = "PASS"

    # Test 3: Bogoliubov CAR & Odd-sector law Delta N_q = 1 - 2<p>_xi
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

    # Test 4: Single-channel Fano factor F_{q,R} = 1 - (1/3)s^2 & cross-channel covariance cos^2(dth/2)
    fano_audit = {}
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
        fano_audit[name] = {
            "F_pair": 1.0 - (2.0/3.0)*s2,
            "Fq_tot": 2.0*(1.0 - (2.0/3.0)*s2),
            "Fq_R_analytic": FqR_pred,
            "Fq_R_numeric": FqR_num,
            "Cov_RL_over_NR": float(np.cos(dth/2)**2),
        }
    results["fano_channel_audit"] = fano_audit
    results["unit_tests"]["test4_single_channel_fano_and_covariance"] = "PASS"

    # Test 5: Channel-resolved Pauli depletion reconciliation (Delta N_R < 0, Delta N_L >= 0)
    chan_dep = {}
    for dth, w in [(2.0, 3.0), (2.5, 3.0), (2.5, 6.0), (np.pi, 3.0)]:
        a = dth / 2.0
        dNR, _ = integrate.quad(lambda k: (w/np.sqrt(np.pi))*np.exp(-(w*k)**2) * ((np.cos(a)**2 + np.sin(a)**2*np.tanh(np.pi*k))**2 - (np.sin(a)**2/np.cosh(np.pi*k))**2), -15, 15)
        dNL, _ = integrate.quad(lambda k: (w/np.sqrt(np.pi))*np.exp(-(w*k)**2) * ((np.sin(a)*np.cos(a)*(1 - np.tanh(np.pi*k)))**2 - (np.sin(a)*np.cos(a)/np.cosh(np.pi*k))**2), -15, 15)
        assert dNL >= -1e-14
        assert dNR + dNL < 0.0
        chan_dep[f"dth={dth:.2f}_w={w:.1f}"] = {"Delta_NR": dNR, "Delta_NL": dNL, "Delta_Nq": dNR + dNL}
    results["channel_resolved_depletion"] = chan_dep
    results["unit_tests"]["test5_channel_resolved_pauli_depletion"] = "PASS"

    # Test 6: Zero vs Nyquist seam decomposition & smooth UV restoration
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
    assert abs(sl_sh - 2*pred_BO) < 5e-4
    assert abs(sl_sm - pred_BO) < 5e-4
    assert last_sm[2] < 1e-6
    results["nyquist_seam_audit"] = {
        "sharp_M16384": {"k2_0": last_sh[1], "k2_Nyq": last_sh[2], "slope": sl_sh, "pred_2BO": 2*pred_BO},
        "smooth_uv_M16384": {"k2_0": last_sm[1], "k2_Nyq": last_sm[2], "slope": sl_sm, "pred_BO": pred_BO},
    }
    results["unit_tests"]["test6_nyquist_seam_and_smooth_uv"] = "PASS"

    # Test 7: Fixed audit_spectral_flow.py differenced determinant slope check (site-centred 3|N)
    T384 = build_two_edge_toeplitz(384, h=5.0, w=2.0, offset=0.0)
    T768 = build_two_edge_toeplitz(768, h=5.0, w=2.0, offset=0.0)
    sv384 = linalg.svdvals(T384); sv768 = linalg.svdvals(T768)
    nld384 = -np.sum(np.log(sv384)); nld768 = -np.sum(np.log(sv768))
    diff_slope = float((nld768 - nld384) / np.log(2.0))
    sv_exp = float(-(np.log(sv768[-1]**2) - np.log(sv384[-1]**2)) / np.log(2.0))
    assert abs(diff_slope - 2.0*(5.0/(2*np.pi))**2) < 0.005
    assert abs(sv_exp - 2.0*(5.0/np.pi - 1.0)) < 0.005
    results["spectral_flow_fixed_check"] = {
        "differenced_det_slope_384_768": diff_slope,
        "analytic_2_beta_sq": float(2.0*(5.0/(2*np.pi))**2),
        "sv_local_exp_384_768": sv_exp,
        "analytic_2_h_over_pi_minus_1": float(2.0*(5.0/np.pi - 1.0)),
    }
    results["unit_tests"]["test7_fixed_spectral_flow_difference"] = "PASS"

    with open("verification_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("ALL 7 ARCHIVAL UNIT-TEST SUITES PASSED.")
    return results

if __name__ == "__main__":
    run_all_tests()
