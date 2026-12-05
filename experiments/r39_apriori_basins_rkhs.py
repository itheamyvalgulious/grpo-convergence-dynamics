#!/usr/bin/env python3
"""
verify_p3.py — Verification script for P3:
  1. Purely A Priori Criteria Replacing Intermediate Trajectory Assumptions
  2. Infinite-Context Clustered/Heterogeneous-Feature Anti-Learning Basins & Sharp M_Lambda Analysis
  3. Infinite-Dimensional RKHS Nonparametric Policy Flow & Continuous-Context/Infinite-Action Binary Collapse

All symbolic identities, 50-digit interval certificates (mpmath.iv), closed-form integrals,
random stress tests, and ODE/PDE trajectories are verified here with exit code 0.
"""

import sys
import math
from fractions import Fraction
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.special import erf, comb
from scipy.integrate import dblquad, solve_ivp
from scipy.optimize import brentq, minimize_scalar


def softmax(z):
    z_shift = z - np.max(z)
    ez = np.exp(z_shift)
    return ez / np.sum(ez)


# ==============================================================================
# SECTION S1: Problem 1 — Purely A Priori Criteria (Q^P, PL, W2.5', Lindeberg L)
# ==============================================================================
def run_s1():
    print("=" * 78)
    print("SECTION S1: Purely A Priori Gradient-Relatedness, PL, W2.5' & Lindeberg (L)")
    print("=" * 78)

    rng = np.random.default_rng(20261204)

    # S1a: Infinite-context NPG P(theta) = F(theta)^+ global gradient-relatedness
    n_quad = 32
    q_nodes, q_weights = np.polynomial.legendre.leggauss(n_quad)
    q_nodes = 0.5 * (q_nodes + 1.0)
    q_weights = 0.5 * q_weights

    M, d, G = 4, 3, 4
    kappa_G = 1.0 - 1.0 / G
    psi_star = np.array([1.2, -0.9, 0.7])

    base_A = np.array([
        [1.0, 0.0, -0.5],
        [-0.5, 1.0, 0.2],
        [0.3, -0.8, 0.9],
        [-0.8, -0.2, -0.6],
    ])
    mod_B = np.array([
        [0.3, -0.2, 0.1],
        [-0.2, 0.4, -0.3],
        [0.1, 0.2, 0.4],
        [-0.2, -0.4, -0.2],
    ])

    def get_phi_q(q):
        return base_A + np.sin(2.0 * np.pi * q) * mod_B + 0.25 * np.cos(np.pi * q)

    def get_b_q(q):
        return np.array([0.2 * q, -0.3 * q**2, 0.1 * np.sin(3 * q), 0.0])

    q_fine = np.linspace(0.0, 1.0, 2001)
    R_span = max(
        0.5 * (np.max(get_phi_q(q) @ psi_star) - np.min(get_phi_q(q) @ psi_star))
        for q in q_fine
    )
    c_prior_npg_pop = kappa_G / R_span
    c_prior_npg_samp = kappa_G / R_span

    configs = np.array(np.meshgrid(*([np.arange(M)] * G), indexing="ij")).reshape(G, -1).T

    min_ratio_pop = np.inf
    min_ratio_samp = np.inf
    max_id_err = 0.0

    for trial in range(300):
        scale = 6.0 if trial >= 100 else 1.5
        theta = rng.uniform(-scale, scale, size=d)
        F_mat = np.zeros((d, d))
        grad_J = np.zeros(d)
        drift_pop = np.zeros(d)
        drift_samp = np.zeros(d)
        int_sig = 0.0
        int_sig2 = 0.0

        for q, wq in zip(q_nodes, q_weights):
            Phi_q = get_phi_q(q)
            bq = get_b_q(q)
            rq = Phi_q @ psi_star + 50.0 * np.tan(1.2 * q)
            pi_q = softmax(Phi_q @ theta + bq)
            bar_phi = pi_q @ Phi_q
            S_q = Phi_q - bar_phi
            Jq = float(pi_q @ rq)
            xq = rq - Jq
            sig_q = float(np.sqrt(max(pi_q @ (xq**2), 0.0)))
            Fq = (S_q.T * pi_q) @ S_q
            gJq = S_q.T @ (pi_q * xq)

            F_mat += wq * Fq
            grad_J += wq * gJq
            int_sig += wq * sig_q
            int_sig2 += wq * (sig_q**2)
            if sig_q > 1e-15:
                drift_pop += wq * kappa_G * (gJq / sig_q)

            if trial < 40:
                probs = np.prod(pi_q[configs], axis=1)
                R_cfg = rq[configs]
                R_bar = np.mean(R_cfg, axis=1, keepdims=True)
                R_diff = R_cfg - R_bar
                s_cfg = np.sqrt(np.mean(R_diff**2, axis=1))
                mask = s_cfg > 1e-14
                S_cfg = S_q[configs[mask]]
                weights_cfg = (R_diff[mask] / (G * s_cfg[mask, None]))[:, :, None]
                g_cfg = np.sum(weights_cfg * S_cfg, axis=1)
                eg_samp = probs[mask] @ g_cfg
                drift_samp += wq * eg_samp

        F_pinv = np.linalg.pinv(F_mat, rcond=1e-12)
        norm_gJ_F2 = float(grad_J @ F_pinv @ grad_J)
        Q_pop = float(grad_J @ F_pinv @ drift_pop)
        max_id_err = max(max_id_err, abs(norm_gJ_F2 - int_sig2), abs(Q_pop - kappa_G * int_sig))
        min_ratio_pop = min(min_ratio_pop, Q_pop / (c_prior_npg_pop * norm_gJ_F2))

        if trial < 40:
            Q_samp = float(grad_J @ F_pinv @ drift_samp)
            min_ratio_samp = min(min_ratio_samp, Q_samp / (c_prior_npg_samp * norm_gJ_F2))

    assert max_id_err < 1e-12
    assert min_ratio_pop >= 1.0 - 1e-12
    assert min_ratio_samp >= 1.0 - 1e-12
    print(f"[S1a] Infinite-context NPG a priori bound: R_span={R_span:.6f}, c_prior={c_prior_npg_pop:.6f}")
    print(f"      Exact identity max_err={max_id_err:.3e}; Pop min(LHS/RHS)={min_ratio_pop:.6f} >= 1; "
          f"Sample-Std (G=4, delta=0) min(LHS/RHS)={min_ratio_samp:.6f} >= 1 [PASS]")

    # S1b: Euclidean Kantorovich-Sylvester hyperbolic criterion & Infinite-context 2-ray conic sharp bound
    R_Theta = 0.6
    theta0 = np.zeros(d)
    L_max_prior = max(
        np.max((get_phi_q(q) @ theta0 + get_b_q(q))) - np.min((get_phi_q(q) @ theta0 + get_b_q(q)))
        + R_Theta * max(np.linalg.norm(get_phi_q(q)[a] - get_phi_q(q)[ap]) for a in range(M) for ap in range(M))
        for q in q_fine
    )
    pi_min_prior = 1.0 / (1.0 + (M - 1) * np.exp(L_max_prior))
    pi_max_prior = np.exp(L_max_prior) / (np.exp(L_max_prior) + M - 1)

    Sigma_unif_bar = np.zeros((d, d))
    v_r_min = np.inf
    for q, wq in zip(q_nodes, q_weights):
        Phi_q = get_phi_q(q)
        Phi_c = Phi_q - np.mean(Phi_q, axis=0, keepdims=True)
        Sigma_unif_bar += wq * (Phi_c.T @ Phi_c) / M
        rq = Phi_q @ psi_star
        v_r_min = min(v_r_min, float(np.mean((rq - np.mean(rq)) ** 2)))

    eigs_Sig = np.linalg.eigvalsh(Sigma_unif_bar)
    lam_F_min_prior = M * pi_min_prior * eigs_Sig[0]
    lam_F_max_prior = M * pi_max_prior * eigs_Sig[-1]
    kappa_F_prior = lam_F_max_prior / lam_F_min_prior

    min_loewner_lb = np.inf
    min_loewner_ub = np.inf
    for _ in range(200):
        u_dir = rng.normal(size=d)
        u_dir /= np.linalg.norm(u_dir)
        th = theta0 + (rng.uniform(0, 1) ** (1.0 / d)) * R_Theta * u_dir
        F_mat = np.zeros((d, d))
        for q, wq in zip(q_nodes, q_weights):
            Phi_q = get_phi_q(q)
            pi_q = softmax(Phi_q @ th + get_b_q(q))
            S_q = Phi_q - pi_q @ Phi_q
            F_mat += wq * ((S_q.T * pi_q) @ S_q)
        min_loewner_lb = min(min_loewner_lb, np.min(np.linalg.eigvalsh(F_mat - M * pi_min_prior * Sigma_unif_bar)))
        min_loewner_ub = min(min_loewner_ub, np.min(np.linalg.eigvalsh(M * pi_max_prior * Sigma_unif_bar - F_mat)))
    assert min_loewner_lb >= -1e-14 and min_loewner_ub >= -1e-14
    print(f"[S1b] A priori Fisher sandwich: pi_min={pi_min_prior:.5f}, pi_max={pi_max_prior:.5f}, "
          f"kappa_F_prior={kappa_F_prior:.4f}, min_eig_slack=({min_loewner_lb:.2e}, {min_loewner_ub:.2e}) [PASS]")

    min_ks_margin = np.inf
    for _ in range(2000):
        kap_F = rng.uniform(1.1, 6.0)
        K_F = ((np.sqrt(kap_F) + 1.0) / (np.sqrt(kap_F) - 1.0)) ** 2
        w_min = rng.uniform(0.2, 2.0)
        kap_w = rng.uniform(1.0, 0.98 * K_F)
        w_max = kap_w * w_min
        c0 = (K_F * w_min - w_max) / (K_F - 1.0)
        f_eigs = np.array([1.0, rng.uniform(1.0, kap_F), kap_F])
        F_diag = np.diag(f_eigs)
        Q_orth, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        H_mat = Q_orth @ np.diag([w_min, rng.uniform(w_min, w_max), w_max]) @ Q_orth.T
        sym_part = 0.5 * (F_diag @ (H_mat - c0 * np.eye(3)) + (H_mat - c0 * np.eye(3)) @ F_diag)
        min_ks_margin = min(min_ks_margin, float(np.min(np.linalg.eigvalsh(sym_part))))
    assert min_ks_margin >= -1e-13
    print(f"      2,000 Kantorovich-Sylvester hyperbolic trials min_eig={min_ks_margin:.3e} >= 0 [PASS]")

    min_conic_slack = np.inf
    for _ in range(2000):
        vartheta = rng.uniform(0.05, 0.48 * np.pi)
        w_min = rng.uniform(0.3, 1.5)
        if vartheta <= 0.25 * np.pi:
            kap = rng.uniform(1.0, 50.0)
            c0 = w_min
        else:
            K_th = ((np.tan(vartheta) + 1.0) / (np.tan(vartheta) - 1.0)) ** 2
            kap = rng.uniform(1.0, 0.98 * K_th)
            c0 = (K_th * w_min - kap * w_min) / (K_th - 1.0)
        w_max = kap * w_min
        N_ctx = 50
        perp = rng.normal(size=(N_ctx, 4))
        perp /= np.linalg.norm(perp, axis=1, keepdims=True)
        angs = rng.uniform(0.0, vartheta, size=N_ctx)
        mags = rng.exponential(size=N_ctx)
        g_ctx = mags[:, None] * np.hstack([np.cos(angs)[:, None], np.sin(angs)[:, None] * perp])
        ws = rng.uniform(w_min, w_max, size=N_ctx)
        mu_c = rng.dirichlet(np.ones(N_ctx))
        g_bar = mu_c @ g_ctx
        g_tilde = (mu_c * ws) @ g_ctx
        slack = float(g_bar @ g_tilde - c0 * (g_bar @ g_bar))
        min_conic_slack = min(min_conic_slack, slack)

    vt_sharp = np.pi / 3.0
    K_th_sharp = ((np.tan(vt_sharp) + 1.0) / (np.tan(vt_sharp) - 1.0)) ** 2
    kap_viol = 16.0
    u_plus = np.array([np.cos(vt_sharp), np.sin(vt_sharp)])
    u_minus = np.array([np.cos(vt_sharp), -np.sin(vt_sharp)])
    M_p, M_m = 1.0 / np.sqrt(kap_viol), 1.0
    Q_viol = float((M_p * u_plus + M_m * u_minus) @ (kap_viol * M_p * u_plus + M_m * u_minus))
    assert min_conic_slack >= -1e-13 and Q_viol < 0.0
    print(f"      2,000 Conic 2-Ray trials min_slack={min_conic_slack:.3e} >= 0; "
          f"sharpness witness (vartheta=pi/3, K_th={K_th_sharp:.4f}, kap=16) gives Q={Q_viol:.6f} < 0 [PASS]")

    # S1c: A priori Compatible-Transfer chi^2 PL inequality (alpha = 1/2 exact realizable & alpha = 1 misspecified)
    J_star = 0.0
    Delta_gap = np.inf
    for q, wq in zip(q_nodes, q_weights):
        rq = get_phi_q(q) @ psi_star
        rq_sorted = np.sort(rq)
        J_star += wq * rq_sorted[-1]
        Delta_gap = min(Delta_gap, float(rq_sorted[-1] - rq_sorted[-2]))
    mu_gd_npg_half = np.sqrt(pi_min_prior * Delta_gap)
    mu_gd_euc_half = np.sqrt(lam_F_min_prior) * mu_gd_npg_half

    min_pl_npg_ratio = np.inf
    min_pl_euc_ratio = np.inf
    for _ in range(200):
        u_dir = rng.normal(size=d)
        u_dir /= np.linalg.norm(u_dir)
        th = theta0 + (rng.uniform(0, 1) ** (1.0 / d)) * R_Theta * u_dir
        F_mat = np.zeros((d, d))
        grad_J = np.zeros(d)
        J_val = 0.0
        for q, wq in zip(q_nodes, q_weights):
            Phi_q = get_phi_q(q)
            rq = Phi_q @ psi_star
            pi_q = softmax(Phi_q @ th + get_b_q(q))
            S_q = Phi_q - pi_q @ Phi_q
            Jq = float(pi_q @ rq)
            J_val += wq * Jq
            F_mat += wq * ((S_q.T * pi_q) @ S_q)
            grad_J += wq * (S_q.T @ (pi_q * (rq - Jq)))
        gap = max(J_star - J_val, 1e-15)
        norm_F = float(np.sqrt(grad_J @ np.linalg.pinv(F_mat) @ grad_J))
        norm_2 = float(np.linalg.norm(grad_J))
        min_pl_npg_ratio = min(min_pl_npg_ratio, norm_F / (mu_gd_npg_half * np.sqrt(gap)))
        min_pl_euc_ratio = min(min_pl_euc_ratio, norm_2 / (mu_gd_euc_half * np.sqrt(gap)))
    assert min_pl_npg_ratio >= 1.0 - 1e-12 and min_pl_euc_ratio >= 1.0 - 1e-12
    print(f"[S1c] A priori Compatible-Transfer PL (alpha=1/2): Delta_gap={Delta_gap:.5f}, "
          f"mu_gd_NPG={mu_gd_npg_half:.5f} (min_ratio={min_pl_npg_ratio:.4f}), "
          f"mu_gd_Euc={mu_gd_euc_half:.5f} (min_ratio={min_pl_euc_ratio:.4f}) [PASS]")

    # S1d: Unconditional Lindeberg (L) in exact log-odds coordinates z = logit(1 - eps) (zero float underflow!)
    # Recall z_{i+1} = z_i + 2*eta*c_i, and log(eps_{i+1}) - log(eps_i) = log(1 + e^{z_i}) - log(1 + e^{z_{i+1}})
    G_L = 8
    eta_L = 0.02
    n_paths = 200
    X_vals = np.array([np.sqrt(m * (G_L - m)) / G_L for m in range(G_L + 1)])
    m_grid = np.arange(G_L + 1)
    binom_c = comb(G_L, m_grid)[None, :]

    def sim_log_martingale(mode, n_steps, delta_s=0.0):
        # Initialize at eps_0 = 0.05 -> z_0 = log((1-0.05)/0.05) = log(19)
        z = np.full(n_paths, np.log(19.0))
        max_dM = np.zeros(n_paths)
        quad_var = np.zeros(n_paths)
        sum_eps = np.zeros(n_paths)
        for _ in range(n_steps):
            # eps = 1 / (1 + e^z), computed overflow-safely:
            eps = np.where(z > 50.0, np.exp(-np.minimum(z, 700.0)), 1.0 / (1.0 + np.exp(z)))
            sum_eps += eps
            # For large z > 40, only m=0 (prob ~ 1 - G*e^{-z}) and m=1 (prob ~ G*e^{-z}) occur!
            probs = np.zeros((n_paths, G_L + 1))
            mask_small = z <= 40.0
            if np.any(mask_small):
                es = eps[mask_small, None]
                probs[mask_small] = binom_c * (es ** m_grid[None, :]) * ((1.0 - es) ** (G_L - m_grid[None, :]))
            if np.any(~mask_small):
                p1 = np.where(z[~mask_small] < 700.0, G_L * np.exp(-z[~mask_small]), 0.0)
                probs[~mask_small, 0] = 1.0 - p1
                probs[~mask_small, 1] = p1

            if mode == "S":
                c_mat = np.broadcast_to(X_vals[None, :], (n_paths, G_L + 1))
            elif mode == "P_delta":
                sig_p = np.sqrt(eps * (1.0 - eps) + delta_s**2)[:, None]
                c_mat = (X_vals[None, :] ** 2) / sig_p
            else:  # P0 exact in log-space: 1/sqrt(eps*(1-eps)) = (1 + e^z) * e^{-z/2} = e^{z/2} + e^{-z/2}!
                inv_sig = np.exp(0.5 * np.minimum(z, 700.0)) + np.exp(-0.5 * z)
                c_mat = (X_vals[None, :] ** 2) * inv_sig[:, None]

            z_next_mat = z[:, None] + 2.0 * eta_L * c_mat
            # Exact log(eps' / eps) = log(1 + e^{-z}) - 2*eta*c - log(1 + e^{-z'})
            # Note log(1 + e^z) - log(1 + e^{z'}) = z - z' + log(1 + e^{-z}) - log(1 + e^{-z'})
            dlog_mat = -2.0 * eta_L * c_mat + np.log1p(np.exp(-z[:, None])) - np.log1p(np.exp(-np.minimum(z_next_mat, 700.0)))
            mean_dlog = np.sum(probs * dlog_mat, axis=1)
            var_dlog = np.sum(probs * ((dlog_mat - mean_dlog[:, None]) ** 2), axis=1)
            quad_var += var_dlog

            # Sample categorical m_draw from probs row-wise
            u_rand = rng.uniform(0.0, 1.0, size=n_paths)[:, None]
            cdf = np.cumsum(probs, axis=1)
            m_draw = np.argmax(u_rand <= cdf, axis=1)
            dlog_real = dlog_mat[np.arange(n_paths), m_draw]
            max_dM = np.maximum(max_dM, np.abs(dlog_real - mean_dlog))
            z = z + 2.0 * eta_L * c_mat[np.arange(n_paths), m_draw]

        ratios = max_dM / np.sqrt(np.maximum(quad_var, 1e-300))
        return float(np.median(ratios)), float(np.median(np.sqrt(quad_var))), float(np.median(sum_eps))

    r_S_1k, _, _ = sim_log_martingale("S", 1000)
    r_S_8k, sq_S, se_S = sim_log_martingale("S", 8000)
    r_Pd_8k, sq_Pd, _ = sim_log_martingale("P_delta", 8000, delta_s=0.05)
    r_P0_8k, sq_P0, _ = sim_log_martingale("P0", 8000)
    r_P0_1k, _, _ = sim_log_martingale('P0', 1000)
    r_Pd_1k, _, _ = sim_log_martingale('P_delta', 1000, delta_s=0.05)
    assert r_S_8k < r_S_1k and r_S_8k < 0.10 and r_Pd_8k < r_Pd_1k and r_Pd_8k < 0.20 and r_P0_8k > r_P0_1k and r_P0_8k > 0.35
    print(f"[S1d] Exact log-space Lindeberg (L) test max|dM|/sqrt(<M>_n) at n=8000 (G=8, eta=0.02):")
    print(f"      (S)-class (delta=0): ratio drops {r_S_1k:.4f} (n=1k) -> {r_S_8k:.4f} (n=8k), sum_eps={se_S:.2f} ~ log n [HOLDS]")
    print(f"      (P)-class (delta=0.05): ratio drops {r_Pd_1k:.4f} (n=1k) -> {r_Pd_8k:.4f} (n=8k) (sqrt(<M>_n)={sq_Pd:.3f}) [HOLDS]")
    print(f"      (P)-class (delta=0, exact log-space): median ratio stays O(1): {r_P0_1k:.4f} (n=1k) -> {r_P0_8k:.4f} (n=8k) > 0.30 (sqrt(<M>_n)={sq_P0:.3f}) [GENUINE FAILURE VERIFIED]")


# ==============================================================================
# SECTION S2: Problem 2 — Sharp Replacement of sqrt(1.05) & Infinite-Context Basins
# ==============================================================================
def gamma_star_1d(m):
    if m == 2:
        return 7.0 / (4.0 * np.sqrt(3.0))
    us = np.linspace(1.0 / m, 1.0, 500001)
    v = (1.0 - us) / (m - 1)
    s2 = us**2 + (m - 1) * (v**2)
    s3 = us**3 + (m - 1) * (v**3)
    return float(np.max(np.sqrt((1.0 + 2.0 * s2 + s3) / ((1.0 + s2) ** 2))))


def Gamma_profile(mu, use_exact_m=True):
    mu_rest = np.asarray(mu[1:], dtype=float)
    m = len(mu_rest)
    norm2 = float(np.linalg.norm(mu_rest))
    cos_th = min(1.0, max(0.0, float(np.sum(mu_rest)) / (np.sqrt(m) * norm2)))
    sin_th = np.sqrt(max(0.0, 1.0 - cos_th**2))
    g_m = gamma_star_1d(m) if use_exact_m else np.sqrt((15.0 + 7.0 * np.sqrt(7.0)) / 32.0)
    if cos_th >= 1.0 / g_m:
        return cos_th + np.sqrt(g_m**2 - 1.0) * sin_th
    return g_m


def run_s2():
    print("\n" + "=" * 78)
    print("SECTION S2: Sharp Analysis of sqrt(1.05) & Infinite-Context Anti-Learning Basins")
    print("=" * 78)

    # S2a: SymPy exact SOS identity verification for m = 2, 3, 4, 5
    for m_val in [2, 3, 4, 5]:
        s_vars = sp.symbols(f"s1:{m_val+1}", nonnegative=True)
        y_exprs = [sc**2 / m_val for sc in s_vars]
        lhs_poly = (
            sp.sqrt(m_val) * (1 + sum(yc**2 for yc in y_exprs))
            - sum((sc / sp.sqrt(m_val)) * (1 + sc**2 / m_val) for sc in s_vars)
            + sp.Rational(m_val - 1, 2) / sp.sqrt(m_val) * (sum(y_exprs) - 1)
        )
        rhs_poly = (1 / (2 * sp.sqrt(m_val) * m_val)) * sum(
            (sc - 1) ** 2 * (2 * sc**2 + 2 * sc + m_val + 1) for sc in s_vars
        )
        diff_sos = sp.simplify(sp.expand(lhs_poly - rhs_poly))
        assert diff_sos == 0
    # Also verify exact factored derivative dS3/dt = -(1-w)^2 * (2*t*(1-w) + 3*w) / 2 < 0 (t=1/k, w=sqrt((S2-t)/(1-t)))
    t_sym, s_sym, w_sym = sp.symbols("t s w", positive=True)
    S3_sym = 3 * t_sym * s_sym - 2 * t_sym**2 + (1 - 2 * t_sym) / sp.sqrt(1 - t_sym) * (s_sym - t_sym) ** sp.Rational(3, 2)
    dS3_dt_w = sp.simplify(sp.diff(S3_sym, t_sym).subs(s_sym, t_sym + w_sym**2 * (1 - t_sym)))
    assert sp.simplify(dS3_dt_w + sp.Rational(1, 2) * (1 - w_sym) ** 2 * (2 * t_sym * (1 - w_sym) + 3 * w_sym)) == 0
    print("[S2a] SymPy exact SOS identity (m=2..5) & 1D-reduction derivative -(1-w)^2*(2t(1-w)+3w)/2 verified (residual == 0) [PASS]")

    # S2b: 50-digit mpmath.iv interval certification of gamma_star(2), gamma_inf, and profile-aware basin gains
    mp.mp.dps = 55
    mp.iv.dps = 55
    g2_iv = mp.iv.mpf(7) / (mp.iv.mpf(4) * mp.iv.sqrt(3))
    ginf_iv = mp.iv.sqrt((mp.iv.mpf(15) + mp.iv.mpf(7) * mp.iv.sqrt(7)) / mp.iv.mpf(32))
    sqrt105_iv = mp.iv.sqrt(mp.iv.mpf("1.05"))
    assert g2_iv < ginf_iv < sqrt105_iv
    print("[S2b] 50-digit interval constants:")
    print(f"      gamma_star(2) = 7/(4*sqrt(3))          in {g2_iv}")
    print(f"      gamma_inf     = sqrt((15+7*sqrt(7))/32) in {ginf_iv}")
    print(f"      old constant  = sqrt(1.05)              in {sqrt105_iv}")

    pools = [
        ("K3_witness", [0.5, 0.3, 0.2]),
        ("K4_wide", [0.5, 0.2, 0.15, 0.15]),
        ("K4_sym", [0.4, 0.2, 0.2, 0.2]),
        ("K5_wide", [0.4, 0.16, 0.15, 0.15, 0.14]),
        ("K5_sym", [0.38, 0.155, 0.155, 0.155, 0.155]),
    ]
    print("      Pool comparison (old eps_crit^(a) with sqrt(1.05) vs new zero-opt algebraic Gamma_inf & exact-m Gamma_m):")
    for name, mu in pools:
        mu0 = mu[0]
        norm2 = np.linalg.norm(mu[1:])
        M_old = np.sqrt(1.05) * norm2
        eps_old = (mu0 - M_old) / (mu0 - 0.5 * M_old)
        M_alg = Gamma_profile(mu, use_exact_m=False) * norm2
        eps_alg = (mu0 - M_alg) / (mu0 - 0.5 * M_alg)
        M_ex = Gamma_profile(mu, use_exact_m=True) * norm2
        eps_ex = (mu0 - M_ex) / (mu0 - 0.5 * M_ex)
        assert eps_ex >= eps_alg > eps_old > 0
        print(f"        {name:10s}: old={eps_old:.6f} -> alg_Gamma_inf={eps_alg:.6f} -> sharp_Gamma_m={eps_ex:.6f}")

    # S2c: Infinite-context Q = [0, 1] partitioned into M clusters Q_c with unbounded/singular R(q) > 0,
    # heterogeneous feature perturbations ||delta_phi(q,a)||_2 <= Delta_phi, and biases |delta_b(q,a)| <= Delta_b
    rng = np.random.default_rng(314159)

    max_pop_pert_ratio = 0.0
    for _ in range(5000):
        M_t = int(rng.choice([3, 4, 5]))
        d_t = M_t
        mu_rest = rng.uniform(0.05, 0.25, size=M_t - 1)
        mu0 = np.linalg.norm(mu_rest) * rng.uniform(1.05, 1.8)
        tot = mu0 + np.sum(mu_rest)
        mu = np.concatenate([[mu0 / tot], mu_rest / tot])
        mu0 = mu[0]
        norm2 = float(np.linalg.norm(mu[1:]))

        alpha = rng.uniform(0.8, 1.5)
        Phi0 = np.sqrt(alpha) * np.eye(M_t) + rng.normal(scale=0.04, size=(M_t, d_t)) + 5.0  # test large shift invariance!
        G0 = Phi0 @ Phi0.T
        P_perp = np.eye(M_t) - np.ones((M_t, M_t)) / M_t
        pos_eigs = np.sort(np.linalg.eigvalsh(P_perp @ G0 @ P_perp))[1:]
        G0_perp_norm = float(pos_eigs[-1])

        Delta_phi = rng.uniform(0.0, 0.015)
        Delta_b = rng.uniform(0.0, 0.03)
        R_Th = rng.uniform(0.5, 2.0)
        theta = rng.normal(size=d_t)
        theta = theta / max(np.linalg.norm(theta), 1.0) * R_Th * rng.uniform(0.1, 1.0)
        b0 = rng.normal(scale=0.5, size=M_t)

        bar_pi = softmax(Phi0 @ theta + b0)
        bar_eps = float(1.0 - bar_pi[0])
        if bar_eps < 1e-9 or bar_eps > 0.99:
            continue
        bar_y = bar_pi[1:] / bar_eps
        bar_S2 = float(np.sum(bar_y**2))
        u_bar = np.concatenate([[1.0], -bar_y])

        N_sub = 6
        drift_actual = np.zeros(d_t)
        for c in range(M_t):
            for _s in range(N_sub):
                R_q = 10.0 ** rng.uniform(-4.0, 6.0)
                r0_q = rng.uniform(-100.0, 100.0)
                dphi_q = rng.normal(size=(M_t, d_t))
                dphi_q = dphi_q / np.maximum(np.linalg.norm(dphi_q, axis=1, keepdims=True), 1.0) * Delta_phi * rng.uniform(0, 1, size=(M_t, 1))
                db_q = rng.uniform(-Delta_b, Delta_b, size=M_t)
                Phi_q = Phi0 + dphi_q
                pi_q = softmax(Phi_q @ theta + b0 + db_q)
                rq = r0_q + np.eye(M_t)[c] * R_q
                Jq = float(pi_q @ rq)
                sig_q = float(np.sqrt(max(pi_q @ ((rq - Jq) ** 2), 1e-30)))
                S_q = Phi_q - pi_q @ Phi_q
                u_q = (S_q.T @ (pi_q * (rq - Jq))) / sig_q
                drift_actual += (mu[c] / N_sub) * (2.0 / 3.0) * u_q

        g_actual = (1.0 - bar_eps) / np.sqrt(bar_eps) * float((Phi0.T @ u_bar) @ drift_actual)

        T_bar = float(np.sum(mu[1:] * np.sqrt(bar_y / (1.0 - bar_eps * bar_y))))
        C_bar = mu0 * np.sqrt(1.0 - bar_eps) + bar_eps * T_bar
        v_hat = np.empty(M_t)
        v_hat[0] = mu0 * np.sqrt(1.0 - bar_eps) - (1.0 - bar_eps) * T_bar
        v_hat[1:] = mu[1:] * np.sqrt(bar_y / (1.0 - bar_eps * bar_y)) - bar_y * C_bar
        g_ref = (2.0 / 3.0) * (1.0 - bar_eps) * float(u_bar @ G0 @ v_hat)

        hat_Delta = 2.0 * (R_Th * Delta_phi + Delta_b)
        eta_b = np.exp(hat_Delta) - 1.0
        kap_2b = np.exp(2.0 * hat_Delta) - 1.0
        C_bias = eta_b * (mu0 + np.sqrt(2.0 * (M_t - 1.0) / M_t) * norm2) + np.exp(hat_Delta) * kap_2b * (mu0 + norm2)
        C_score = 2.0 * Delta_phi * (mu0 * np.exp(1.5 * hat_Delta) + np.sqrt((M_t - 1.0) / M_t) * np.exp(hat_Delta) * norm2)
        rhs_bound = (2.0 / 3.0) * (1.0 + bar_S2) * np.sqrt(1.0 - bar_eps) * (
            G0_perp_norm * C_bias + np.sqrt(G0_perp_norm) * C_score
        )
        if rhs_bound > 1e-15:
            max_pop_pert_ratio = max(max_pop_pert_ratio, abs(g_actual - g_ref) / rhs_bound)

    assert max_pop_pert_ratio <= 1.0 + 1e-12
    print(f"[S2c] 5,000 random infinite-context Pop-Std (Delta_phi, Delta_b, wild R(q)) trials: "
          f"max(|g - g_ref|/bound) = {max_pop_pert_ratio:.6f} <= 1.0 [PASS]")

    min_samp_margin = np.inf
    for _ in range(3000):
        M_t = int(rng.choice([3, 4]))
        G_t = int(rng.choice([2, 3, 4]))
        d_t = M_t
        mu_rest = rng.uniform(0.18, 0.23, size=M_t - 1)
        mu0 = np.max(mu_rest) * rng.uniform(1.25, 1.8)
        tot = mu0 + np.sum(mu_rest)
        mu = np.concatenate([[mu0 / tot], mu_rest / tot])
        mu0 = mu[0]
        mu_max = float(np.max(mu[1:]))

        Phi0 = np.eye(M_t) + rng.normal(scale=0.02, size=(M_t, d_t))
        G0 = Phi0 @ Phi0.T
        P_perp = np.eye(M_t) - np.ones((M_t, M_t)) / M_t
        pos_eigs = np.sort(np.linalg.eigvalsh(P_perp @ G0 @ P_perp))[1:]
        alpha_eff = 0.5 * (pos_eigs[0] + pos_eigs[-1])
        E0_norm = 0.5 * (pos_eigs[-1] - pos_eigs[0])
        G0_perp_norm = float(pos_eigs[-1])

        Delta_phi = rng.uniform(0.0, 0.008)
        Delta_b = rng.uniform(0.0, 0.015)
        R_Th = 1.0
        hat_Delta = 2.0 * (R_Th * Delta_phi + Delta_b)

        A_ctx = np.sqrt(G_t - 1.0) * (
            alpha_eff * (mu0 * np.exp(-2 * hat_Delta) - mu_max * np.exp(2 * hat_Delta))
            - E0_norm * mu0 * np.exp(2 * hat_Delta)
            - 2.0 * Delta_phi * np.sqrt((M_t - 1.0) / M_t * G0_perp_norm) * (mu0 + mu_max) * np.exp(2 * hat_Delta)
        )
        if A_ctx <= 0.0:
            continue
        B_ctx = (
            2.0 * (G_t - 1.0) * np.sqrt(G_t - 1.0) * np.sinh(2 * hat_Delta) * (
                alpha_eff * mu_max * np.exp(2 * hat_Delta)
                + E0_norm * mu0 * np.exp(2 * hat_Delta)
                + 2.0 * Delta_phi * np.sqrt((M_t - 1.0) / M_t * G0_perp_norm) * (mu0 + mu_max) * np.exp(2 * hat_Delta)
            )
            + 0.5 * G_t * (G_t - 1.0) * np.exp(4 * hat_Delta) * (
                alpha_eff * mu_max
                + np.sqrt(2.0) * E0_norm * (0.5 * mu0 + mu_max)
                + 2.0 * Delta_phi * np.sqrt((M_t - 1.0) / M_t * G0_perp_norm) * (mu0 + 2.0 * mu_max)
            )
        )

        theta = rng.normal(size=d_t)
        theta = theta / max(np.linalg.norm(theta), 1.0) * R_Th * rng.uniform(0.1, 1.0)
        b0 = np.array([rng.uniform(1.0, 3.0)] + list(rng.uniform(-0.5, 0.5, size=M_t - 1)))
        bar_pi = softmax(Phi0 @ theta + b0)
        bar_eps = float(1.0 - bar_pi[0])
        if bar_eps <= 1e-8 or bar_eps >= 0.95 * np.exp(-2 * hat_Delta):
            continue
        bar_y = bar_pi[1:] / bar_eps
        bar_S2 = float(np.sum(bar_y**2))
        u_bar = np.concatenate([[1.0], -bar_y])

        N_sub = 3
        drift_samp = np.zeros(d_t)
        m_arr = np.arange(1, G_t)
        bc_arr = comb(G_t, m_arr) * np.sqrt(m_arr * (G_t - m_arr)) / G_t
        for c in range(M_t):
            for _s in range(N_sub):
                dphi_q = rng.normal(size=(M_t, d_t))
                dphi_q = dphi_q / np.maximum(np.linalg.norm(dphi_q, axis=1, keepdims=True), 1.0) * Delta_phi * rng.uniform(0, 1, size=(M_t, 1))
                db_q = rng.uniform(-Delta_b, Delta_b, size=M_t)
                Phi_q = Phi0 + dphi_q
                pi_q = softmax(Phi_q @ theta + b0 + db_q)
                S_q = Phi_q - pi_q @ Phi_q
                pq = pi_q[c]
                if 1e-15 < pq < 1.0 - 1e-15:
                    w_m = float(np.sum(bc_arr * (pq**m_arr) * ((1.0 - pq) ** (G_t - m_arr))))
                    drift_samp += (mu[c] / N_sub) * (w_m / (1.0 - pq)) * S_q[c]

        dot_bar_eps = -bar_eps * (1.0 - bar_eps) * float((Phi0.T @ u_bar) @ drift_samp)
        rhs_upper = -(bar_eps**2) * (1.0 - bar_eps) * (1.0 + bar_S2) * (
            A_ctx * ((1.0 - np.exp(2 * hat_Delta) * bar_eps) ** (G_t - 1)) - B_ctx * bar_eps
        )
        min_samp_margin = min(min_samp_margin, float(rhs_upper - dot_bar_eps))

    assert min_samp_margin >= -1e-12
    print(f"      3,000 random infinite-context Sample-Std trials: min(RHS - dot_bar_eps) = {min_samp_margin:.3e} >= 0 [PASS]")

    # ODE Test 1: Zero initialization theta(0) = 0 + ZERO base bias (uniform initial policy pi(0) = (1/3,1/3,1/3)!)
    mu_unif0 = np.array([0.60, 0.20, 0.20])
    M_Lam_unif0 = 0.20 * np.sqrt(2.0)
    eps_crit_unif0 = (0.60 - M_Lam_unif0) / (0.60 - 0.5 * M_Lam_unif0)
    assert eps_crit_unif0 > 2.0 / 3.0

    gq_x, gq_w = np.polynomial.legendre.leggauss(8)
    gq_x = 0.5 * (gq_x + 1.0)
    gq_w = 0.5 * gq_w
    Delta_b_ode = 0.01

    def pop_inf_ode(t, th):
        out = np.zeros(3)
        for c in range(3):
            for xk, wk in zip(gq_x, gq_w):
                db = Delta_b_ode * np.array([0.0, np.sin(2 * np.pi * (xk + 0.3 * c)), np.cos(2 * np.pi * (xk - 0.2 * c))])
                pi_q = softmax(th + db)
                pq = pi_q[c]
                if 1e-30 < pq < 1.0 - 1e-15:
                    sig = np.sqrt(pq * (1.0 - pq))
                    R_q = (0.2 if c == 0 else 10.0) * (xk ** (-1.0 / 3.0))
                    rq = np.eye(3)[c] * R_q
                    Jq = float(pi_q @ rq)
                    u_q = (pi_q * (rq - Jq)) / (R_q * sig)
                    out += mu_unif0[c] * wk * (2.0 / 3.0) * u_q
        return out

    sol_pop0 = solve_ivp(pop_inf_ode, [0.0, 2000.0], np.zeros(3), rtol=1e-9, atol=1e-12)
    bar_pi_end = softmax(sol_pop0.y[:, -1])
    bar_eps_end = 1.0 - bar_pi_end[0]
    J_true_0 = (0.60 * 0.2 * 1.5) * (1.0 / 3.0) + (0.20 * 10.0 * 1.5) * (1.0 / 3.0) * 2
    J_true_end = (0.60 * 0.2 * 1.5) * bar_pi_end[0] + (0.20 * 10.0 * 1.5) * (bar_pi_end[1] + bar_pi_end[2])
    assert bar_eps_end < 5e-5 and J_true_end < 0.25 < J_true_0
    print(f"      [Zero-Init + Unbiased Pop-Std ODE from theta(0)=0]: bar_eps(0)=0.666667 < eps_crit={eps_crit_unif0:.6f} "
          f"-> bar_eps(2000)={bar_eps_end:.3e}, t^2*eps={2000**2*bar_eps_end:.2f}, J drops {J_true_0:.4f} -> {J_true_end:.4f} [PASS]")

    # ODE Test 2: Infinite-context Sample-Std (G=4) BEYOND (H): mu = (0.36, 0.22, 0.21, 0.21) from theta(0)=0
    mu_s4 = np.array([0.36, 0.22, 0.21, 0.21])
    assert mu_s4[0] ** 2 < np.sum(mu_s4[1:] ** 2) and mu_s4[0] > np.max(mu_s4[1:])
    G_s4 = 4
    Phi0_s4 = np.eye(4) + np.array([
        [0.0, 0.02, -0.01, 0.01],
        [0.02, 0.0, 0.01, -0.02],
        [-0.01, 0.01, 0.0, 0.02],
        [0.01, -0.02, 0.02, 0.0],
    ])
    G0_s4 = Phi0_s4 @ Phi0_s4.T
    P4 = np.eye(4) - 0.25 * np.ones((4, 4))
    pe4 = np.sort(np.linalg.eigvalsh(P4 @ G0_s4 @ P4))[1:]
    alp4 = 0.5 * (pe4[0] + pe4[-1])
    E4 = 0.5 * (pe4[-1] - pe4[0])
    Delta_b_s4 = 0.01
    hat_D4 = 2.0 * Delta_b_s4
    A4 = np.sqrt(G_s4 - 1.0) * (alp4 * (mu_s4[0] * np.exp(-2 * hat_D4) - 0.22 * np.exp(2 * hat_D4)) - E4 * mu_s4[0] * np.exp(2 * hat_D4))
    B4 = (
        2.0 * (G_s4 - 1.0) * np.sqrt(G_s4 - 1.0) * np.sinh(2 * hat_D4) * (alp4 * 0.22 + E4 * mu_s4[0]) * np.exp(2 * hat_D4)
        + 0.5 * G_s4 * (G_s4 - 1.0) * np.exp(4 * hat_D4) * (alp4 * 0.22 + np.sqrt(2.0) * E4 * (0.5 * mu_s4[0] + 0.22))
    )
    eps1_s4 = brentq(lambda e: e / ((1.0 - np.exp(2 * hat_D4) * e) ** (G_s4 - 1)) - A4 / B4, 0.0, 0.99 * np.exp(-2 * hat_D4))
    beta_thresh = np.log(3.0 * (1.0 - eps1_s4) / eps1_s4)
    beta_prior = beta_thresh + 0.08
    b0_s4 = np.array([beta_prior, 0.0, 0.0, 0.0])
    bar_eps0_s4 = 1.0 - softmax(b0_s4)[0]
    assert bar_eps0_s4 < eps1_s4

    x4, w4 = np.polynomial.legendre.leggauss(4)
    x4 = 0.5 * (x4 + 1.0)
    w4 = 0.5 * w4
    m_arr4 = np.arange(1, G_s4)
    bc_arr4 = comb(G_s4, m_arr4) * np.sqrt(m_arr4 * (G_s4 - m_arr4)) / G_s4

    def samp_inf_ode_exact(t, th):
        out = np.zeros(4)
        for c in range(4):
            for xk, wk in zip(x4, w4):
                db = Delta_b_s4 * np.cos(2 * np.pi * (xk + 0.25 * c * np.arange(4)))
                pi_q = softmax(Phi0_s4 @ th + b0_s4 + db)
                S_q = Phi0_s4 - pi_q @ Phi0_s4
                pq = pi_q[c]
                if 1e-15 < pq < 1.0 - 1e-15:
                    w_m = float(np.sum(bc_arr4 * (pq**m_arr4) * ((1.0 - pq) ** (G_s4 - m_arr4))))
                    out += mu_s4[c] * wk * (w_m / (1.0 - pq)) * S_q[c]
        return out

    sol_s4 = solve_ivp(samp_inf_ode_exact, [0.0, 3000.0], np.zeros(4), rtol=1e-9, atol=1e-11)
    bar_eps_s4_end = 1.0 - softmax(Phi0_s4 @ sol_s4.y[:, -1] + b0_s4)[0]
    C_minus_s4 = (1.0 - bar_eps0_s4) * (4.0 / 3.0) * (
        A4 * ((1.0 - np.exp(2 * hat_D4) * bar_eps0_s4) ** (G_s4 - 1)) - B4 * bar_eps0_s4
    )
    ub_env_s4 = 1.0 / (1.0 / bar_eps0_s4 + C_minus_s4 * 3000.0)
    assert bar_eps_s4_end <= ub_env_s4
    print(f"      [Zero-Init Sample-Std Beyond-(H) ODE]: mu={mu_s4}, eps1_samp={eps1_s4:.6f}, beta_thresh={beta_thresh:.4f}")
    print(f"        From theta(0)=0 (bar_eps(0)={bar_eps0_s4:.6f}) -> bar_eps(3000)={bar_eps_s4_end:.6e} <= 1/t_UB={ub_env_s4:.6e} [PASS]")

    # ODE Test 3: Unbounded-theta bifurcation floor when Delta_phi > 0
    Phi0_2d = np.array([[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    delta_f = 0.15
    Phis_bif = [(1.0 + delta_f) * Phi0_2d, (1.0 - delta_f) * Phi0_2d, (1.0 - delta_f) * Phi0_2d]
    mu_bif = np.array([0.60, 0.20, 0.20])

    def bif_rhs(t, th):
        dth = np.zeros(2)
        for c in range(3):
            pi_q = softmax(Phis_bif[c] @ th)
            pq = pi_q[c]
            sig = np.sqrt(pq * (1.0 - pq))
            S_q = Phis_bif[c] - pi_q @ Phis_bif[c]
            dth += (2.0 / 3.0) * mu_bif[c] * pq * S_q[c] / sig
        return dth

    sol_bif = solve_ivp(bif_rhs, [0.0, 5000.0], np.array([2.0, 2.0]), rtol=1e-10, atol=1e-12)
    th_eq = sol_bif.y[:, -1]
    rhs_eq_norm = float(np.linalg.norm(bif_rhs(0.0, th_eq)))
    eps_eq = [float(1.0 - softmax(Phis_bif[c] @ th_eq)[0]) for c in range(3)]
    assert rhs_eq_norm < 1e-11 and 1e-5 < min(eps_eq) < max(eps_eq) < 1e-2
    print(f"      [Delta_phi>0 Unbounded-theta Bifurcation Certificate]: th*={np.round(th_eq, 5)}, "
          f"||F(th*)||_2={rhs_eq_norm:.3e}, trapped at anti-learning floor eps*={[round(e, 6) for e in eps_eq]} > 0 [PASS]")


# ==============================================================================
# SECTION S3: Problem 3 — Infinite-Dimensional RKHS & Binary Collapse from theta(0)=0
# ==============================================================================
def I_box_rbf(L, ell):
    return np.sqrt(2.0 * np.pi) * ell * L * erf(L / (np.sqrt(2.0) * ell)) - 2.0 * (ell**2) * (1.0 - np.exp(-(L**2) / (2.0 * ell**2)))


def gamma_A_rbf(ell_A):
    return (
        0.5 * np.sqrt(2.0 * np.pi) * ell_A * erf(np.sqrt(2.0) / ell_A)
        - 1.5 * (ell_A**2) * (1.0 - np.exp(-2.0 / (ell_A**2)))
        + 0.5 * (ell_A**4) * (1.0 - (1.0 + 2.0 / (ell_A**2)) * np.exp(-2.0 / (ell_A**2)))
    )


def run_s3():
    print("\n" + "=" * 78)
    print("SECTION S3: Infinite-Dimensional RKHS Policy Flow & Zero-Init Binary Collapse")
    print("=" * 78)

    ell = 0.8
    ell_A = 0.6
    G_rkhs = 4
    kappa_G = 1.0 - 1.0 / G_rkhs
    sig_star = 1.0 / np.sqrt(3.0)

    I1 = I_box_rbf(1.0, ell)
    Ic = 0.5 * I_box_rbf(2.0, ell) - I1
    gA = gamma_A_rbf(ell_A)

    I1_q, _ = dblquad(lambda y, x: np.exp(-((x - y) ** 2) / (2.0 * ell**2)), 0.0, 1.0, 0.0, 1.0)
    Ic_q, _ = dblquad(lambda y, x: np.exp(-((x - y) ** 2) / (2.0 * ell**2)), 0.0, 1.0, -1.0, 0.0)
    gA_q, _ = dblquad(lambda y, x: 0.75 * x * y * np.exp(-((x - y) ** 2) / (2.0 * ell_A**2)), -1.0, 1.0, -1.0, 1.0)
    assert max(abs(I1 - I1_q), abs(Ic - Ic_q), abs(gA - gA_q)) < 1e-14

    mu_plus, mu_minus = 0.75, 0.25
    R_plus, R_minus = 1.0, 20.0
    Q_rbf_closed = kappa_G * sig_star * gA * (
        R_plus * mu_plus * (mu_plus * I1 - mu_minus * Ic)
        + R_minus * mu_minus * (mu_minus * I1 - mu_plus * Ic)
    )
    assert Q_rbf_closed < 0.0

    lim_theory = kappa_G * sig_star * gA * (R_plus * (mu_plus**2) + R_minus * (mu_minus**2))
    ell_tiny = 1e-4
    I1_t = I_box_rbf(1.0, ell_tiny)
    Ic_t = 0.5 * I_box_rbf(2.0, ell_tiny) - I1_t
    Q_tiny = kappa_G * sig_star * gA * (
        R_plus * mu_plus * (mu_plus * I1_t - mu_minus * Ic_t)
        + R_minus * mu_minus * (mu_minus * I1_t - mu_plus * Ic_t)
    )
    scaled_Q_tiny = Q_tiny / (np.sqrt(2.0 * np.pi) * ell_tiny)
    assert abs(scaled_Q_tiny - lim_theory) / lim_theory < 5e-4
    print(f"[S3a] Gaussian RBF RKHS (d=inf, Q=[-1,1], A=[-1,1], ell={ell}, ell_A={ell_A}):")
    print(f"      I1={I1:.10f}, I_cross={Ic:.10f}, gamma_A={gA:.10f}, crit mu+/mu-={I1/Ic:.6f}")
    print(f"      At mu=({mu_plus},{mu_minus}), R=({R_plus},{R_minus}): exact Q^{{H_k}}(0) = {Q_rbf_closed:.8f} < 0")
    print(f"      Vanishing-bandwidth limit ell={ell_tiny}: Q/(sqrt(2pi)*ell) = {scaled_Q_tiny:.6f} -> {lim_theory:.6f} > 0 [PASS]")

    Nq_pde, Na_pde = 24, 20
    xg_h, wg_h = np.polynomial.legendre.leggauss(Nq_pde // 2)
    q_pts = np.concatenate([0.5 * (xg_h - 1.0), 0.5 * (xg_h + 1.0)])
    mu_weights = np.concatenate([0.5 * wg_h * mu_minus, 0.5 * wg_h * mu_plus])
    s_vec = np.concatenate([-np.ones(Nq_pde // 2), np.ones(Nq_pde // 2)])
    R_vec = np.concatenate([np.full(Nq_pde // 2, R_minus), np.full(Nq_pde // 2, R_plus)])

    a_pts, a_w = np.polynomial.legendre.leggauss(Na_pde)
    nu_weights = 0.5 * a_w

    KQ_mat = np.exp(-((q_pts[:, None] - q_pts[None, :]) ** 2) / (2.0 * ell**2))
    KA_mat = np.exp(-((a_pts[:, None] - a_pts[None, :]) ** 2) / (2.0 * ell_A**2))
    r_mat = (R_vec * s_vec)[:, None] * a_pts[None, :]

    def rkhs_pde_rhs(t, f_flat):
        F = f_flat.reshape(Nq_pde, Na_pde)
        ef = np.exp(F - np.max(F, axis=1, keepdims=True))
        pi = ef / (ef @ nu_weights)[:, None]
        Jq = np.sum(pi * r_mat * nu_weights[None, :], axis=1)
        x_mat = r_mat - Jq[:, None]
        sig_q = np.sqrt(np.sum(pi * (x_mat**2) * nu_weights[None, :], axis=1))
        W_mat = (mu_weights / sig_q)[:, None] * x_mat * pi * nu_weights[None, :]
        return (kappa_G * (KQ_mat @ W_mat @ KA_mat.T)).ravel()

    def eval_J_rkhs(f_flat):
        F = f_flat.reshape(Nq_pde, Na_pde)
        ef = np.exp(F - np.max(F, axis=1, keepdims=True))
        pi = ef / (ef @ nu_weights)[:, None]
        Jq = np.sum(pi * r_mat * nu_weights[None, :], axis=1)
        return float(mu_weights @ Jq)

    df0 = rkhs_pde_rhs(0.0, np.zeros(Nq_pde * Na_pde)).reshape(Nq_pde, Na_pde)
    dJ0_pde = float(np.sum(mu_weights[:, None] * r_mat * df0 * nu_weights[None, :]))
    assert abs(dJ0_pde - Q_rbf_closed) < 1e-13
    sol_pde = solve_ivp(rkhs_pde_rhs, [0.0, 8.0], np.zeros(Nq_pde * Na_pde), rtol=1e-9, atol=1e-11)
    J_vals_pde = [eval_J_rkhs(sol_pde.y[:, i]) for i in range(sol_pde.y.shape[1])]
    assert abs(J_vals_pde[0]) < 1e-15 and J_vals_pde[-1] < -0.15 and J_vals_pde[1] < J_vals_pde[0]
    print(f"      RKHS PDE trajectory from f_0==0: dJ/dt|_0={dJ0_pde:.8f} (err={abs(dJ0_pde-Q_rbf_closed):.2e}), "
          f"J(0)=0.0 -> J(8.0)={J_vals_pde[-1]:.6f} (initial anti-learning drop confirmed!) [PASS]")

    # S3b: Infinite-dimensional Periodic Cosine / Sobolev Mercer Kernel on Q = [-1, 1]
    alpha_c = 0.5
    I1_cos_exact = 1.0 + alpha_c * (np.pi**2) / 24.0
    Ic_cos_exact = 1.0 - alpha_c * (np.pi**2) / 24.0

    def k_Q_cos_bernoulli(q, qp):
        th = 0.5 * np.pi * (q + 1.0)
        thp = 0.5 * np.pi * (qp + 1.0)
        def B2_sum(x):
            ax = np.abs(x)
            return (np.pi**2) / 6.0 - 0.5 * np.pi * ax + 0.25 * (ax**2)
        return 1.0 + 0.5 * alpha_c * (B2_sum(th - thp) + B2_sum(th + thp))

    I1_cos_num, _ = dblquad(k_Q_cos_bernoulli, 0.0, 1.0, 0.0, 1.0)
    Ic_cos_num, _ = dblquad(k_Q_cos_bernoulli, 0.0, 1.0, -1.0, 0.0)
    # Also verify against 50,000-term Mercer series sum!
    ns = np.arange(1, 50001, dtype=float)
    an_m = 2.0 * np.sin(0.5 * np.pi * ns) / (ns * np.pi)
    an_p = -an_m
    I1_series = 1.0 + alpha_c * float(np.sum((an_p**2) / (ns**2)))
    Ic_series = 1.0 + alpha_c * float(np.sum((an_p * an_m) / (ns**2)))
    assert abs(I1_cos_exact - I1_series) < 1e-12 and abs(Ic_cos_exact - Ic_series) < 1e-12
    assert abs(I1_cos_exact - I1_cos_num) < 1e-6 and abs(Ic_cos_exact - Ic_cos_num) < 1e-6
    Q_cos_exact = kappa_G * sig_star * gA * (
        R_plus * mu_plus * (mu_plus * I1_cos_exact - mu_minus * Ic_cos_exact)
        + R_minus * mu_minus * (mu_minus * I1_cos_exact - mu_plus * Ic_cos_exact)
    )
    assert Q_cos_exact < 0.0
    print(f"[S3b] Infinite-series Cosine/Sobolev Mercer RKHS: I1=1+alpha*pi^2/24={I1_cos_exact:.10f}, "
          f"Ic=1-alpha*pi^2/24={Ic_cos_exact:.10f} (series_err={abs(I1_cos_exact-I1_series):.2e}, quad_err={abs(I1_cos_exact-I1_cos_num):.2e}), Q(0)={Q_cos_exact:.6f} < 0 [PASS]")

    # S3c: Infinite-Action + Continuous Infinite-Context Binary Collapse from theta(0)=0 and theta*_J
    nu_p_test = 0.9820137900379085
    th_scalar = -1.3
    Z_inf_A = nu_p_test * np.exp(th_scalar) + (1.0 - nu_p_test)
    p_inf_A = (nu_p_test * np.exp(th_scalar)) / Z_inf_A
    p_logit_formula = 1.0 / (1.0 + np.exp(-(th_scalar + np.log(nu_p_test / (1.0 - nu_p_test)))))
    assert abs(p_inf_A - p_logit_formula) < 1e-15

    xg8, wg8 = np.polynomial.legendre.leggauss(8)
    u8 = 0.5 * (xg8 + 1.0)
    w8 = 0.5 * wg8
    mu_pair = [(0.45, 0.05), (0.48, 0.02)]

    def run_cont_bin_ode(G_Psi, bp_funcs, bm_funcs, R_funcs, z0, t_end=4000.0):
        def tilde_J_val(z):
            tot = 0.0
            for j in range(2):
                mup, mum = mu_pair[j]
                pp = 1.0 / (1.0 + np.exp(-(z[j] + bp_funcs[j](u8))))
                pm = 1.0 / (1.0 + np.exp(-(bm_funcs[j](u8) - z[j])))
                tot += mup * float(w8 @ (2.0 * np.arcsin(np.sqrt(pp)))) + mum * float(w8 @ (2.0 * np.arcsin(np.sqrt(pm))))
            return tot

        def J_true_val(z):
            tot = 0.0
            for j in range(2):
                mup, mum = mu_pair[j]
                Rp, Rm = R_funcs[j]
                pp = 1.0 / (1.0 + np.exp(-(z[j] + bp_funcs[j](u8))))
                pm = 1.0 / (1.0 + np.exp(-(bm_funcs[j](u8) - z[j])))
                tot += mup * float(w8 @ (Rp(u8) * pp)) + mum * float(w8 @ (Rm(u8) * pm))
            return tot

        def rhs(t, z):
            grad = np.zeros(2)
            for j in range(2):
                mup, mum = mu_pair[j]
                up = np.abs(z[j] + bp_funcs[j](u8))
                um = np.abs(bm_funcs[j](u8) - z[j])
                rtp = np.exp(-0.5 * up) / (1.0 + np.exp(-up))
                rtm = np.exp(-0.5 * um) / (1.0 + np.exp(-um))
                grad[j] = (2.0 / 3.0) * (mup * float(w8 @ rtp) - mum * float(w8 @ rtm))
            return G_Psi @ grad

        thresh = max(
            np.pi * (mu_pair[0][1] + mu_pair[1][0]),
            np.pi * (mu_pair[1][1] + mu_pair[0][0]),
        )
        sol = solve_ivp(rhs, [0.0, t_end], z0, rtol=1e-9, atol=1e-11)
        return tilde_J_val(z0), thresh, sol.y[:, -1], J_true_val(z0), J_true_val(sol.y[:, -1])

    bp_i = [lambda u: 0.2 * (2 * u - 1), lambda u: 0.2 * (2 * u - 1)]
    bm_i = [lambda u: 3.8 + 0.4 * u, lambda u: 4.8 + 0.4 * u]
    R_i = [(lambda u: 1.0 + 0.5 * u, lambda u: 2.0 + u), (lambda u: 1.0 + 0.5 * u, lambda u: 2.0 + u)]
    tJ0_i, thr_i, z_end_i, _, _ = run_cont_bin_ode(
        np.array([[1.0, -0.6], [-0.6, 1.0]]), bp_i, bm_i, R_i, np.zeros(2), t_end=20000.0
    )
    assert tJ0_i < thr_i and z_end_i[0] > 6.0 and z_end_i[1] > 8.0
    print(f"[S3c] Cont-context Binary Collapse Case (i) (|g12|=0.6 < g_ii=1, theta(0)=0 OUTSIDE U_col: "
          f"tildeJ(0)={tJ0_i:.4f} < thresh={thr_i:.4f}): z(20000)={np.round(z_end_i, 4)} -> (+inf,+inf) [PASS]")

    bp_iia = [lambda u: 1.6 + 0.2 * u, lambda u: 1.6 + 0.2 * u]
    bm_iia = [lambda u: 2.4 + 0.2 * u, lambda u: 3.4 + 0.2 * u]
    tJ0_iia, thr_iia, z_end_iia, _, _ = run_cont_bin_ode(
        np.array([[10.0, -3.0], [-3.0, 1.0]]), bp_iia, bm_iia, R_i, np.zeros(2), t_end=20000.0
    )
    tJ0_elem_lb = sum(
        mu_pair[k][0] * 2 * np.arcsin(np.sqrt(1 / (1 + np.exp(-1.6))))
        + mu_pair[k][1] * 2 * np.arcsin(np.sqrt(1 / (1 + np.exp(-(2.4 + k)))))
        for k in range(2)
    )
    assert tJ0_iia >= tJ0_elem_lb > thr_iia and z_end_iia[0] > 6.0 and z_end_iia[1] > 4.0
    print(f"      Case (ii-a) (G_Psi=[[10,-3],[-3,1]], theta(0)=0 a priori bound {tJ0_elem_lb:.4f} > thresh={thr_iia:.4f}): "
          f"z(20000)={np.round(z_end_iia, 4)} -> (+inf,+inf) [PASS]")

    z_lb_J = np.zeros(2)
    z_true_J = np.zeros(2)
    for k in range(2):
        mup, mum = mu_pair[k]
        Rp, Rm = R_i[k]
        bar_Rp = mup * float(w8 @ Rp(u8))
        bar_Rm = mum * float(w8 @ Rm(u8))
        rho_kR = bar_Rm / bar_Rp
        bp_max = 0.2
        bm_min = 3.8 + k
        ez_lb = (np.exp(0.5 * bm_min) - np.sqrt(rho_kR) * np.exp(-0.5 * bp_max)) / (
            np.sqrt(rho_kR) * np.exp(0.5 * bp_max) - np.exp(-0.5 * bm_min)
        )
        z_lb_J[k] = np.log(ez_lb)
        res_k = minimize_scalar(
            lambda z: -(
                mup * float(w8 @ (Rp(u8) / (1.0 + np.exp(-(z + bp_i[k](u8))))))
                + mum * float(w8 @ (Rm(u8) / (1.0 + np.exp(-(bm_i[k](u8) - z)))))
            ),
            bounds=(-5.0, 10.0),
            method="bounded",
        )
        z_true_J[k] = res_k.x
    assert np.all(z_true_J >= z_lb_J - 1e-12)
    tJ_lb = sum(
        mu_pair[k][0] * 2 * np.arcsin(np.sqrt(1 / (1 + np.exp(-(z_lb_J[k] - 0.2)))))
        + mu_pair[k][1] * 2 * np.arcsin(np.sqrt(1 / (1 + np.exp(-(3.8 + k - z_lb_J[k])))))
        for k in range(2)
    )
    tJ_star, thr_star, z_end_star, J_opt, J_col = run_cont_bin_ode(
        np.array([[10.0, -3.0], [-3.0, 1.0]]), bp_i, bm_i, R_i, z_true_J, t_end=20000.0
    )
    assert tJ_star >= tJ_lb > thr_star and z_end_star[0] > 7.0 and z_end_star[1] > 6.0 and J_col < J_opt
    print(f"      Case (ii-b) (True opt theta*_J closed-form z_lb={np.round(z_lb_J, 4)} <= z*_J={np.round(z_true_J, 4)}, "
          f"tJ_lb={tJ_lb:.4f} > thresh={thr_star:.4f}): J drops {J_opt:.5f} -> {J_col:.5f} [PASS]")

    bp_esc = [lambda u: -15.0 + 0.1 * u, lambda u: 5.0 + 0.1 * u]
    bm_esc = [lambda u: 19.0 + 0.1 * u, lambda u: 0.0 + 0.1 * u]
    tJ_esc, thr_esc, z_end_esc, _, _ = run_cont_bin_ode(
        np.array([[10.0, -3.0], [-3.0, 1.0]]), bp_esc, bm_esc, R_i, np.zeros(2), t_end=20000.0
    )
    assert tJ_esc < thr_esc and z_end_esc[0] < -25.0 and z_end_esc[1] > 8.0
    print(f"      Case (ii-c) (Sharpness escape witness for [[10,-3],[-3,1]] when tJ(0)={tJ_esc:.4f} < {thr_esc:.4f}): "
          f"z(0)=[0,0] -> z(20000)={np.round(z_end_esc, 4)} (opposite-sign escape!) [PASS]")


if __name__ == "__main__":
    run_s1()
    run_s2()
    run_s3()
    print("\n" + "=" * 78)
    print("ALL P3 VERIFICATION CHECKS PASSED SUCCESSFULLY (EXIT 0)")
    print("=" * 78)
    sys.exit(0)
