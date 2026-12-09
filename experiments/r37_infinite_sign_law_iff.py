#!/usr/bin/env python3
"""
Verification suite for Part 1 extensions (Infinite Context/State Spaces,
Exact IFF & Minimal Finite Witness, and Purely Prior theta-Free Criteria).

Generates exact symbolic checks (sympy), exact rational checks (fractions),
and high-precision numerical / phase-diagram checks (mpmath / numpy / scipy).
Output is saved to verify_p1.out for verbatim inclusion in proof_p1.md.
"""

import math
from itertools import combinations
import numpy as np
import scipy.integrate as integrate
import scipy.optimize as optimize
from scipy.optimize import linprog
from scipy.special import gammaln, roots_hermite, roots_legendre
from scipy.stats import beta as beta_dist, norm
import sympy as sp
import mpmath as mp

mp.mp.dps = 50


def banner(title: str) -> None:
    print("=" * 78)
    print(title)
    print("=" * 78)


# ============================================================================
# S1. Continuous Context / RKHS Sign Law, MDP Reductions & Tight CV Bound
# ============================================================================
def check_s1():
    banner("S1. Infinite-Context Operator Sign Law, MDP Reductions & Tight CV Bound")

    s1, s2, c = sp.symbols("s1 s2 c", positive=True)
    t1 = (s1 - c) / (s1 + c)
    t2 = (s2 - c) / (s2 + c)
    g1 = (s1 + c) / (2 * sp.sqrt(c))
    g2 = (s2 + c) / (2 * sp.sqrt(c))
    lhs_hyp = (s1 + s2) / 2
    rhs_hyp = g1 * g2 * (1 - t1 * t2)
    diff_hyp = sp.simplify(lhs_hyp - rhs_hyp)
    assert diff_hyp == 0, f"Hyperbolic identity failed: {diff_hyp}"
    print(f"[S1.1] Symbolic c-free hyperbolic polarization residual = {diff_hyp}")

    rng = np.random.default_rng(20261204)
    D = 32
    A_mat = rng.normal(size=(D, D)) / np.sqrt(D)
    P_op = A_mat.T @ A_mat + 0.2 * np.eye(D)

    def mu_pdf(q):
        return beta_dist.pdf(q, 2.0, 3.0)

    freqs = np.arange(1, D + 1, dtype=float)

    def u_func(q):
        return np.cos(2 * np.pi * freqs * q) / (freqs ** 1.2) + 0.5 * np.sin(
            np.pi * freqs * q
        ) / (freqs ** 1.5)

    def sigma_func(q):
        return 1.0 + 8.0 * np.exp(-12.0 * (q - 0.8) ** 2)

    nodes, weights = roots_legendre(120)
    q_pts = 0.5 * (nodes + 1.0)
    w_mu = 0.5 * weights * mu_pdf(q_pts)
    assert abs(np.sum(w_mu) - 1.0) < 1e-14

    U_vals = np.array([u_func(q) for q in q_pts])
    sig_vals = np.array([sigma_func(q) for q in q_pts])

    grad_J = np.sum(w_mu[:, None] * sig_vals[:, None] * U_vals, axis=0)
    bar_u = np.sum(w_mu[:, None] * U_vals, axis=0)
    bar_sig = float(np.sum(w_mu * sig_vals))
    cov_sig_u = np.sum(
        w_mu[:, None] * ((sig_vals - bar_sig)[:, None]) * (U_vals - bar_u[None, :]),
        axis=0,
    )

    G_grp = 8
    kappa_G = 1.0 - 1.0 / G_grp
    Q_direct = kappa_G * float(grad_J @ P_op @ bar_u)

    PU = U_vals @ P_op
    K_mat = U_vals @ PU.T
    Q_kernel = kappa_G * float((w_mu * sig_vals) @ K_mat @ w_mu)

    Q_cov = kappa_G * (
        bar_sig * float(bar_u @ P_op @ bar_u) + float(cov_sig_u @ P_op @ bar_u)
    )

    err_kernel = abs(Q_direct - Q_kernel)
    err_cov = abs(Q_direct - Q_cov)
    assert err_kernel < 1e-14 and err_cov < 1e-14
    print(
        f"[S1.2] Continuous Beta(2,3) context + D={D} Hilbert space: "
        f"Q_direct = {Q_direct:.12f}, |Q_direct-Q_kernel| = {err_kernel:.2e}, "
        f"|Q_direct-Q_cov| = {err_cov:.2e}"
    )

    u0 = np.ones(4) / 2.0
    S_aligned = np.array([[1.0, 2.5], [2.5, 4.0]]) * float(u0 @ u0)
    eigs_S_aligned = np.linalg.eigvalsh(S_aligned)
    assert eigs_S_aligned[0] < -1e-6
    print(
        f"[S1.3] Aligned-gradient counterexample to signed PSD (u_1 = u_2, sigma=(1,4)): "
        f"lambda(S) = [{eigs_S_aligned[0]:.6f}, {eigs_S_aligned[1]:.6f}] (< 0 despite Q(mu) > 0 for all mu!)"
    )

    theta_mdp = np.array([0.4, -0.3, 0.25])
    gh_x, gh_w = roots_hermite(14)
    gh_w = gh_w / np.sqrt(np.pi)
    s0_val = 0.35

    def step_probs_scores(s, th):
        feats = np.array(
            [
                [1.0, s, 0.0],
                [0.0, -0.5 * s, 1.0],
                [-1.0, 0.5 * s, -0.5],
            ]
        )
        logits = feats @ th
        logits -= np.max(logits)
        p = np.exp(logits)
        p /= np.sum(p)
        mean_feat = p @ feats
        scores = feats - mean_feat[None, :]
        return p, scores

    cross_fisher = np.zeros((3, 3))
    sum_step_fisher = np.zeros((3, 3))
    traj_fisher = np.zeros((3, 3))
    mean_traj_score = np.zeros(3)
    grad_J_s0_score = np.zeros(3)

    for a0 in range(3):
        p0, sc0 = step_probs_scores(s0_val, theta_mdp)
        for x0, w0 in zip(gh_x, gh_w):
            s1_val = 0.7 * s0_val + (a0 - 1.0) + 0.5 * np.sqrt(2.0) * x0
            p1, sc1 = step_probs_scores(s1_val, theta_mdp)
            for a1 in range(3):
                for x1, w1 in zip(gh_x, gh_w):
                    s2_val = 0.7 * s1_val + (a1 - 1.0) + 0.5 * np.sqrt(2.0) * x1
                    prob = p0[a0] * w0 * p1[a1] * w1
                    R_val = np.sin(s2_val) + 0.3 * a0 - 0.2 * s1_val ** 2
                    s_tot = sc0[a0] + sc1[a1]
                    mean_traj_score += prob * s_tot
                    grad_J_s0_score += prob * R_val * s_tot
                    traj_fisher += prob * np.outer(s_tot, s_tot)
                    sum_step_fisher += prob * (
                        np.outer(sc0[a0], sc0[a0]) + np.outer(sc1[a1], sc1[a1])
                    )
                    cross_fisher += prob * np.outer(sc0[a0], sc1[a1])

    def eval_J_s0(th):
        val = 0.0
        p0, _ = step_probs_scores(s0_val, th)
        for a0 in range(3):
            for x0, w0 in zip(gh_x, gh_w):
                s1_v = 0.7 * s0_val + (a0 - 1.0) + 0.5 * np.sqrt(2.0) * x0
                p1, _ = step_probs_scores(s1_v, th)
                for a1 in range(3):
                    for x1, w1 in zip(gh_x, gh_w):
                        s2_v = 0.7 * s1_v + (a1 - 1.0) + 0.5 * np.sqrt(2.0) * x1
                        R_v = np.sin(s2_v) + 0.3 * a0 - 0.2 * s1_v ** 2
                        val += p0[a0] * w0 * p1[a1] * w1 * R_v
        return val

    eps_fd = 1e-6
    grad_fd = np.zeros(3)
    for k in range(3):
        ek = np.zeros(3)
        ek[k] = eps_fd
        grad_fd[k] = (eval_J_s0(theta_mdp + ek) - eval_J_s0(theta_mdp - ek)) / (
            2 * eps_fd
        )

    assert np.linalg.norm(mean_traj_score) < 1e-13
    assert np.linalg.norm(cross_fisher) < 1e-13
    assert np.linalg.norm(traj_fisher - sum_step_fisher) < 1e-13
    assert np.linalg.norm(grad_J_s0_score - grad_fd) < 1e-8
    print(
        f"[S1.4] Continuous-state outcome MDP (H=2, shared theta): "
        f"||E[S^tr]||={np.linalg.norm(mean_traj_score):.2e}, "
        f"||E[S_0 S_1^T]||={np.linalg.norm(cross_fisher):.2e}, "
        f"||F^tr - sum E[F_t]||={np.linalg.norm(traj_fisher - sum_step_fisher):.2e}, "
        f"||grad_score - grad_FD||={np.linalg.norm(grad_J_s0_score - grad_fd):.2e}"
    )

    gamma_mdp = 0.9
    nS, nA = 5, 3
    r_mdp = np.zeros((nS, nA))
    r_mdp[0] = [1.0, -1.0, 0.0]
    r_mdp[1] = [0.0, 1.0, -1.0]
    r_mdp[2] = [-1.0, 0.0, 1.0]
    r_mdp[3] = [1.0, 1.0, 1.0]
    r_mdp[4] = [-1.0, -1.0, -1.0]

    rho0 = np.array([0.5, 0.3, 0.2, 0.0, 0.0])
    P_trans = np.zeros((nS, nA, nS))
    for a in range(nA):
        P_trans[0, a, :] = rho0
        P_trans[1, a, :] = rho0
        P_trans[3, a, 3] = 1.0
        P_trans[4, a, 4] = 1.0
    P_trans[2, 0, 4] = 1.0
    P_trans[2, 1, :] = [0.0, 0.0, 0.0, 0.5, 0.5]
    P_trans[2, 2, 3] = 1.0

    def solve_mdp(th):
        e = np.exp(th - np.max(th))
        pi = e / np.sum(e)
        P_pi = np.einsum("a,san->sn", pi, P_trans)
        r_pi = r_mdp @ pi
        V = np.linalg.solve(np.eye(nS) - gamma_mdp * P_pi, r_pi)
        Q_sa = r_mdp + gamma_mdp * np.einsum("san,n->sa", P_trans, V)
        d_vis = (1.0 - gamma_mdp) * np.linalg.solve(
            np.eye(nS) - gamma_mdp * P_pi.T, rho0
        )
        J_val = float(rho0 @ V)
        return pi, V, Q_sa, d_vis, J_val

    th0 = np.zeros(3)
    pi0, V0, Q_sa0, d_vis0, J0 = solve_mdp(th0)
    grad_J_mdp_fd = np.zeros(3)
    for k in range(3):
        ek = np.zeros(3)
        ek[k] = 1e-6
        grad_J_mdp_fd[k] = (solve_mdp(th0 + ek)[4] - solve_mdp(th0 - ek)[4]) / 2e-6

    Pi_mat = np.diag(pi0) - np.outer(pi0, pi0)
    sig_s = np.zeros(nS)
    u_s = np.zeros((nS, 3))
    for s in range(nS):
        adv = Q_sa0[s] - float(pi0 @ Q_sa0[s])
        var_s = float(pi0 @ (adv ** 2))
        if var_s > 1e-13:
            sig_s[s] = np.sqrt(var_s)
            u_s[s] = (Pi_mat @ Q_sa0[s]) / sig_s[s]

    grad_J_mdp_pg = (1.0 / (1.0 - gamma_mdp)) * np.sum(
        d_vis0[:, None] * sig_s[:, None] * u_s, axis=0
    )
    F_gamma = kappa_G * np.sum(d_vis0[:, None] * u_s, axis=0)
    dot_J_direct = float(grad_J_mdp_fd @ F_gamma)
    M_mdp = u_s @ u_s.T
    dot_J_op = (kappa_G / (1.0 - gamma_mdp)) * float(
        (d_vis0 * sig_s) @ M_mdp @ d_vis0
    )
    assert np.linalg.norm(grad_J_mdp_fd - grad_J_mdp_pg) < 1e-8
    assert abs(dot_J_direct - dot_J_op) < 1e-9
    assert dot_J_direct < 0
    print(
        f"[S1.5] Discounted MDP (|r(s,a)|<=1 everywhere, gamma={gamma_mdp}): "
        f"active state stds = [{sig_s[0]:.4f}, {sig_s[1]:.4f}, {sig_s[2]:.4f}], "
        f"d_vis[0:3] = [{d_vis0[0]:.4f}, {d_vis0[1]:.4f}, {d_vis0[2]:.4f}], "
        f"dot_J_gamma = {dot_J_direct:.8f} < 0, |direct - op| = {abs(dot_J_direct - dot_J_op):.2e}"
    )

    q_grid, w_grid = roots_legendre(120)
    q_u = 0.5 * (q_grid + 1.0)
    w_u = 0.5 * w_grid
    bar_u1 = 0.30
    z_u = 1.0 - 4.0 * (q_u ** 3)
    w_perp = 0.2 * np.cos(2 * np.pi * q_u)
    w_perp = w_perp - (np.sum(w_u * z_u * w_perp) / np.sum(w_u * z_u ** 2)) * z_u
    U_cv = np.column_stack([bar_u1 + z_u, w_perp])
    mean_U = np.sum(w_u[:, None] * U_cv, axis=0)
    Sigma_U = (U_cv - mean_U).T @ ((w_u[:, None]) * (U_cv - mean_U))
    norm_Sigma = float(np.linalg.norm(Sigma_U, 2))
    norm_bar_u = float(np.linalg.norm(mean_U))
    tau_bound = norm_bar_u / np.sqrt(norm_Sigma)
    z_max = float(np.max(z_u))
    cond_rhs = norm_Sigma / norm_bar_u
    assert z_max < cond_rhs, f"Expected z_max={z_max} < {cond_rhs}"

    tau_plus = tau_bound + 0.02
    sig_plus = 1.0 - tau_plus * z_u / np.sqrt(norm_Sigma)
    assert np.min(sig_plus) > 0
    cv_plus = float(
        np.sqrt(np.sum(w_u * (sig_plus - 1.0) ** 2)) / np.sum(w_u * sig_plus)
    )
    Q_plus = float(np.sum(w_u * sig_plus * (U_cv @ mean_U)))
    assert abs(cv_plus - tau_plus) < 1e-13 and Q_plus < 0

    mu_y, sd_y = 0.5, 1.0

    def relu_eq(lam):
        val, _ = integrate.quad(
            lambda y: max(lam - y, 0.0) * y * norm.pdf(y, loc=mu_y, scale=sd_y),
            mu_y - 12 * sd_y,
            lam,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        return val

    lam_star = optimize.brentq(relu_eq, 0.01, 20.0, xtol=1e-14)
    denom_relu, _ = integrate.quad(
        lambda y: max(lam_star - y, 0.0) * norm.pdf(y, loc=mu_y, scale=sd_y),
        mu_y - 12 * sd_y,
        lam_star,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    tau_crit_gauss = math.sqrt(lam_star / denom_relu - 1.0)
    tau_cs_gauss = mu_y / sd_y
    print(
        f"[S1.6] CV Safety Bound Tightness: "
        f"Skewed continuous family tau_bound = {tau_bound:.6f} (z_max={z_max:.3f} < {cond_rhs:.3f}), "
        f"at CV={cv_plus:.6f} (min sigma={np.min(sig_plus):.4f}>0) -> Q/kappa_G = {Q_plus:.6e} < 0; "
        f"Gaussian Y~N(0.5,1): ReLU exact tau_crit = {tau_crit_gauss:.8f} vs CS lower bound = {tau_cs_gauss:.8f} (lam* = {lam_star:.8f})"
    )


# ============================================================================
# S2. Exact IFF & Sharp Minimal Finite-Support Witness K_min(r_eff) = r_eff + 1
# ============================================================================
def check_s2():
    banner("S2. Anti-Learning IFF & Sharp Minimal Finite Support K_min(d) = d + 1")

    d_sym, kap_sym = sp.symbols("d kappa", positive=True)
    A_q = (d_sym + 1) * (1 + (d_sym - 1) * kap_sym)
    B_q = -((d_sym - 1) * kap_sym + d_sym + 3)
    C_q = sp.Integer(2)
    disc_q = sp.expand(B_q ** 2 - 4 * A_q * C_q)
    X_sym = (d_sym - 1) * kap_sym
    disc_expected = sp.expand(
        X_sym ** 2 - 2 * (3 * d_sym + 1) * X_sym + (d_sym - 1) ** 2
    )
    assert sp.simplify(disc_q - disc_expected) == 0
    print(
        "[S2.1] Symbolic discriminant on d-point sub-simplex verified: Delta = X^2 - 2(3d+1)X + (d-1)^2"
    )

    kappa_test = 5.0
    for d in [2, 3, 4, 5]:
        kap_crit = (3 * d + 1 + 2 * math.sqrt(2 * d * (d + 1))) / (d - 1)
        assert kappa_test < kap_crit
        M_gram = ((d + 1.0) / d) * np.eye(d + 1) - (1.0 / d) * np.ones((d + 1, d + 1))
        eigvals, eigvecs = np.linalg.eigh(M_gram)
        idx = np.argsort(eigvals)[::-1][:d]
        V_simp = eigvecs[:, idx] @ np.diag(np.sqrt(eigvals[idx]))
        assert np.max(np.abs(V_simp @ V_simp.T - M_gram)) < 1e-14

        sig_simp = np.ones(d + 1)
        sig_simp[-1] = kappa_test

        eps_mid = 0.5 * (1.0 / (d * kappa_test + 1.0) + 1.0 / (d + 1.0))
        mu_wit = np.full(d + 1, (1.0 - eps_mid) / d)
        mu_wit[-1] = eps_mid
        Q_wit = float((mu_wit * sig_simp) @ M_gram @ mu_wit)
        assert Q_wit < 0

        min_sub_Q = float("inf")
        for sub in combinations(range(d + 1), d):
            sub = list(sub)
            M_sub = M_gram[np.ix_(sub, sub)]
            s_sub = sig_simp[sub]
            S_sub = 0.5 * (np.diag(s_sub) @ M_sub + M_sub @ np.diag(s_sub))
            res = optimize.minimize(
                lambda x: float(x @ S_sub @ x),
                np.full(d, 1.0 / d),
                jac=lambda x: 2.0 * (S_sub @ x),
                bounds=[(0.0, 1.0)] * d,
                constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - 1.0}],
                method="SLSQP",
                options={"ftol": 1e-14},
            )
            min_sub_Q = min(min_sub_Q, res.fun)
        assert min_sub_Q > 1e-4, f"Subset had non-positive Q={min_sub_Q} for d={d}"
        print(
            f"[S2.2] d={d} (K_min={d+1}): kappa_crit(d)={kap_crit:.6f}, at kappa={kappa_test:.1f}: "
            f"Q_(d+1)={Q_wit:.6f} < 0, while min_(|supp|<=d) Q = +{min_sub_Q:.6f} > 0"
        )

    rng = np.random.default_rng(314159)
    for d in [1, 2, 3, 4]:
        N_pts = 200
        M_gram = ((d + 1.0) / d) * np.eye(d + 1) - (1.0 / d) * np.ones((d + 1, d + 1))
        eigvals, eigvecs = np.linalg.eigh(M_gram)
        idx = np.argsort(eigvals)[::-1][:d]
        V_base = eigvecs[:, idx] @ np.diag(np.sqrt(eigvals[idx]))
        choices = rng.integers(0, d + 1, size=N_pts)
        V_cloud = V_base[choices] + 0.05 * rng.normal(size=(N_pts, d))
        sig_cloud = np.where(choices == d, 8.0, 1.0) * np.exp(
            0.05 * rng.normal(size=N_pts)
        )
        eps_m = 0.5 * (1.0 / (8.0 * d + 1.0) + 1.0 / (d + 1.0))
        raw_w = np.where(
            choices == d,
            eps_m / np.sum(choices == d),
            (1.0 - eps_m) / np.sum(choices != d),
        )
        raw_w /= np.sum(raw_w)
        c_vec = raw_w @ V_cloud
        Q_dense = float(((raw_w * sig_cloud) @ V_cloud) @ c_vec)
        assert Q_dense < 0

        l_vec = sig_cloud * (V_cloud @ c_vec)
        A_eq = np.vstack([V_cloud.T, np.ones((1, N_pts))])
        b_eq = np.append(c_vec, 1.0)
        lp_res = linprog(
            l_vec, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs-ds"
        )
        assert lp_res.success
        alpha_star = lp_res.x
        supp_idx = np.where(alpha_star > 1e-12)[0]
        Q_reduced = float(
            ((alpha_star * sig_cloud) @ V_cloud) @ (alpha_star @ V_cloud)
        )
        assert len(supp_idx) <= d + 1 and Q_reduced <= Q_dense + 1e-12 and Q_reduced < 0
        print(
            f"[S2.3] LP witness reduction d={d}: N={N_pts} (Q={Q_dense:.6f}) -> "
            f"|supp(alpha*)| = {len(supp_idx)} <= {d+1} (Q*={Q_reduced:.6f} < 0)"
        )


# ============================================================================
# S3. Purely Prior (theta-Free) Softmax Cone Bounds & Ray Asymptotics
# ============================================================================
def check_s3():
    banner("S3. Purely Prior Softmax Cone Law & Ray-Asymptotic Sign Law")

    u_s = sp.Symbol("u", positive=True)
    s_var = sp.Symbol("s", real=True)
    kap = u_s ** 2
    f_expr = (
        s_var
        * (kap * (1 - s_var) - (1 + s_var))
        / (kap * (1 - s_var) + (1 + s_var))
    )
    s_opt = (u_s - 1) / (u_s + 1)
    f_at_opt = sp.simplify(f_expr.subs(s_var, s_opt))
    tau_sq = ((u_s - 1) / (u_s + 1)) ** 2
    assert sp.simplify(f_at_opt - tau_sq) == 0
    diff_num = sp.factor(sp.together(tau_sq - f_expr))
    print(
        f"[S3.1] Symbolic Cone-Angle variational gap tau(kappa)^2 - f(s) = {diff_num} >= 0"
    )

    kap_val = 9.0
    tan_crit = (math.sqrt(kap_val) + 1.0) / (math.sqrt(kap_val) - 1.0)
    s_star = (math.sqrt(kap_val) - 1.0) / (math.sqrt(kap_val) + 1.0)
    p_star = 0.5 * (1.0 + s_star)

    for delta_tan, expect_neg in [(-0.05, False), (+0.05, True)]:
        tan_a = tan_crit + delta_tan
        u1 = 0.5 * np.array([1.0, +tan_a])
        u2 = 0.5 * np.array([1.0, -tan_a])
        sig1, sig2 = 0.5, 0.5 * kap_val
        mu1, mu2 = p_star, 1.0 - p_star
        bar_u = mu1 * u1 + mu2 * u2
        grad_J = mu1 * sig1 * u1 + mu2 * sig2 * u2
        Q_val = float(grad_J @ bar_u)
        assert (Q_val < 0) == expect_neg
        print(
            f"[S3.2] Cone-angle tightness at kappa={kap_val} (tan_crit={tan_crit:.4f}): "
            f"tan(alpha)={tan_a:.4f} -> Q/kappa_G = {Q_val:+.6e}"
        )

    q_r, w_r = roots_legendre(120)
    q_pts = 0.5 * (q_r + 1.0)
    w_pts = 0.5 * w_r

    def get_context_primitives(q):
        phi_q = np.array(
            [
                [0.0, -0.3 * math.sin(math.pi * q)],
                [1.0, 0.2 * math.cos(2 * math.pi * q)],
                [2.0, 0.0],
            ]
        )
        b_q = np.array([0.1 * q, 0.4 * math.sin(math.pi * q), -0.2 * q])
        Delta_q = 1.0 - 18.0 * math.exp(-30.0 * (q - 0.85) ** 2)
        r_q = np.array([-2.0, 0.0, Delta_q])
        return phi_q, b_q, r_q

    v_ray = np.array([1.0, 0.0])
    G_pg_prior = np.zeros(2)
    G_grpo_prior = np.zeros(2)
    for q, w in zip(q_pts, w_pts):
        phi_q, b_q, r_q = get_context_primitives(q)
        dphi = phi_q[2] - phi_q[1]
        Delta = r_q[2] - r_q[1]
        beta = math.exp(b_q[1] - b_q[2])
        G_pg_prior += w * Delta * beta * dphi
        G_grpo_prior += w * math.copysign(1.0, Delta) * math.sqrt(beta) * dphi

    asymp_coeff_prior = float(G_pg_prior @ G_grpo_prior)
    assert asymp_coeff_prior < 0

    ratios = []
    for t_val in [6.0, 10.0, 14.0, 18.0]:
        th = t_val * v_ray
        grad_tot = np.zeros(2)
        u_tot = np.zeros(2)
        for q, w in zip(q_pts, w_pts):
            phi_q, b_q, r_q = get_context_primitives(q)
            logits = phi_q @ th + b_q
            logits -= np.max(logits)
            pi = np.exp(logits)
            pi /= np.sum(pi)
            mean_r = float(pi @ r_q)
            sig = math.sqrt(float(pi @ ((r_q - mean_r) ** 2)))
            mean_phi = pi @ phi_q
            grad_q = (pi * (r_q - mean_r)) @ (phi_q - mean_phi)
            grad_tot += w * grad_q
            u_tot += w * (grad_q / sig)
        Q_t = float(grad_tot @ u_tot)
        scaled_Q = math.exp(1.5 * t_val * 1.0) * Q_t
        ratios.append((t_val, Q_t, scaled_Q))

    rel_err_18 = abs(ratios[-1][2] - asymp_coeff_prior) / abs(asymp_coeff_prior)
    assert rel_err_18 < 1e-6
    print("[S3.3] Purely Prior Ray-Asymptotic Sign Law (continuous q~Unif[0,1]):")
    print(
        f"       Prior coefficient <G_PG^prior, G_GRPO^prior> = {asymp_coeff_prior:.8f} < 0"
    )
    for t_v, q_v, sq_v in ratios:
        print(
            f"       t={t_v:4.1f}: Q(tv)/kappa_G = {q_v:+.6e}, e^(1.5*t)*Q(tv)/kappa_G = {sq_v:.8f}"
        )


# ============================================================================
# S4. Infinite-Context Binary RLVR: G in {2,3} Immunity, Poisson Law & Continuous Phase Diagrams
# ============================================================================
def check_s4():
    banner(
        "S4. Infinite-Context Binary RLVR: Prior IFFs, G>=4 Transition & Continuous Phase Diagrams"
    )

    p_sym = sp.Symbol("p", positive=True)
    for G_val, c_expected in [(2, sp.Integer(1)), (3, sp.sqrt(2))]:
        omega_expr = sum(
            sp.binomial(G_val, m)
            * (p_sym ** m)
            * ((1 - p_sym) ** (G_val - m))
            * sp.sqrt(sp.Rational(m, G_val) * (1 - sp.Rational(m, G_val)))
            for m in range(1, G_val)
        )
        diff_g = sp.simplify(omega_expr - c_expected * p_sym * (1 - p_sym))
        assert diff_g == 0
        print(
            f"[S4.1] Exact symbolic binary sample-std identity G={G_val}: omega_{G_val}(p) = {c_expected} * p*(1-p) (residual=0)"
        )

    omega_4 = sum(
        sp.binomial(4, m)
        * (p_sym ** m)
        * ((1 - p_sym) ** (4 - m))
        * sp.sqrt(sp.Rational(m, 4) * (1 - sp.Rational(m, 4)))
        for m in range(1, 4)
    )
    q_var = p_sym * (1 - p_sym)
    omega_4_expected = sp.sqrt(3) * q_var - (2 * sp.sqrt(3) - 3) * (q_var ** 2)
    assert sp.simplify(omega_4 - omega_4_expected) == 0
    print(
        "[S4.2] Exact symbolic G=4 onset of distortion: omega_4(p) = sqrt(3)*p(1-p) - (2*sqrt(3)-3)*(p(1-p))^2"
    )

    B_val, s_val = 4.0, 1.2
    gh_x, gh_w = roots_hermite(60)
    gh_w = gh_w / math.sqrt(math.pi)
    z_nodes = math.sqrt(2.0) * s_val * gh_x

    def sig_log(x):
        xc = np.clip(x, -500.0, 500.0)
        return np.where(xc >= 0, 1.0 / (1.0 + np.exp(-xc)), np.exp(xc) / (1.0 + np.exp(xc)))

    def dsig_log(x):
        c = np.cosh(np.clip(0.5 * x, -300.0, 300.0))
        return 0.25 / (c * c)

    def std_log(x):
        return 0.5 / np.cosh(np.clip(0.5 * x, -300.0, 300.0))

    def h_gauss(th):
        return float(gh_w @ dsig_log(th + z_nodes))

    def g_gauss(th):
        return float(gh_w @ std_log(th + z_nodes))

    def J_gauss(th, mu_p, mu_m):
        return mu_p * float(gh_w @ sig_log(th + z_nodes)) + mu_m * float(
            gh_w @ sig_log(B_val - th + z_nodes)
        )

    for th_test in [2.1, 3.0, 4.5, 7.0]:
        r_h = h_gauss(th_test) / h_gauss(B_val - th_test)
        r_g = g_gauss(th_test) / g_gauss(B_val - th_test)
        assert r_h < r_g

    mu_p, mu_m = 0.9, 0.1
    th_star_J = optimize.brentq(
        lambda th: mu_p * h_gauss(th) - mu_m * h_gauss(B_val - th),
        2.0,
        10.0,
        xtol=1e-13,
    )
    J_star = J_gauss(th_star_J, mu_p, mu_m)
    min_dJtilde = min(
        mu_p * g_gauss(th) - mu_m * g_gauss(B_val - th)
        for th in np.linspace(-10.0, 20.0, 500)
    )
    assert J_star > mu_p and min_dJtilde > 0
    print(
        f"[S4.3] Continuous Gaussian RLVR Collapse Band (B={B_val}, s={s_val}, mu=(0.9,0.1)): "
        f"theta*_J = {th_star_J:.6f}, J(theta*_J) = {J_star:.6f} > J(+inf)={mu_p:.6f}, "
        f"min_theta dJ_tilde/dtheta = +{min_dJtilde:.6e} > 0 (escapes to +inf!)"
    )

    s_plus, s_minus = 0.5, 3.0
    z_p = math.sqrt(2.0) * s_plus * gh_x
    z_m = math.sqrt(2.0) * s_minus * gh_x
    mu_p_het, mu_m_het = 10.0 / 11.0, 1.0 / 11.0
    rho_pg_het = math.exp(-0.5 * (s_minus ** 2 - s_plus ** 2))
    rho_grpo_het = math.exp(-0.125 * (s_minus ** 2 - s_plus ** 2))

    th_star_het = optimize.brentq(
        lambda th: mu_p_het * float(gh_w @ dsig_log(th + z_p))
        - mu_m_het * float(gh_w @ dsig_log(-th + z_m)),
        0.0,
        12.0,
        xtol=1e-13,
    )
    J_star_het = mu_p_het * float(
        gh_w @ sig_log(th_star_het + z_p)
    ) + mu_m_het * float(gh_w @ sig_log(-th_star_het + z_m))
    min_grpo_het = min(
        mu_p_het * float(gh_w @ std_log(th + z_p))
        - mu_m_het * float(gh_w @ std_log(-th + z_m))
        for th in np.linspace(-8.0, 20.0, 400)
    )
    assert J_star_het > mu_p_het and min_grpo_het > 0
    print(
        f"[S4.4] Zero-Mean Heteroscedastic Gaussian Collapse (m_+=m_-=0, s_+={s_plus}, s_-={s_minus}, rho=0.1 in ({rho_pg_het:.5f}, {rho_grpo_het:.5f}]): "
        f"theta*_J = {th_star_het:.6f}, J* = {J_star_het:.6f} > {mu_p_het:.6f}, min dJ_tilde = +{min_grpo_het:.6e} > 0"
    )

    a_unif = 2.0
    gl_x, gl_w = roots_legendre(80)
    u_nodes = a_unif * gl_x
    u_weights = 0.5 * gl_w
    th_star_unif = optimize.brentq(
        lambda th: mu_p * float(u_weights @ dsig_log(th + u_nodes))
        - mu_m * float(u_weights @ dsig_log(B_val - th + u_nodes)),
        2.0,
        10.0,
        xtol=1e-13,
    )
    J_star_unif = mu_p * float(
        u_weights @ sig_log(th_star_unif + u_nodes)
    ) + mu_m * float(u_weights @ sig_log(B_val - th_star_unif + u_nodes))
    min_grpo_unif = min(
        mu_p * float(u_weights @ std_log(th + u_nodes))
        - mu_m * float(u_weights @ std_log(B_val - th + u_nodes))
        for th in np.linspace(-8.0, 20.0, 400)
    )
    assert J_star_unif > mu_p and min_grpo_unif > 0
    print(
        f"[S4.5] Continuous Uniform RLVR Collapse Band (B={B_val}, a={a_unif}, mu=(0.9,0.1)): "
        f"theta*_J = {th_star_unif:.6f}, J* = {J_star_unif:.6f} > {mu_p:.6f}, min dJ_tilde = +{min_grpo_unif:.6e} > 0"
    )

    def psi_pois(lam):
        if lam <= 0:
            return 0.0
        k_max = int(max(80, lam + 14 * math.sqrt(lam + 1.0)))
        ks = np.arange(1, k_max + 1, dtype=float)
        log_pmf = -lam + ks * math.log(lam) - gammaln(ks + 1.0)
        return float(np.sum(np.exp(log_pmf) * np.sqrt(ks)))

    c_star = optimize.brentq(
        lambda c: mu_p * psi_pois(math.exp(-c)) - mu_m * psi_pois(math.exp(B_val - c)),
        -6.0,
        10.0,
        xtol=1e-13,
    )

    def omega_G_scalar(z, G):
        p = float(sig_log(z))
        if p <= 0.0 or p >= 1.0:
            return 0.0
        mu_m_bin = G * p
        sd_m_bin = math.sqrt(G * p * (1.0 - p))
        lo = max(1, int(mu_m_bin - 16.0 * sd_m_bin - 25))
        hi = min(G - 1, int(mu_m_bin + 16.0 * sd_m_bin + 25))
        ms = np.arange(lo, hi + 1, dtype=float)
        log_b = (
            gammaln(G + 1.0)
            - gammaln(ms + 1.0)
            - gammaln(G - ms + 1.0)
            + ms * math.log(p)
            + (G - ms) * math.log(1.0 - p)
        )
        return float(np.sum(np.exp(log_b) * np.sqrt((ms / G) * (1.0 - ms / G))))

    print(
        f"[S4.6] Finite-G Sample-Std Poisson Asymptotic Law: theoretical c* = {c_star:.8f}"
    )
    diffs_pois = []
    for G_test in [2, 3, 4, 8, 16, 64, 256, 1024, 4096, 16384, 65536, 262144]:
        th_G = optimize.brentq(
            lambda th: mu_p * omega_G_scalar(th, G_test)
            - mu_m * omega_G_scalar(B_val - th, G_test),
            0.0,
            25.0,
            xtol=1e-12,
        )
        diff_c = th_G - math.log(G_test)
        diffs_pois.append((G_test, th_G, diff_c))
        print(
            f"       G={G_test:6d}: theta*_G = {th_G:9.6f}, theta*_G - log(G) = {diff_c:+.8f} "
            f"(p_2(theta*_G) = {float(sig_log(B_val - th_G)):.6f})"
        )

    th_J_pt = optimize.brentq(
        lambda th: mu_p * float(dsig_log(th)) - mu_m * float(dsig_log(B_val - th)),
        0.0,
        10.0,
        xtol=1e-14,
    )
    assert abs(diffs_pois[0][1] - th_J_pt) < 1e-11
    assert abs(diffs_pois[1][1] - th_J_pt) < 1e-11
    assert diffs_pois[2][1] > th_J_pt + 0.05
    assert abs(diffs_pois[-1][2] - c_star) < 1.5e-3

    M0_pg = 1.0
    M2_pg = (math.pi ** 2) / 3.0
    M0_pop = math.pi
    M2_pop = math.pi ** 3

    moment_ratios = {}
    for G_m in [2, 3, 4, 8, 16]:
        m0, _ = integrate.quad(
            lambda w: omega_G_scalar(w, G_m), -45.0, 45.0, epsabs=1e-12, epsrel=1e-12
        )
        m2, _ = integrate.quad(
            lambda w: (w ** 2) * omega_G_scalar(w, G_m),
            -45.0,
            45.0,
            epsabs=1e-12,
            epsrel=1e-12,
        )
        moment_ratios[G_m] = m2 / m0

    assert abs(moment_ratios[2] - M2_pg / M0_pg) < 1e-11
    assert abs(moment_ratios[3] - M2_pg / M0_pg) < 1e-11
    assert abs(moment_ratios[4] - (M2_pg / M0_pg + (22.0 - 12.0 * math.sqrt(3.0)) / 13.0)) < 1e-11
    assert moment_ratios[8] > moment_ratios[4]
    assert moment_ratios[16] > moment_ratios[8]
    print(
        f"[S4.7] Equatorial Kernel Moment Ratios M_2/M_0: "
        f"PG = pi^2/3 = {M2_pg/M0_pg:.6f}, G=2: {moment_ratios[2]:.6f}, G=3: {moment_ratios[3]:.6f}, "
        f"G=4: {moment_ratios[4]:.6f}, G=8: {moment_ratios[8]:.6f}, G=16: {moment_ratios[16]:.6f}, "
        f"Pop GRPO = pi^2 = {M2_pop/M0_pop:.6f}"
    )

    m_phi = 0.5
    v_min, dv = 0.5, 4.0
    v0 = v_min + 0.5 * dv
    thresh_pg = m_phi * (M2_pg / M0_pg + v0)
    thresh_g8 = m_phi * (moment_ratios[8] + v0)
    thresh_pop = m_phi * (M2_pop / M0_pop + v0)
    target_neg_vp0 = 0.5 * (thresh_pg + thresh_g8)
    beta_slope = 4.0 * target_neg_vp0 / dv

    x_gl, wx_gl = roots_legendre(120)
    intervals = [(-8.5, -0.8), (-0.8, -0.15), (-0.15, 0.15), (0.15, 0.8), (0.8, 9.5)]
    x_pts = np.concatenate([0.5 * (b - a) * x_gl + 0.5 * (a + b) for a, b in intervals])
    wx_pts = np.concatenate([0.5 * (b - a) * wx_gl * norm.pdf(0.5 * (b - a) * x_gl + 0.5 * (a + b), loc=m_phi, scale=1.0) for a, b in intervals])
    z_gh, wz_gh = roots_hermite(32)
    wz_gh = wz_gh / math.sqrt(math.pi)
    sd_b_x = np.sqrt(v_min + dv * sig_log(-beta_slope * x_pts))
    B_grid = sd_b_x[:, None] * (math.sqrt(2.0) * z_gh[None, :])
    W_grid = wx_pts[:, None] * wz_gh[None, :]
    X_grid = x_pts[:, None]

    def eval_equatorial_derivs(t_val):
        arg = t_val * X_grid + B_grid
        dJ = float(np.sum(W_grid * X_grid * dsig_log(arg)))
        dJ_pop = float(np.sum(W_grid * X_grid * std_log(arg)))
        p_grid = sig_log(arg)
        om8 = np.zeros_like(p_grid)
        for m in range(1, 8):
            om8 += (
                math.comb(8, m)
                * (p_grid ** m)
                * ((1.0 - p_grid) ** (8 - m))
                * math.sqrt((m / 8.0) * (1.0 - m / 8.0))
            )
        dJ_g8 = float(np.sum(W_grid * X_grid * om8))
        J_val = float(np.sum(W_grid * sig_log(arg)))
        return J_val, dJ, dJ_g8, dJ_pop

    fX0 = norm.pdf(0.0, loc=m_phi, scale=1.0)
    c_pg_asymp = fX0 * (thresh_pg - target_neg_vp0)
    m0_8, _ = integrate.quad(
        lambda w: omega_G_scalar(w, 8), -45.0, 45.0, epsabs=1e-12, epsrel=1e-12
    )
    c_g8_asymp = m0_8 * fX0 * (thresh_g8 - target_neg_vp0)
    c_pop_asymp = M0_pop * fX0 * (thresh_pop - target_neg_vp0)

    J_inf_pos = float(norm.cdf(m_phi))
    t_star_eq = optimize.brentq(lambda t: eval_equatorial_derivs(t)[1], 2.0, 40.0, xtol=1e-12)
    J_star_eq, dJ_at_star, _, _ = eval_equatorial_derivs(t_star_eq)
    _, dJ_80, dJg8_80, dJpop_80 = eval_equatorial_derivs(80.0)
    assert abs(dJ_at_star) < 1e-13 and J_star_eq > J_inf_pos and dJ_80 < 0 and dJg8_80 > 0 and dJpop_80 > 0

    min_g8_ray = min(
        eval_equatorial_derivs(t)[2] for t in np.linspace(0.0, 80.0, 50)
    )
    assert min_g8_ray > 0
    print(
        f"[S4.8] Zero-Crossing Gaussian Feature Escape (X~N({m_phi},1), v(0)={v0}, -v'(0)={target_neg_vp0:.4f} in ({thresh_pg:.4f}, {thresh_g8:.4f})): "
        f"theta*_J = {t_star_eq:.6f} (J'(theta*_J)={dJ_at_star:+.1e}, J*={J_star_eq:.8f} > J(+inf)={J_inf_pos:.8f}), "
        f"at t=80: t^3*J'(t)={80**3 * dJ_80:+.5f} (asymp {c_pg_asymp:+.5f} < 0), "
        f"t^3*J'_G=8(t)={80**3 * dJg8_80:+.5f} (asymp {c_g8_asymp:+.5f} > 0), "
        f"t^3*J'_pop(t)={80**3 * dJpop_80:+.5f} (asymp {c_pop_asymp:+.5f} > 0)"
    )

    banner("ALL VERIFICATION CHECKS IN S1-S4 PASSED WITH ZERO ERRORS (EXIT 0)")


if __name__ == "__main__":
    check_s1()
    check_s2()
    check_s3()
    check_s4()
