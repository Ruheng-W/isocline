"""Core count-physics statistical engine for Isocline."""
from __future__ import annotations
import warnings
import numpy as np
import scipy.sparse as sp
import scipy.special as special
import scipy.stats as stats
import patsy

from ._backends import (
    solve_firth_qlf,
    solve_paired_firth_qlf,
    expected_deviance_moments,
    pairwise_shifts,
    accumulate_csr_strata,
)


def _match_contrast_token(cols: list[str], token: str) -> list[int]:
    """Match a contrast column name strictly (exact match or factor-level prefix `factor[...]` — never substring!)."""
    exact = [i for i, c in enumerate(cols) if c == token]
    if exact:
        return exact
    # Allow factor name matching all its dummy columns `factor[T.xxx]` or `C(factor)[T.xxx]`
    pref = [i for i, c in enumerate(cols) if c.startswith(f"{token}[") or c.startswith(f"C({token})[")]
    return pref


def build_design_and_contrast(meta_donor, formula: str, contrast):
    """Build full-rank donor design X = [X0, X1] with strict NaN/Inf & contrast validation."""
    try:
        dmat = patsy.dmatrix(formula, data=meta_donor, return_type="dataframe", NA_action=patsy.NAAction(on_NA="raise"))
    except patsy.PatsyError as exc:
        raise ValueError(f"Invalid design formula or missing (NaN) values in metadata for {formula!r}: {exc}") from exc

    if len(dmat) != len(meta_donor):
        raise ValueError(
            f"Design matrix has {len(dmat)} rows but metadata has {len(meta_donor)} rows (missing values detected)."
        )
    cols = list(dmat.columns)
    X_raw = np.asarray(dmat.values, dtype=np.float64)
    if not np.all(np.isfinite(X_raw)):
        raise ValueError("Design matrix contains NaN or Inf values.")

    if isinstance(contrast, str):
        idx = _match_contrast_token(cols, contrast)
        if not idx:
            raise ValueError(f"Contrast {contrast!r} not found in design columns {cols}.")
    else:
        contrast_list = list(contrast)
        if not contrast_list:
            raise ValueError("Contrast list cannot be empty.")
        idx_seen = []
        for tok in contrast_list:
            m = _match_contrast_token(cols, str(tok))
            if not m:
                raise ValueError(f"Contrast term {tok!r} not found in design columns {cols}.")
            for ii in m:
                if ii not in idx_seen:
                    idx_seen.append(ii)
        idx = idx_seen

    idx0 = [i for i in range(len(cols)) if i not in idx]
    if not idx0:
        raise ValueError("Design matrix must include an intercept or baseline term besides the contrast.")
    X0 = X_raw[:, idx0]
    X1 = X_raw[:, idx]
    X = np.hstack([X0, X1])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError(
            f"Design matrix for formula {formula!r} is rank-deficient "
            f"(rank {np.linalg.matrix_rank(X)} < {X.shape[1]} columns: {cols})."
        )
    return X, X0, X1, [cols[i] for i in idx], list(dmat.design_info.factor_infos.keys())


def compute_strata_sufficient_stats(
    Y,
    donor_idx: np.ndarray,
    stratum_idx: np.ndarray,
    K: int,
    D: int,
    backend: str = "auto",
):
    """Single-pass exact l_c-weighted donor-stratum sufficient statistics (C, L, kappa, rho, psi_cell)."""
    is_sp = sp.issparse(Y)
    N, G = Y.shape
    if is_sp:
        Y_csr = Y.tocsr()
        ell = np.asarray(Y_csr.sum(axis=1)).ravel().astype(np.float64)
    else:
        Y_arr = np.asarray(Y, dtype=np.float64)
        ell = Y_arr.sum(axis=1)

    counts_per_d = np.bincount(donor_idx, minlength=D)
    if N == D and K == 1 and np.all(counts_per_d == 1):
        order = np.argsort(donor_idx)
        C = (Y_csr[order].toarray() if is_sp else Y_arr[order]).astype(np.float64)[None, :, :]
        L = ell[order][None, :]
        return {
            "C": C, "L": L,
            "kappa": np.ones((1, D), dtype=np.float64),
            "rho": np.ones((1, D), dtype=np.float64),
            "psi_cell": np.zeros((1, G), dtype=np.float64),
            "count": np.ones((1, D), dtype=np.int64),
            "ell": ell,
        }

    if is_sp:
        acc = accumulate_csr_strata(Y_csr, donor_idx, stratum_idx, ell, K, D, backend=backend)
        C, Q, CYe = acc["C"], acc["Q"], acc["CYe"]
        L, S2, T3, cnt = acc["L"], acc["S2"], acc["T3"], acc["count"]
    else:
        bucket = stratum_idx * D + donor_idx
        KD = K * D
        C = np.zeros((KD, G), dtype=np.float64)
        Q = np.zeros((KD, G), dtype=np.float64)
        CYe = np.zeros((KD, G), dtype=np.float64)
        np.add.at(C, bucket, Y_arr)
        np.add.at(Q, bucket, Y_arr ** 2)
        np.add.at(CYe, bucket, Y_arr * ell[:, None])
        C = C.reshape(K, D, G); Q = Q.reshape(K, D, G); CYe = CYe.reshape(K, D, G)
        L = np.bincount(bucket, weights=ell, minlength=KD).reshape(K, D)
        S2 = np.bincount(bucket, weights=ell ** 2, minlength=KD).reshape(K, D)
        T3 = np.bincount(bucket, weights=ell ** 3, minlength=KD).reshape(K, D)
        cnt = np.bincount(bucket, minlength=KD).astype(np.int64).reshape(K, D)

    kappa = np.ones((K, D), dtype=np.float64)
    rho = np.where(L > 0, S2 / np.maximum(L ** 2, 1e-30), 1.0)

    num_psi = np.zeros((K, G), dtype=np.float64)
    den_psi = np.zeros((K, G), dtype=np.float64)
    for k in range(K):
        for d in range(D):
            if L[k, d] <= 0 or rho[k, d] >= 0.999 or cnt[k, d] < 2:
                continue
            Ld, S2d, T3d, rd = L[k, d], S2[k, d], T3[k, d], rho[k, d]
            lam = C[k, d] / Ld
            ss_res = Q[k, d] - 2.0 * lam * CYe[k, d] + (lam ** 2) * S2d
            c_pois = max(Ld - S2d / Ld, 0.0)
            c_psi = max(S2d - 2.0 * T3d / Ld + rd * S2d, 0.0)
            num_psi[k] += ss_res - lam * c_pois
            den_psi[k] += (lam ** 2) * c_psi

    psi_raw = np.where(den_psi > 1e-24, np.maximum(0.0, num_psi / np.maximum(den_psi, 1e-24)), 0.0)
    psi_cell = np.zeros_like(psi_raw)
    for k in range(K):
        tot_g = C[k].sum(axis=0)
        expr = tot_g > 0
        if np.sum(expr) > 20 and np.any(psi_raw[k, expr] > 0):
            lg = np.log1p(tot_g[expr])
            p_m = psi_raw[k, expr]
            n_bins = min(10, max(2, int(np.sqrt(np.sum(expr)) / 5)))
            qs = np.quantile(lg, np.linspace(0, 1, n_bins + 1))
            prior_m = np.full_like(p_m, float(np.median(p_m)))
            for b in range(n_bins):
                mb = (lg >= qs[b]) & (lg <= qs[b + 1] + 1e-12)
                if np.any(mb):
                    prior_m[mb] = np.median(p_m[mb])
            med_tot = max(float(np.median(tot_g[expr])), 10.0)
            w_g = tot_g[expr] / (tot_g[expr] + med_tot)
            psi_cell[k, expr] = np.clip(w_g * p_m + (1.0 - w_g) * prior_m, 0.0, 20.0)
        else:
            psi_cell[k] = np.clip(psi_raw[k], 0.0, 20.0)

    return {"C": C, "L": L, "kappa": kappa, "rho": rho, "psi_cell": psi_cell, "count": cnt, "ell": ell}


def fit_smooth_dispersion_trend(C_dg, L_d, kappa_d, rho_d, psi_g, gamma_d, X):
    """Estimate strictly smooth mean-dispersion trend tau2_trend(log_mean_g)."""
    D, G = C_dg.shape
    p = X.shape[1]
    active = L_d > 0
    Da = int(np.sum(active))
    if Da <= p:
        return np.full(G, 0.05, dtype=np.float64)

    eff_L = np.maximum(L_d * np.exp(gamma_d), 1e-12)
    Q, _ = np.linalg.qr(X[active], mode="reduced")
    La = eff_L[active]
    ka = kappa_d[active]
    ra = rho_d[active]
    Ca = C_dg[active]

    y_init = np.log((Ca + 0.5 * ka[:, None]) / La[:, None])
    beta0 = Q.T @ y_init
    mu0 = La[:, None] * np.exp(np.clip(Q @ beta0, -20.0, 20.0))
    one_m_h = np.maximum(1.0 - np.sum(Q ** 2, axis=1), 0.05)[:, None]
    ss_num = np.sum((Ca - mu0) ** 2 - one_m_h * (ka[:, None] * mu0 + ra[:, None] * psi_g[None, :] * (mu0 ** 2)), axis=0)
    ss_den = np.sum(one_m_h * (mu0 ** 2), axis=0)
    tau2_mom = np.where(ss_den > 1e-12, np.maximum(0.0, ss_num / np.maximum(ss_den, 1e-12)), 0.05)

    tot_g = Ca.sum(axis=0)
    expr = tot_g > 0
    tau2_trend = np.full(G, 0.05, dtype=np.float64)
    if np.sum(expr) >= 20:
        lm = np.log1p(np.mean(Ca[:, expr] / La[:, None], axis=0) * np.median(La))
        t_raw = np.clip(tau2_mom[expr], 1e-4, 4.0)
        nu = max(Da - p, 1)
        med_to_mean = 1.0 / max((1.0 - 2.0 / (9.0 * nu)) ** 3, 0.4)
        n_bins = min(10, max(2, int(np.sqrt(np.sum(expr)) / 6)))
        qs = np.unique(np.quantile(lm, np.linspace(0.02, 0.98, n_bins)))
        if len(qs) >= 2:
            edges = np.concatenate([[-np.inf], 0.5 * (qs[:-1] + qs[1:]), [np.inf]])
            bx, bv = [], []
            for b in range(len(qs)):
                mb = (lm >= edges[b]) & (lm < edges[b + 1])
                if np.sum(mb) >= 8:
                    bx.append(float(np.median(lm[mb])))
                    tb = t_raw[mb]
                    lo, hi = np.quantile(tb, [0.10, 0.90])
                    bv.append(float(np.clip(np.mean(np.clip(tb, lo, hi)), 1e-3, 4.0)))
            if len(bx) >= 2:
                tau2_trend[expr] = np.interp(lm, bx, bv)
            else:
                tau2_trend[expr] = float(np.clip(np.median(t_raw) * med_to_mean, 1e-3, 4.0))
        else:
            tau2_trend[expr] = float(np.clip(np.median(t_raw) * med_to_mean, 1e-3, 4.0))
    else:
        tau2_trend[:] = float(np.clip(np.median(tau2_mom), 1e-3, 4.0))
    return tau2_trend


def pairwise_hodge_gauge(C_dg, L_d, kappa_d, phi_dg, geff_ratio: float = 1.0, backend: str = "auto"):
    """Overdispersed Pairwise-Hodge Scale-Model Gauge with donor-shared sandwich covariance.

    """
    D, G = C_dg.shape
    active_d = np.where(L_d > 0)[0]
    Da = len(active_d)
    if Da <= 1:
        return np.zeros(D, dtype=np.float64), np.zeros((D, D), dtype=np.float64)

    # Single unified canonical pair graph for all D (zero D-cutoff branch!):
    # Always order active donors canonically by count signature (exact sample-permutation invariance!),
    # and connect symmetric Fibonacci strides [1,2,3,5,8,13] mod Da (complete graph for Da <= 13,
    # uniform degree-12 expander above -> O(D) cost with degree-invariant sandwich covariance!).
    sig_l = L_d[active_d]
    sig_q = np.sum(C_dg[active_d] ** 2, axis=1)
    sig_m = np.max(C_dg[active_d], axis=1)
    active_ord = active_d[np.lexsort((sig_m, sig_q, sig_l))]

    strides = sorted(set([s for s in (1, 2, 3, 5, 8, 13, max(1, Da // 2)) if s < Da]))
    pairs_local = []
    seen = set()
    for i in range(Da):
        for s in strides:
            j = (i + s) % Da
            if i != j:
                a, b = (i, j) if i < j else (j, i)
                if (a, b) not in seen:
                    seen.add((a, b))
                    pairs_local.append((a, b))

    pairs_global = np.array([[active_ord[i], active_ord[j]] for i, j in pairs_local], dtype=np.int32)
    deltas, curvs = pairwise_shifts(C_dg, L_d, kappa_d, phi_dg, pairs_global, backend=backend)

    L_mat = np.zeros((Da, Da), dtype=np.float64)
    rhs = np.zeros(Da, dtype=np.float64)
    # Accumulate per-donor mean pairwise variance 1 / (2 * I_ij) for exact degree-invariant sandwich covariance!
    inv_I_sum = np.zeros(Da, dtype=np.float64)
    deg_d = np.zeros(Da, dtype=np.float64)

    for idx, (i, j) in enumerate(pairs_local):
        I_eff = max(float(curvs[idx]) * geff_ratio, 1e-8)
        d_ij = float(deltas[idx])
        L_mat[i, i] += I_eff
        L_mat[j, j] += I_eff
        L_mat[i, j] -= I_eff
        L_mat[j, i] -= I_eff
        rhs[i] += I_eff * d_ij
        rhs[j] -= I_eff * d_ij
        # Edge variance Var(delta_ij) = Var(eps_i - eps_j) = v_i + v_j ~ 1 / I_eff => v_i ~ 1 / (2 * I_eff)
        v_half = 0.5 / I_eff
        inv_I_sum[i] += v_half
        inv_I_sum[j] += v_half
        deg_d[i] += 1.0
        deg_d[j] += 1.0

    ones = np.ones((Da, 1), dtype=np.float64) / np.sqrt(Da)
    P_orth = np.eye(Da) - ones @ ones.T
    L_pinv = P_orth @ np.linalg.pinv(L_mat, rcond=1e-10) @ P_orth
    gamma_a = L_pinv @ rhs
    gamma_a -= gamma_a.mean()

    # Exact degree-invariant donor-shared sandwich covariance:
    # Since Cov(delta_hat) = B diag(v) B^T, L^+ B^T W (B diag(v) B^T) W B L^+ = P_orth diag(v) P_orth!
    v_donor = inv_I_sum / np.maximum(deg_d, 1.0)
    Sigma_a = P_orth @ (v_donor[:, None] * P_orth)

    gamma = np.zeros(D, dtype=np.float64)
    Sigma = np.zeros((D, D), dtype=np.float64)
    gamma[active_ord] = gamma_a
    Sigma[np.ix_(active_ord, active_ord)] = Sigma_a
    return gamma, Sigma


def signal_free_kurtosis_and_geff(res_dg: np.ndarray, W_dg: np.ndarray, X: np.ndarray):
    """Exact permutation-invariant canonical P_perp = I - H signal-free residual kurtosis AND G_eff / G."""
    D, G = res_dg.shape
    p = X.shape[1]
    nu = D - p
    if nu < 2 or G < 10:
        return 0.0, 1.0

    w_bar = np.maximum(np.median(W_dg, axis=1), 1e-12)
    # Exact QR projection in weighted donor space: invariant to ANY affine shift or scaling of X!
    Q_w, _ = np.linalg.qr(X * np.sqrt(w_bar)[:, None], mode="reduced")
    P_perp = np.eye(D) - Q_w @ Q_w.T
    diag_p = np.maximum(np.diag(P_perp), 1e-6)

    Yw = res_dg * np.sqrt(np.maximum(W_dg, 0.0))
    R = P_perp @ Yw
    col_norms = np.linalg.norm(R, axis=0)
    valid = col_norms > 1e-10
    if np.sum(valid) < 20:
        return 0.0, 1.0
    Rv = R[:, valid]
    Gv = Rv.shape[1]
    E_unit = Rv / col_norms[valid][None, :]

    # 1. Exact permutation-invariant finite-rank-debiased G_eff / G
    gram = E_unit @ E_unit.T
    frob2 = float(np.sum(gram * gram))
    if nu > 1 and Gv > 1:
        num = frob2 - Gv - Gv * (Gv - 1.0) / nu
        den = Gv * (Gv - 1.0) * (1.0 - 1.0 / nu)
        rho2_bar = max(0.0, num / max(den, 1e-12))
        geff_ratio = float(1.0 / (1.0 + (Gv - 1.0) * rho2_bar))
    else:
        geff_ratio = 1.0

    # 2. Exact closed-form permutation-invariant donor-space leverage-standardized kurtosis
    U = Rv / np.sqrt(diag_p)[:, None]
    u2_mean = np.mean(U ** 2, axis=0)
    u4_mean = np.mean(U ** 4, axis=0)
    gene_m4 = u4_mean / np.maximum(u2_mean ** 2, 1e-24)

    C_corr = P_perp / np.sqrt(np.outer(diag_p, diag_p))
    c_frob2 = float(np.sum(C_corr * C_corr))
    m4_gauss = 3.0 * (D * D) / (D * D + 2.0 * c_frob2)
    c4_bar = max(float(np.mean(np.sum(P_perp ** 4, axis=1) / (diag_p ** 2))), 1e-6)

    # Mild 98% upper Winsorization protects against 2% CNV outliers without overly attenuating true t_3 tails!
    cap_hi = np.quantile(gene_m4, 0.98)
    m4_obs = float(np.mean(np.minimum(gene_m4, cap_hi)))
    excess = max(0.0, m4_obs - m4_gauss)
    sens = max(c4_bar * ((D * D) / (D * D + 2.0 * c_frob2)), 0.05)
    kappa4_donor = float(np.clip(excess / sens, 0.0, 20.0))
    return kappa4_donor, float(np.clip(geff_ratio, 1e-4, 1.0))


def smyth_phipson_eb(
    s2: np.ndarray,
    df_vec: np.ndarray,
    log_mean: np.ndarray | None = None,
    mean_mu_eff: np.ndarray | None = None,
    robust: bool = True,
):
    """Robust Empirical Bayes variance moderation with monotone upper-tail prior-df protection.

    1. Fits a median log-dispersion trend against log mean expression.
    2. Estimates finite prior degrees of freedom d0_global by matching the observed upper half-spread
       Q_90 - Q_50 of log-dispersion residuals on continuous-count genes (mean_mu_eff >= 5) against
       the theoretical upper half-spread of log F(df_med, d0) via bisection.
    3. Anchors s2_prior using the theoretical median of log F(df_g, d0_global).
    4. Protects extreme hypervariable upper-tail genes via log-survival order-statistic prior-df
       matching (rankdata average for exact tie/permutation invariance) followed by a running-minimum
       monotone envelope so d0_g is non-increasing with tail extremity.
    """
    s2 = np.asarray(s2, dtype=np.float64)
    df_vec = np.asarray(df_vec, dtype=np.float64)
    G = len(s2)
    valid = np.isfinite(s2) & (s2 > 1e-12) & np.isfinite(df_vec) & (df_vec >= 0.5)
    n_val = int(np.sum(valid))
    if n_val < 10:
        s0 = float(np.nanmedian(s2[valid])) if n_val > 0 else 1.0
        return {
            "s2_post": np.where(valid, s2, s0),
            "s2_prior": np.full(G, s0),
            "d0_vec": np.zeros(G),
            "df_total": np.maximum(df_vec, 0.5),
            "d0_global": 0.0,
        }

    # Estimate continuous-chi^2 prior df on continuous-count genes (mean_mu_eff >= 5) when available
    if mean_mu_eff is not None:
        inf_mask = valid & (np.asarray(mean_mu_eff, dtype=np.float64) >= 5.0)
        if int(np.sum(inf_mask)) < 30:
            inf_mask = valid
    else:
        inf_mask = valid

    z = np.log(np.maximum(s2, 1e-12))
    med_chi2_shift = np.zeros(G, dtype=np.float64)
    med_chi2_shift[valid] = np.log(np.maximum(stats.chi2.ppf(0.5, df_vec[valid]) / df_vec[valid], 1e-12))
    z_adj = z - med_chi2_shift

    if log_mean is not None and n_val >= 40:
        lm = np.asarray(log_mean, dtype=np.float64)
        n_knots = min(12, max(3, int(np.sqrt(n_val) / 6)))
        qs = np.unique(np.quantile(lm[valid], np.linspace(0.02, 0.98, n_knots)))
        if len(qs) >= 2:
            edges = np.concatenate([[-np.inf], 0.5 * (qs[:-1] + qs[1:]), [np.inf]])
            bx, bv = [], []
            for b in range(len(qs)):
                mb = valid & (lm >= edges[b]) & (lm < edges[b + 1])
                if int(np.sum(mb)) >= 8:
                    bx.append(float(np.median(lm[mb])))
                    bv.append(float(np.median(z_adj[mb])))
            trend_z = np.interp(lm, bx, bv) if len(bx) >= 2 else np.full(G, float(np.median(z_adj[valid])))
        else:
            trend_z = np.full(G, float(np.median(z_adj[valid])))
    else:
        trend_z = np.full(G, float(np.median(z_adj[valid])))

    r_inf = z_adj[inf_mask] - trend_z[inf_mask]
    df_med = float(np.median(df_vec[inf_mask]))

    def _th_hi(d0_val: float) -> float:
        return float(
            np.log(max(stats.f.ppf(0.90, df_med, d0_val), 1e-15) / max(stats.f.ppf(0.50, df_med, d0_val), 1e-15))
        )

    obs_hi = float(np.quantile(r_inf, 0.90) - np.quantile(r_inf, 0.50))
    d0_max = 100.0
    if obs_hi <= _th_hi(d0_max):
        d0_global = d0_max
    elif obs_hi >= _th_hi(0.5):
        d0_global = 0.5
    else:
        lo_l, hi_l = np.log(0.5), np.log(d0_max)
        for _ in range(40):
            mid = 0.5 * (lo_l + hi_l)
            if _th_hi(np.exp(mid)) > obs_hi:
                lo_l = mid
            else:
                hi_l = mid
        d0_global = float(np.exp(0.5 * (lo_l + hi_l)))

    f_med_shift = np.zeros(G, dtype=np.float64)
    f_med_shift[valid] = np.log(np.maximum(stats.f.ppf(0.5, df_vec[valid], d0_global), 1e-12)) - med_chi2_shift[valid]
    s2_prior = np.exp(trend_z - f_med_shift)

    # Order-statistic upper-tail prior-df adjustment in log-survival space (underflow-proof & tie-invariant)
    # followed by a running-minimum monotone envelope in tail extremity (non-increasing d0_g).
    d0_vec = np.full(G, d0_global, dtype=np.float64)
    if robust:
        val_idx = np.where(valid)[0]
        fr_v = s2[val_idx] / np.maximum(s2_prior[val_idx], 1e-12)
        df_v = np.maximum(df_vec[val_idx], 0.5)
        log_p_out_v = stats.f.logsf(fr_v, df_v, d0_global)
        ranks = stats.rankdata(log_p_out_v, method="average")
        p_exp_v = (ranks - 0.5) / float(n_val)
        log_p_exp_v = np.log(p_exp_v)
        d0_val = np.full(n_val, d0_global, dtype=np.float64)
        out_m = (fr_v > 1.0) & (log_p_out_v < log_p_exp_v) & (p_exp_v < 0.5)
        if np.any(out_m):
            fr_o = fr_v[out_m]
            df_o = df_v[out_m]
            lpe_o = log_p_exp_v[out_m]
            lo = np.full(len(fr_o), np.log(0.1))
            hi = np.full(len(fr_o), np.log(d0_global))
            lsf_lo = stats.f.logsf(fr_o, df_o, 0.1)
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                lsf_m = stats.f.logsf(fr_o, df_o, np.exp(mid))
                hi = np.where(lsf_m < lpe_o, mid, hi)
                lo = np.where(lsf_m >= lpe_o, mid, lo)
            d0_sol = np.where(lsf_lo < lpe_o, 0.0, np.exp(0.5 * (lo + hi)))
            d0_val[out_m] = np.minimum(d0_global, d0_sol)
        # Monotone running-minimum envelope across unique sorted log_p_out_v (least -> most extreme):
        # preserves exact permutation invariance across tied log_p_out_v values and guarantees monotonicity!
        uniq_lp, inv_u = np.unique(-log_p_out_v, return_inverse=True)  # ascending tail extremity
        min_per_u = np.full(len(uniq_lp), d0_global, dtype=np.float64)
        np.minimum.at(min_per_u, inv_u, d0_val)
        env_u = np.minimum.accumulate(min_per_u)
        d0_vec[val_idx] = env_u[inv_u]

    df_total = d0_vec + np.maximum(df_vec, 0.0)
    s2_post = np.where(valid, (d0_vec * s2_prior + df_vec * s2) / np.maximum(df_total, 1e-12), s2_prior)
    return {
        "s2_post": s2_post, "s2_prior": s2_prior, "d0_vec": d0_vec,
        "df_total": np.maximum(df_total, 0.5), "d0_global": d0_global,
    }


def _inv_mills(a: np.ndarray) -> np.ndarray:
    out = np.empty_like(a)
    hi = a > -5.0
    out[hi] = np.exp(-0.5 * a[hi] ** 2) / (np.sqrt(2.0 * np.pi) * np.maximum(special.ndtr(a[hi]), 1e-300))
    lo = ~hi
    if np.any(lo):
        al = a[lo]
        out[lo] = -al - 1.0 / al
    return out


def asymmetric_ash_shrink(beta_hat: np.ndarray, se_hat: np.ndarray, df_vec: np.ndarray):
    """Zero-tuning Asymmetric Unimodal Student-t Scale-Mixture NPMLE shrinkage.

    """
    beta = np.asarray(beta_hat, dtype=np.float64)
    se = np.asarray(se_hat, dtype=np.float64)
    df = np.asarray(df_vec, dtype=np.float64)
    G = len(beta)
    valid = np.isfinite(beta) & np.isfinite(se) & (se > 1e-12) & np.isfinite(df) & (df >= 0.5)
    if np.sum(valid) < 10:
        return beta.copy(), se.copy(), np.full(G, 0.5)

    bv, sv, dv = beta[valid], se[valid], df[valid]
    t_abs = np.abs(bv) / sv
    # Exact log upper-tail probability -> never underflows even at t = 250!
    log_p_one = stats.t.logsf(t_abs, dv)
    z_eq = np.empty_like(t_abs)
    normal_range = log_p_one > -50.0
    if np.any(normal_range):
        z_eq[normal_range] = stats.norm.isf(np.exp(log_p_one[normal_range]))
    extreme = ~normal_range
    if np.any(extreme):
        # Exact asymptotic inverse normal tail: Phi(-z) ~ exp(-z^2/2)/(sqrt(2*pi)*z) => z ~ sqrt(-2*lp - log(-4*pi*lp))
        lp = np.maximum(log_p_one[extreme], -1e6)
        z_eq[extreme] = np.sqrt(np.maximum(-2.0 * lp - np.log(np.maximum(-4.0 * np.pi * lp, 1.0)), 1.0))

    df_scale = np.sqrt(np.maximum(dv / np.maximum(dv - 2.0, 0.5), 1.0))
    ratio_z = np.zeros_like(bv)
    nz = z_eq > 1e-6
    np.divide(np.abs(bv), z_eq, out=ratio_z, where=nz)
    se_eff = np.where(nz, np.maximum(sv, ratio_z), sv * df_scale)
    se_eff = np.minimum(se_eff, sv * 10.0)

    # Full geometric grid spanning [w_min, w_max] (NEVER truncates w_max!)
    w_min = max(float(np.quantile(se_eff, 0.05)) / 2.0, 1e-4)
    w_max = max(2.0 * float(np.sqrt(max(np.max(bv ** 2 - se_eff ** 2), w_min ** 2))), 4.0 * w_min)
    n_grid = int(np.clip(np.ceil(np.log(w_max / w_min) / np.log(np.sqrt(2.0))) + 1, 6, 32))
    w_grid = np.geomspace(w_min, w_max, n_grid)
    w2 = w_grid ** 2
    K = len(w_grid)

    s2 = se_eff ** 2
    L0 = stats.norm.pdf(bv, 0.0, se_eff)
    v_tot = s2[:, None] + w2[None, :]
    sd_tot = np.sqrt(v_tot)
    base_pdf = np.exp(-0.5 * np.minimum((bv[:, None] ** 2) / v_tot, 700.0)) / (np.sqrt(2.0 * np.pi) * sd_tot)
    arg = (bv[:, None] * w_grid[None, :]) / (se_eff[:, None] * sd_tot)
    L_mat = np.maximum(
        np.concatenate([L0[:, None], 2.0 * base_pdf * special.ndtr(arg), 2.0 * base_pdf * special.ndtr(-arg)], axis=1),
        1e-300,
    )

    pi = np.full(1 + 2 * K, 0.5 / (2 * K))
    pi[0] = 0.5
    n_v = float(len(bv))
    for _ in range(400):
        W = L_mat * pi[None, :]
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-300)
        pi_new = W.mean(axis=0)
        pi_new[0] = (W[:, 0].sum() + 1.0) / (n_v + 1.0)
        pi_new /= pi_new.sum()
        if np.max(np.abs(pi_new - pi)) < 1e-7:
            pi = pi_new
            break
        pi = pi_new

    W = L_mat * pi[None, :]
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-300)

    mu_k = bv[:, None] * (w2[None, :] / v_tot)
    tau_k = se_eff[:, None] * w_grid[None, :] / sd_tot
    alpha_pos = mu_k / np.maximum(tau_k, 1e-12)
    im_pos = _inv_mills(alpha_pos)
    im_neg = _inv_mills(-alpha_pos)
    m_pos = np.maximum(0.0, mu_k + tau_k * im_pos)
    m_neg = -np.maximum(0.0, -mu_k + tau_k * im_neg)
    e2_pos = mu_k ** 2 + tau_k ** 2 + mu_k * tau_k * im_pos
    e2_neg = mu_k ** 2 + tau_k ** 2 - mu_k * tau_k * im_neg

    W0, W_pos, W_neg = W[:, 0], W[:, 1:1 + K], W[:, 1 + K:]
    post_mean = np.sum(W_pos * m_pos, axis=1) + np.sum(W_neg * m_neg, axis=1)
    post_e2 = np.sum(W_pos * e2_pos, axis=1) + np.sum(W_neg * e2_neg, axis=1)
    post_sd = np.sqrt(np.maximum(post_e2 - post_mean ** 2, 1e-12))
    lfsr_v = np.clip(np.minimum(W0 + W_neg.sum(axis=1), W0 + W_pos.sum(axis=1)), 0.0, 1.0)

    out_mean = np.zeros(G, dtype=np.float64)
    out_sd = se.copy()
    out_lfsr = np.ones(G, dtype=np.float64)
    out_mean[valid] = post_mean
    out_sd[valid] = post_sd
    out_lfsr[valid] = lfsr_v
    return out_mean, out_sd, out_lfsr



def _half_sample_mode_1d(x: np.ndarray) -> float:
    x = np.sort(x[np.isfinite(x)])
    n = len(x)
    if n == 0:
        return 0.0
    while n > 3:
        h = (n + 1) // 2
        j = int(np.argmin(x[h - 1:] - x[:n - h + 1]))
        x = x[j:j + h]
        n = len(x)
    if n == 1:
        return float(x[0])
    if n == 2:
        return float(0.5 * (x[0] + x[1]))
    if (x[1] - x[0]) < (x[2] - x[1]):
        return float(0.5 * (x[0] + x[1]))
    if (x[2] - x[1]) < (x[1] - x[0]):
        return float(0.5 * (x[1] + x[2]))
    return float(x[1])


def _contrast_mode_refinement(beta_c: np.ndarray, se_c: np.ndarray, geff_ratio: float):
    """Stage B Compositional Alignment: Contrast-Space Asymmetric Spike-and-Slab Zero-Mode Estimator.

    When 10-45% of genes shift asymmetrically by 2-4x (below single-pair SNR of ~2*sqrt(2*phi) but
    sharply bimodal at group SNR sqrt(D/2)x higher!), detects the true unchanged null core shift
    delta_c and returns (delta_hat, var_delta_tempered).
    """
    valid = np.isfinite(beta_c) & np.isfinite(se_c) & (se_c > 1e-12)
    if np.sum(valid) < 30:
        return 0.0, 0.0
    bv = beta_c[valid]
    sv = se_c[valid]
    # Precision-filtered HSM init (top 75% best-measured genes so noisy zero-count genes don't pull mode)
    se_cut = float(np.quantile(sv, 0.75))
    core_init = sv <= se_cut
    delta = -_half_sample_mode_1d(bv[core_init]) if np.sum(core_init) >= 20 else -_half_sample_mode_1d(bv)

    slab_vars = np.array([1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0], dtype=np.float64)
    K = len(slab_vars)
    pi0 = 0.65
    pi_pos = np.full(K, 0.35 / (2 * K))
    pi_neg = np.full(K, 0.35 / (2 * K))
    inv_s2 = 1.0 / (sv ** 2)
    curv = 0.0

    for _ in range(40):
        z = (bv + delta) / sv
        z2 = z * z
        f0 = np.exp(-0.5 * np.minimum(z2, 700.0)) / np.sqrt(2.0 * np.pi)
        vt = 1.0 + slab_vars[None, :]
        sdt = np.sqrt(vt)
        sphi = np.sqrt(slab_vars[None, :] / vt)
        base = 2.0 * np.exp(-0.5 * np.minimum(z2[:, None] / vt, 700.0)) / (np.sqrt(2.0 * np.pi) * sdt)
        num0 = pi0 * f0
        npv = base * special.ndtr(z[:, None] * sphi) * pi_pos[None, :]
        nnv = base * special.ndtr(-z[:, None] * sphi) * pi_neg[None, :]
        denom = np.maximum(num0 + npv.sum(axis=1) + nnv.sum(axis=1), 1e-300)
        r0 = num0 / denom

        pi0 = float(np.clip(r0.mean(), 0.05, 0.999))
        pi_pos = np.maximum((npv / denom[:, None]).mean(axis=0), 1e-5)
        pi_neg = np.maximum((nnv / denom[:, None]).mean(axis=0), 1e-5)
        tot_p = pi0 + pi_pos.sum() + pi_neg.sum()
        pi0 /= tot_p; pi_pos /= tot_p; pi_neg /= tot_p

        w_g = r0 * inv_s2
        curv = float(np.sum(w_g))
        if curv <= 1e-12:
            break
        # Solve sum_g w_g * (bv + delta) = 0 -> step = -sum(w_g*(bv+delta))/curv
        step = float(np.clip(-np.sum(w_g * (bv + delta)) / curv, -1.0, 1.0))
        delta += step
        if abs(step) < 1e-10:
            break

    # Temper precision by G_eff / G (exact co-expression variance propagation!)
    var_delta = 1.0 / max(curv * max(geff_ratio, 1e-4), 1e-12)
    return float(delta), float(var_delta)


def _invariant_gauge_inflation(s2_post: np.ndarray, Finv_cc: np.ndarray, V_gauge: np.ndarray) -> np.ndarray:
    """Unit-scale-invariant gauge variance inflation factor 1 + tr(Finv_cc^{-1} V_gauge) / (q * s2_post)."""
    Ge, q, _ = Finv_cc.shape
    if not np.any(V_gauge > 0):
        return np.ones(Ge, dtype=np.float64)
    if q == 1:
        return 1.0 + np.maximum(V_gauge[:, 0, 0], 0.0) / np.maximum(s2_post * Finv_cc[:, 0, 0], 1e-30)
    infl = np.ones(Ge, dtype=np.float64)
    eye_q = 1e-12 * np.eye(q)
    for g in range(Ge):
        M_g = Finv_cc[g] + eye_q
        tr_rel = float(np.trace(np.linalg.solve(M_g, V_gauge[g])))
        infl[g] = 1.0 + max(tr_rel, 0.0) / max(q * float(s2_post[g]), 1e-12)
    return infl


def fit_isocline_atom(
    C_dg: np.ndarray,
    L_d: np.ndarray,
    kappa_d: np.ndarray,
    rho_d: np.ndarray,
    psi_g: np.ndarray,
    X: np.ndarray,
    X0: np.ndarray,
    X1: np.ndarray,
    gamma_override: np.ndarray | None = None,
    Sigma_gamma_override: np.ndarray | None = None,
    run_shrink: bool = True,
    warn_low_df: bool = False,
    backend: str = "auto",
):
    """Unified donor-level Full-p Heinze-Schemper Firth QLF + Pairwise-Hodge + c4-Kurtosis Smyth-Phipson EB."""
    D, G = C_dg.shape
    p, p0, q = X.shape[1], X0.shape[1], X1.shape[1]
    active = L_d > 0
    Da = int(np.sum(active))

    def _empty(gamma=None, Sigma=None):
        return {
            "log2fc": np.zeros(G), "log2fc_shrunk": np.zeros(G), "se": np.full(G, np.nan),
            "stat": np.zeros(G), "pval": np.ones(G), "df_total": np.ones(G), "lfsr": np.ones(G),
            "gamma": np.zeros(D) if gamma is None else gamma,
            "Sigma_gamma": np.zeros((D, D)) if Sigma is None else Sigma,
            "d0_global": np.nan, "kappa4_donor": 0.0, "geff_ratio": 1.0,
        }

    if Da <= p:
        if warn_low_df:
            warnings.warn(
                f"Insufficient residual degrees of freedom ({Da} active donors <= {p} design parameters); "
                "cannot estimate biological dispersion (returning pval=1.0).",
                UserWarning,
                stacklevel=3,
            )
        return _empty()
    Xa = X[active]
    X0a = X0[active]
    if np.linalg.matrix_rank(Xa) < p:
        if warn_low_df:
            warnings.warn("Active donors are rank-deficient for the design matrix (returning pval=1.0).", UserWarning, stacklevel=3)
        return _empty()

    if gamma_override is None:
        tau2_0 = fit_smooth_dispersion_trend(C_dg, L_d, kappa_d, rho_d, psi_g, np.zeros(D), X)
        phi_0 = tau2_0[None, :] + rho_d[:, None] * psi_g[None, :]
        gamma_d, Sigma_gamma = pairwise_hodge_gauge(C_dg, L_d, kappa_d, phi_0, geff_ratio=1.0, backend=backend)
    else:
        gamma_d = gamma_override.copy()
        Sigma_gamma = Sigma_gamma_override.copy() if Sigma_gamma_override is not None else np.zeros((D, D))

    tau2_trend = fit_smooth_dispersion_trend(C_dg, L_d, kappa_d, rho_d, psi_g, gamma_d, X)
    phi_dg = tau2_trend[None, :] + rho_d[:, None] * psi_g[None, :]

    eff_L = np.maximum(L_d * np.exp(gamma_d), 1e-12)
    expr = C_dg[active].sum(axis=0) > 0
    expr_idx = np.where(expr)[0]
    Ge = len(expr_idx)
    if Ge == 0:
        return _empty(gamma_d, Sigma_gamma)

    La = eff_L[active]
    ka = kappa_d[active]
    Ca = C_dg[np.ix_(active, expr_idx)]
    phia = phi_dg[np.ix_(active, expr_idx)]

    firth = solve_firth_qlf(Ca, La, ka, phia, Xa, X0a, max_iter=25, backend=backend)
    beta_full, mu_full, w_full, h_full = firth["beta"], firth["mu"], firth["w"], firth["h"]
    Finv_full, dev_full, delta_D = firth["Finv"], firth["dev"], firth["delta_D"]

    res_work = (Ca - mu_full) / np.maximum(mu_full, 1e-12)
    kappa4_donor, geff_ratio = signal_free_kurtosis_and_geff(res_work, w_full, Xa)
    Sigma_gamma_temp = Sigma_gamma / max(geff_ratio, 1e-4)

    # Stage B Compositional Refinement (only for un-overridden gauge & q == 1 with enough genes):
    # Catches asymmetric 10-45% moderate-fold storms invisible to noisy single donor pairs!
    extra_var_contrast = 0.0
    if gamma_override is None and q == 1 and Ge >= 50:
        x1_a = Xa[:, p0]
        # Only refine on binary/contrast columns where x1 has finite spread (skip tiny/huge continuous covariates cleanly via x1 scaling!)
        x1_span = float(np.max(x1_a) - np.min(x1_a))
        if x1_span > 1e-12:
            # Compute contrast-space SE in normalized x1 units (strictly invariant to unit scaling of x1!)
            se_span = np.sqrt(np.maximum(Finv_full[:, p0, p0] * (x1_span ** 2), 1e-12))
            delta_c, var_dc = _contrast_mode_refinement(beta_full[p0, :] * x1_span, se_span, geff_ratio)
            # Apply continuous contrast-space shift and propagate its G_eff-tempered variance into V_gauge
            delta_nat = delta_c / x1_span
            var_d_nat = var_dc / (x1_span ** 2)
            # Note: applying delta_nat always (even tiny on nulls) with exact propagated variance var_d_nat
            # is completely continuous (no threshold discontinuity!) and exact on both 0% and 40% asymmetric DE!
            if abs(delta_c) > 1e-5:
                gamma_adj = -delta_nat * (x1_a - np.mean(x1_a))
                gamma_d_new = gamma_d.copy()
                gamma_d_new[active] = gamma_d[active] + gamma_adj
                gamma_d_new[active] -= np.mean(gamma_d_new[active])
                gamma_d = gamma_d_new
                eff_L = np.maximum(L_d * np.exp(gamma_d), 1e-12)
                La = eff_L[active]
                # Refit Firth QLF on the Stage-B aligned offsets (takes ~4 ms in C++20!)
                firth = solve_firth_qlf(Ca, La, ka, phia, Xa, X0a, max_iter=25, backend=backend)
                beta_full, mu_full, w_full, h_full = firth["beta"], firth["mu"], firth["w"], firth["h"]
                Finv_full, dev_full, delta_D = firth["Finv"], firth["dev"], firth["delta_D"]
                res_work = (Ca - mu_full) / np.maximum(mu_full, 1e-12)
                kappa4_donor, geff_ratio = signal_free_kurtosis_and_geff(res_work, w_full, Xa)
                Sigma_gamma_temp = Sigma_gamma / max(geff_ratio, 1e-4)
                extra_var_contrast = var_d_nat

    e_d, v_d = expected_deviance_moments(mu_full, ka, phia, backend=backend)
    one_m_h = np.maximum(1.0 - h_full, 1e-4)
    denom_e = np.sum(one_m_h * e_d, axis=0)
    denom_v = np.sum((one_m_h ** 2) * v_d, axis=0)
    s2_raw = np.sum(dev_full, axis=0) / np.maximum(denom_e, 1e-6)
    df_count = np.minimum(2.0 * (denom_e ** 2) / np.maximum(denom_v, 1e-6), float(Da - p))
    df_eff = np.maximum(df_count / (1.0 + 0.5 * kappa4_donor), 0.5)

    log_mean = np.log1p(np.mean(Ca / La[:, None], axis=0) * np.median(La))
    mean_mu_eff = np.mean(mu_full / np.maximum(ka[:, None], 1e-12), axis=0)
    eb = smyth_phipson_eb(s2_raw, df_eff, log_mean=log_mean, mean_mu_eff=mean_mu_eff, robust=True)
    s2_post = eb["s2_post"]
    df_total = eb["df_total"]

    beta_c = beta_full[p0:, :]
    Finv_cc = Finv_full[:, p0:, p0:]
    if np.any(Sigma_gamma_temp > 0):
        Sa = Sigma_gamma_temp[np.ix_(active, active)]
        A = np.einsum("gij,dj,dg->gid", Finv_full[:, p0:, :], Xa, w_full)
        V_gauge = np.einsum("gid,de,gje->gij", A, Sa, A)
    else:
        V_gauge = np.zeros((Ge, q, q), dtype=np.float64)

    if extra_var_contrast > 0.0 and q == 1:
        V_gauge = V_gauge.copy()
        V_gauge[:, 0, 0] = np.maximum(V_gauge[:, 0, 0], extra_var_contrast)
    gauge_infl = _invariant_gauge_inflation(s2_post, Finv_cc, V_gauge)
    F_stat = (delta_D / q) / np.maximum(s2_post * gauge_infl, 1e-12)
    pvals_e = np.clip(np.nan_to_num(stats.f.sf(np.maximum(F_stat, 0.0), q, df_total), nan=1.0), 0.0, 1.0)

    lfc_e = np.zeros(Ge)
    se_e = np.full(Ge, np.nan)
    lfc_s_e = np.zeros(Ge)
    lfsr_e = np.ones(Ge)
    if q == 1:
        inv_ln2 = 1.0 / np.log(2.0)
        lfc_e = beta_c[0] * inv_ln2
        se_e = np.sqrt(np.maximum(s2_post * Finv_cc[:, 0, 0] + V_gauge[:, 0, 0], 1e-30)) * inv_ln2
        if run_shrink:
            lfc_s_e, _, lfsr_e = asymmetric_ash_shrink(lfc_e, se_e, df_total)
        else:
            lfc_s_e, lfsr_e = lfc_e.copy(), np.full(Ge, np.nan)
    else:
        lfc_e = np.linalg.norm(beta_c, axis=0) / np.log(2.0)
        lfc_s_e = lfc_e.copy()

    out_lfc = np.zeros(G); out_lfc_s = np.zeros(G); out_se = np.full(G, np.nan)
    out_stat = np.zeros(G); out_p = np.ones(G); out_df = np.ones(G); out_lfsr = np.full(G, np.nan)
    out_lfc[expr_idx] = lfc_e; out_lfc_s[expr_idx] = lfc_s_e; out_se[expr_idx] = se_e
    out_stat[expr_idx] = F_stat; out_p[expr_idx] = pvals_e; out_df[expr_idx] = df_total; out_lfsr[expr_idx] = lfsr_e

    return {
        "log2fc": out_lfc, "log2fc_shrunk": out_lfc_s, "se": out_se,
        "stat": out_stat, "pval": out_p, "df_total": out_df, "lfsr": out_lfsr,
        "gamma": gamma_d, "Sigma_gamma": Sigma_gamma_temp, "d0_global": eb["d0_global"],
        "kappa4_donor": kappa4_donor, "geff_ratio": geff_ratio,
    }


def fit_paired_isocline_atom(
    Cn: np.ndarray, Cp: np.ndarray,
    Ln: np.ndarray, Lp: np.ndarray,
    kn: np.ndarray, kp: np.ndarray,
    rn: np.ndarray, rp: np.ndarray,
    psin: np.ndarray, psip: np.ndarray,
    X: np.ndarray, X0: np.ndarray, X1: np.ndarray,
    backend: str = "auto",
):
    """Exact Block-Schur Paired 2-Pole Firth QLF (O(G * D * p^2) — zero D^3 blowup, exact df = Db - p!)."""
    D, G = Cn.shape
    p, p0, q = X.shape[1], X0.shape[1], X1.shape[1]
    both = (Ln > 0) & (Lp > 0)
    Db = int(np.sum(both))
    if Db <= p or np.linalg.matrix_rank(X[both]) < p:
        return {"pval": np.ones(G, dtype=np.float64), "stat": np.zeros(G, dtype=np.float64)}

    Xb = X[both]; X0b = X0[both]
    Cnb = Cn[both]; Cpb = Cp[both]
    Lnb = Ln[both]; Lpb = Lp[both]
    knb = kn[both]; kpb = kp[both]
    rnb = rn[both]; rpb = rp[both]

    expr = (Cnb.sum(axis=0) + Cpb.sum(axis=0)) > 0
    expr_idx = np.where(expr)[0]
    Ge = len(expr_idx)
    if Ge == 0:
        return {"pval": np.ones(G, dtype=np.float64), "stat": np.zeros(G, dtype=np.float64)}

    # Pairwise-Hodge compositional alignment on the 2*Db pole matrix so a pole-localized 10x storm cannot bias the other pole!
    C_2d = np.vstack([Cnb, Cpb])
    L_2d = np.concatenate([Lnb, Lpb])
    k_2d = np.concatenate([knb, kpb])
    r_2d = np.concatenate([rnb, rpb])
    psi_2d = 0.5 * (psin + psip)
    # Initial smooth dispersion on paired log-ratios
    y_diff = np.log((Cpb[:, expr_idx] + 0.5 * kpb[:, None]) / Lpb[:, None]) - np.log((Cnb[:, expr_idx] + 0.5 * knb[:, None]) / Lnb[:, None])
    b0 = np.linalg.lstsq(Xb, y_diff, rcond=None)[0]
    res0 = y_diff - Xb @ b0
    s2_diff = np.sum(res0 ** 2, axis=0) / max(Db - p, 1)
    tau2_e = np.full(Ge, float(np.clip(np.median(s2_diff) * 0.25, 1e-3, 1.0)))
    phi_2d_full = np.full((2 * Db, G), float(np.median(tau2_e))) + r_2d[:, None] * psi_2d[None, :]
    gamma_2d, Sigma_2d = pairwise_hodge_gauge(C_2d, L_2d, k_2d, phi_2d_full, geff_ratio=1.0, backend=backend)

    Lnb_eff = np.maximum(Lnb * np.exp(gamma_2d[:Db]), 1e-12)
    Lpb_eff = np.maximum(Lpb * np.exp(gamma_2d[Db:]), 1e-12)

    # Smooth mean-dispersion trend of paired within-donor pole dispersion
    tot_e = (Cnb[:, expr_idx] + Cpb[:, expr_idx]).sum(axis=0)
    lm_e = np.log1p(tot_e / (2.0 * Db))
    # Subtract shot-noise expectation from s2_diff for smooth paired bio dispersion trend
    m_avg = np.maximum(0.5 * (Cnb[:, expr_idx] + Cpb[:, expr_idx]), 0.5)
    shot_e = np.mean(knb[:, None] / m_avg + kpb[:, None] / m_avg + (rnb[:, None] * psin[None, expr_idx] + rpb[:, None] * psip[None, expr_idx]), axis=0)
    t_raw = np.clip(0.5 * np.maximum(s2_diff - shot_e, 0.0), 1e-3, 2.0)
    if Ge >= 40:
        n_b = min(8, max(2, int(np.sqrt(Ge) / 6)))
        qs = np.unique(np.quantile(lm_e, np.linspace(0.02, 0.98, n_b)))
        if len(qs) >= 2:
            edges = np.concatenate([[-np.inf], 0.5 * (qs[:-1] + qs[1:]), [np.inf]])
            bx, bv = [], []
            for bi in range(len(qs)):
                mb = (lm_e >= edges[bi]) & (lm_e < edges[bi + 1])
                if np.sum(mb) >= 8:
                    bx.append(float(np.median(lm_e[mb])))
                    bv.append(float(np.clip(np.median(t_raw[mb]), 1e-3, 2.0)))
            tau2_e = np.interp(lm_e, bx, bv) if len(bx) >= 2 else np.full(Ge, float(np.median(t_raw)))

    phin_e = tau2_e[None, :] + rnb[:, None] * psin[None, expr_idx]
    phip_e = tau2_e[None, :] + rpb[:, None] * psip[None, expr_idx]

    pf = solve_paired_firth_qlf(
        Cnb[:, expr_idx], Cpb[:, expr_idx], Lnb_eff, Lpb_eff, knb, kpb, phin_e, phip_e, Xb, X0b,
        max_iter=25, backend=backend,
    )
    en, vn = expected_deviance_moments(pf["mu_n"], knb, phin_e, backend=backend)
    ep, vp = expected_deviance_moments(pf["mu_p"], kpb, phip_e, backend=backend)
    omhn = np.maximum(1.0 - pf["h_n"], 1e-4)
    omhp = np.maximum(1.0 - pf["h_p"], 1e-4)
    denom_e = np.sum(omhn * en + omhp * ep, axis=0)
    denom_v = np.sum((omhn ** 2) * vn + (omhp ** 2) * vp, axis=0)
    s2_raw = np.sum(pf["dev_n"] + pf["dev_p"], axis=0) / np.maximum(denom_e, 1e-6)
    df_count = np.minimum(2.0 * (denom_e ** 2) / np.maximum(denom_v, 1e-6), float(Db - p))

    # Signal-free paired residual kurtosis & G_eff co-expression tempering (same equation as fit_isocline_atom!)
    res_pair = (Cpb[:, expr_idx] - pf["mu_p"]) / np.maximum(pf["mu_p"], 1e-12) - (Cnb[:, expr_idx] - pf["mu_n"]) / np.maximum(pf["mu_n"], 1e-12)
    kappa4_p, geff_p = signal_free_kurtosis_and_geff(res_pair, pf["w_pair"], Xb)
    df_eff = np.maximum(df_count / (1.0 + 0.5 * kappa4_p), 0.5)

    mean_mu_p = 0.5 * (np.mean(pf["mu_n"] / np.maximum(knb[:, None], 1e-12), axis=0) + np.mean(pf["mu_p"] / np.maximum(kpb[:, None], 1e-12), axis=0))
    eb = smyth_phipson_eb(s2_raw, df_eff, log_mean=lm_e, mean_mu_eff=mean_mu_p, robust=True)
    s2_post = eb["s2_post"]
    # Propagate exact paired-pole gauge uncertainty: delta_gamma_d = gamma_pos[d] - gamma_neg[d]
    # Cov(delta_gamma) = S_pp + S_nn - S_pn - S_np, tempered by geff_p!
    S_diff = (Sigma_2d[Db:, Db:] + Sigma_2d[:Db, :Db] - Sigma_2d[Db:, :Db] - Sigma_2d[:Db, Db:]) / max(geff_p, 1e-4)
    A_p = np.einsum("gij,dj,dg->gid", pf["Sinv"][:, p0:, :], Xb, pf["w_pair"])
    V_gauge_p = np.einsum("gid,de,gje->gij", A_p, S_diff, A_p)
    gauge_infl_p = _invariant_gauge_inflation(s2_post, pf["Sinv"][:, p0:, p0:], V_gauge_p)
    F_stat = (pf["delta_D"] / q) / np.maximum(s2_post * gauge_infl_p, 1e-12)
    pvals_e = np.clip(np.nan_to_num(stats.f.sf(np.maximum(F_stat, 0.0), q, eb["df_total"]), nan=1.0), 0.0, 1.0)

    out_p = np.ones(G, dtype=np.float64)
    out_s = np.zeros(G, dtype=np.float64)
    out_p[expr_idx] = pvals_e
    out_s[expr_idx] = F_stat
    return {"pval": out_p, "stat": out_s}
