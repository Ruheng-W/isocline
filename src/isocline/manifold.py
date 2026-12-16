"""Unified continuous manifold operator, DA-free direct standardization,
and zero-subsampling cell-level isocline synthesis.

One single streaming O(N * K * r) algorithm runs identically across all cohort sizes
from small datasets to 10M+ cells (zero size-based algorithmic switches):
  - Exact orthogonal rotation invariance in embedding Z (centered Z_c, never rescaling noise PCs).
  - Exact cell-order permutation invariance for all N (full-dataset deterministic farthest-point).
  - Automatic isolation of disconnected rare cell populations via adaptive sparse k-NN landmark graph.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp


def _deterministic_farthest_point(Z_c: np.ndarray, K_target: int) -> np.ndarray:
    """100% cell-order- and rotation-invariant farthest-point landmarking across ALL N cells in O(N * K * r)."""
    N = Z_c.shape[0]
    blk = 200_000
    best_d2 = -1.0
    best_idx = 0
    for s in range(0, N, blk):
        e = min(N, s + blk)
        d2 = np.sum(Z_c[s:e] ** 2, axis=1)
        loc = int(np.argmax(d2))
        if float(d2[loc]) > best_d2:
            best_d2 = float(d2[loc])
            best_idx = s + loc

    landmarks = [best_idx]
    min_d2 = np.empty(N, dtype=np.float64)
    p0 = Z_c[best_idx]
    for s in range(0, N, blk):
        e = min(N, s + blk)
        diff = Z_c[s:e] - p0[None, :]
        min_d2[s:e] = np.sum(diff ** 2, axis=1)

    while len(landmarks) < K_target:
        nxt = int(np.argmax(min_d2))
        if float(min_d2[nxt]) <= 1e-12:
            break
        landmarks.append(nxt)
        pn = Z_c[nxt]
        for s in range(0, N, blk):
            e = min(N, s + blk)
            diff = Z_c[s:e] - pn[None, :]
            d2_new = np.sum(diff ** 2, axis=1)
            np.minimum(min_d2[s:e], d2_new, out=min_d2[s:e])

    return np.array(landmarks, dtype=np.int64)


def build_pure_graph_manifold(Z: np.ndarray, donor_idx: np.ndarray, D: int, X: np.ndarray):
    """Build one unified, rotation-invariant, cell-order-invariant Laplace-Beltrami landmark manifold for all N."""
    Z = np.asarray(Z, dtype=np.float64)
    N, r = Z.shape

    if N < 4:
        return {
            "strata": np.zeros(N, dtype=np.int64),
            "K_strata": 1,
            "lm_arr": np.array([0], dtype=np.int64),
            "K_coarse_full": None,
            "n_comp": 1,
            "comp_labels": np.zeros(N, dtype=np.int64),
            "m_int": 1.0,
            "k_eff": 1,
        }

    # Pure centered coordinates: preserves exact Euclidean embedding geometry & orthogonal rotation invariance
    Z_c = Z - Z.mean(axis=0, keepdims=True)

    # Donor-coverage-derived stratum count: ~15 cells per donor per stratum on average, bounded by 36
    # so micro-strata stay well-populated across donors and runtime scales linearly in N.
    K_target = int(np.clip(N // max(D * 15, 60), 1, 36))
    if K_target <= 1:
        return {
            "strata": np.zeros(N, dtype=np.int64),
            "K_strata": 1,
            "lm_arr": np.array([0], dtype=np.int64),
            "K_coarse_full": None,
            "n_comp": 1,
            "comp_labels": np.zeros(N, dtype=np.int64),
            "m_int": float(min(r, 4)),
            "k_eff": 1,
        }

    # 1. Deterministic farthest-point landmarking (locks isolated rare populations first)
    lm_arr = _deterministic_farthest_point(Z_c, K_target)
    L_pts = Z_c[lm_arr].copy()
    K_tot = len(lm_arr)
    if K_tot <= 1:
        return {
            "strata": np.zeros(N, dtype=np.int64),
            "K_strata": 1,
            "lm_arr": lm_arr,
            "K_coarse_full": None,
            "n_comp": 1,
            "comp_labels": np.zeros(N, dtype=np.int64),
            "m_int": 1.0,
            "k_eff": 1,
        }

    # 2. Five deterministic streaming Lloyd Voronoi iterations (rotation- & cell-order-invariant):
    # preserves dedicated landmarks on isolated rare niches while evenly partitioning the dense manifold core.
    strata = np.empty(N, dtype=np.int64)
    blk = 200_000
    for _ in range(5):
        L_norm2 = np.sum(L_pts ** 2, axis=1)
        sums = np.zeros((K_tot, r), dtype=np.float64)
        cnts = np.zeros(K_tot, dtype=np.int64)
        for s in range(0, N, blk):
            e = min(N, s + blk)
            d2_b = L_norm2[None, :] - 2.0 * (Z_c[s:e] @ L_pts.T)
            st_b = np.argmin(d2_b, axis=1)
            strata[s:e] = st_b
            np.add.at(sums, st_b, Z_c[s:e])
            cnts += np.bincount(st_b, minlength=K_tot)
        non_empty = cnts > 0
        L_pts[non_empty] = sums[non_empty] / cnts[non_empty, None]

    L_norm2 = np.sum(L_pts ** 2, axis=1)
    for s in range(0, N, blk):
        e = min(N, s + blk)
        d2_b = L_norm2[None, :] - 2.0 * (Z_c[s:e] @ L_pts.T)
        strata[s:e] = np.argmin(d2_b, axis=1)

    # 3. Sparse symmetric k_lm-NN alpha=1 Laplace-Beltrami operator on the K_tot landmarks
    k_lm = min(max(4, int(np.ceil(np.log2(max(K_tot, 4))))), K_tot - 1)
    d2_lm = np.maximum(L_norm2[:, None] + L_norm2[None, :] - 2.0 * (L_pts @ L_pts.T), 0.0)
    d_lm = np.sqrt(d2_lm)
    idx_sort = np.argsort(d_lm, axis=1)

    # TwoNN intrinsic dimension estimate directly on the landmark geometry (rotation & cell-order invariant!)
    if K_tot >= 4:
        d1 = np.maximum(d_lm[np.arange(K_tot), idx_sort[:, 1]], 1e-12)
        d2 = np.maximum(d_lm[np.arange(K_tot), idx_sort[:, 2]], d1 + 1e-12)
        log_mu = np.log(d2 / d1)
        m_int = float(np.clip(1.0 / max(float(np.median(log_mu)), 1e-3), 1.0, min(r, 8.0)))
    else:
        m_int = float(min(r, 4))

    sig_lm = np.maximum(d_lm[np.arange(K_tot), idx_sort[:, max(k_lm // 2, 1)]], 1e-8)
    K_raw = np.zeros((K_tot, K_tot), dtype=np.float64)
    for ii in range(K_tot):
        nbrs = idx_sort[ii, 1:k_lm + 1]
        K_raw[ii, nbrs] = np.exp(-0.5 * d2_lm[ii, nbrs] / (sig_lm[ii] * sig_lm[nbrs]))
    Kc = 0.5 * (K_raw + K_raw.T)
    Kc[Kc < 1e-3] = 0.0
    np.fill_diagonal(Kc, 1.0)
    q_lm = np.maximum(Kc.sum(axis=1), 1e-12)
    Kc = Kc / np.outer(q_lm, q_lm)

    n_comp, comp_lm = sp.csgraph.connected_components(sp.csr_matrix(Kc), directed=False)
    return {
        "strata": strata,
        "K_strata": K_tot,
        "lm_arr": lm_arr,
        "K_coarse_full": Kc,
        "n_comp": int(n_comp),
        "comp_labels": comp_lm[strata],
        "m_int": m_int,
        "k_eff": int(k_lm),
    }


def classify_identifiable_strata(L_kd: np.ndarray, X: np.ndarray):
    """Identify micro-strata with full-rank donor design support vs DA-only strata (zero count mutation)."""
    K = L_kd.shape[0]
    p = X.shape[1]
    valid_strata = np.zeros(K, dtype=bool)
    da_only_strata = np.zeros(K, dtype=bool)
    for k in range(K):
        present = L_kd[k] > 0
        n_pres = int(np.sum(present))
        if n_pres == 0:
            continue
        if n_pres <= p or np.linalg.matrix_rank(X[present]) < p:
            da_only_strata[k] = True
        else:
            valid_strata[k] = True
    return valid_strata, da_only_strata


def build_standardized_atom(
    w_k: np.ndarray,
    C_kdg: np.ndarray,
    L_kd: np.ndarray,
    kappa_kd: np.ndarray,
    rho_kd: np.ndarray,
    psi_kg: np.ndarray,
    X: np.ndarray,
):
    """Exact direct-standardization of micro-strata to fixed reference measure w_k (single clean majority-support rule)."""
    K, D, G = C_kdg.shape
    p = X.shape[1]
    supp = np.where(w_k > 1e-12)[0]
    if len(supp) == 0:
        return None
    wk = w_k[supp] / w_k[supp].sum()

    C_out = np.zeros((D, G), dtype=np.float64)
    L_out = np.zeros(D, dtype=np.float64)
    k_num = np.zeros(D, dtype=np.float64)
    r_num = np.zeros(D, dtype=np.float64)
    for d in range(D):
        pres = L_kd[supp, d] > 0
        cov_d = float(np.sum(wk[pres]))
        # Require majority support (> 0.5 of reference measure) so missing regions never distort a donor's profile
        if cov_d <= 0.5:
            continue
        L_ref = float(L_kd[supp[pres], d].sum())
        for ii in np.where(pres)[0]:
            k_id = supp[ii]
            alpha = (wk[ii] / cov_d) * L_ref / L_kd[k_id, d]
            C_out[d] += alpha * C_kdg[k_id, d]
            L_out[d] += alpha * L_kd[k_id, d]
            k_num[d] += (alpha ** 2) * kappa_kd[k_id, d] * L_kd[k_id, d]
            r_num[d] += (alpha ** 2) * rho_kd[k_id, d] * (L_kd[k_id, d] ** 2)

    if np.sum(L_out > 0) <= p or np.linalg.matrix_rank(X[L_out > 0]) < p:
        return None

    kappa_out = np.where(L_out > 0, k_num / np.maximum(L_out, 1e-12), 1.0)
    rho_out = np.where(L_out > 0, r_num / np.maximum(L_out ** 2, 1e-12), 1.0)
    psi_out = np.sum(wk[:, None] * psi_kg[supp], axis=0)
    return C_out, L_out, kappa_out, rho_out, psi_out


def combine_weighted_simes(p_mg: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Exact PRDS-guaranteed Weighted Simes combination across M tests."""
    M, G = p_mg.shape
    if M == 1:
        return np.clip(p_mg[0].copy(), 0.0, 1.0)
    if weights is None:
        w = np.full(M, 1.0 / M, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.maximum(w.sum(), 1e-12)
    order = np.argsort(p_mg, axis=0)
    p_srt = np.take_along_axis(p_mg, order, axis=0)
    w_cum = np.cumsum(w[order], axis=0)
    return np.clip(np.min(p_srt / np.maximum(w_cum, 1e-12), axis=0), 0.0, 1.0)


def interpolate_cell_isoclines(
    stratum_vals: np.ndarray,
    strata: np.ndarray,
    valid_strata: np.ndarray | None,
    K_coarse: np.ndarray | None = None,
    n_smooth: int = 2,
) -> np.ndarray:
    """Zero-subsampling Nystrom Laplace-Beltrami diffusion synthesis of cell-level continuous isoclines."""
    vals = np.asarray(stratum_vals, dtype=np.float64)
    K = vals.shape[0]
    val_mask_k = np.ones(K, dtype=np.float64) if valid_strata is None else valid_strata.astype(np.float64)

    if K_coarse is not None:
        Kc_v = K_coarse * val_mask_k[None, :]
        dc = Kc_v.sum(axis=1)
        inv_dc = np.where(dc > 1e-12, 1.0 / np.maximum(dc, 1e-12), 0.0)
        Pc = inv_dc[:, None] * Kc_v
        v = vals * val_mask_k[:, None]
        for _ in range(n_smooth):
            v = Pc @ v
        return v[strata]
    return vals[strata]
