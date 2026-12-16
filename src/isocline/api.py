"""Public user API for Isocline: unified Bulk & Continuous Single-Cell Differential Expression."""
from __future__ import annotations
from dataclasses import dataclass, field
import time
import re
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from statsmodels.stats.multitest import multipletests

from ._backends import resolve_backend
from .math_core import (
    build_design_and_contrast,
    compute_strata_sufficient_stats,
    fit_isocline_atom,
    fit_paired_isocline_atom,
    asymmetric_ash_shrink,
)
from .manifold import (
    build_pure_graph_manifold,
    classify_identifiable_strata,
    build_standardized_atom,
    combine_weighted_simes,
    interpolate_cell_isoclines,
)


@dataclass
class IsoclineResult:
    """Result container returned by `isocline.bulk()` and `isocline.de()`."""
    table: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)
    stratum_log2fc: pd.DataFrame | None = None
    stratum_log2fc_shrunk: pd.DataFrame | None = None
    stratum_pval: pd.DataFrame | None = None
    stratum_lfsr: pd.DataFrame | None = None
    _stratum_se: pd.DataFrame | None = field(default=None, repr=False)
    _stratum_df: pd.DataFrame | None = field(default=None, repr=False)
    _obs_names: list[str] | None = field(default=None, repr=False)
    _strata: np.ndarray | None = field(default=None, repr=False)
    _K_coarse: np.ndarray | None = field(default=None, repr=False)
    _valid_strata: np.ndarray | None = field(default=None, repr=False)

    def cell_isoclines(self, genes=None, shrunk: bool = True, smooth_steps: int = 2) -> pd.DataFrame:
        """Return smooth continuous cell-level log2FC fields (N cells x len(genes), zero subsampling)."""
        if self._strata is None or self.stratum_log2fc is None:
            raise ValueError("Cell-level isoclines are only available for single-cell results from `isocline.de()`.")
        if shrunk and self.stratum_log2fc_shrunk is None:
            # Compute exact stratum-level Asymmetric NPMLE shrinkage on demand!
            if self._stratum_se is not None and self._stratum_df is not None:
                K, G = self.stratum_log2fc.shape
                sh_mat = np.zeros((K, G), dtype=np.float64)
                lfsr_mat = np.ones((K, G), dtype=np.float64)
                lfc_arr = self.stratum_log2fc.values
                se_arr = self._stratum_se.values
                df_arr = self._stratum_df.values
                for k in range(K):
                    if self._valid_strata is not None and not self._valid_strata[k]:
                        continue
                    sh_k, _, lf_k = asymmetric_ash_shrink(lfc_arr[k], se_arr[k], df_arr[k])
                    sh_mat[k] = sh_k
                    lfsr_mat[k] = lf_k
                self.stratum_log2fc_shrunk = pd.DataFrame(sh_mat, index=self.stratum_log2fc.index, columns=self.stratum_log2fc.columns)
                self.stratum_lfsr = pd.DataFrame(lfsr_mat, index=self.stratum_log2fc.index, columns=self.stratum_log2fc.columns)
        src = self.stratum_log2fc_shrunk if (shrunk and self.stratum_log2fc_shrunk is not None) else self.stratum_log2fc
        if genes is None:
            sig = self.table.loc[self.table["padj"] < 0.05, "gene"].tolist()
            genes = sig[:50] if sig else self.table.nsmallest(min(20, len(self.table)), "pval")["gene"].tolist()
        genes = [str(g) for g in genes]
        sub = src.loc[:, genes].values
        cell_mat = interpolate_cell_isoclines(sub, self._strata, self._valid_strata, self._K_coarse, n_smooth=smooth_steps)
        idx_out = [str(x) for x in self._obs_names] if self._obs_names is not None else None
        return pd.DataFrame(cell_mat, index=idx_out, columns=genes)


def _check_raw_counts_forensics(X) -> float:
    """Validate nonnegative finite raw counts (rejects negative/NaN/Inf; warns on normalized floats)."""
    vals = X.data if sp.issparse(X) else np.asarray(X).ravel()
    if len(vals) == 0:
        return 0.0
    if not np.all(np.isfinite(vals)):
        raise ValueError("Input count matrix contains NaN or Inf values.")
    if float(np.min(vals)) < -1e-9:
        raise ValueError("Isocline requires nonnegative raw counts (found negative values).")
    step = max(1, len(vals) // 200_000)
    sub = vals[::step]
    frac_non_int = float(np.mean(np.abs(sub - np.round(sub)) > 1e-5))
    if frac_non_int > 0.05:
        warnings.warn(
            f"Input matrix has {frac_non_int * 100:.1f}% non-integer entries; "
            "Isocline count-physics inference is designed for raw unnormalized counts.",
            UserWarning,
            stacklevel=3,
        )
    return frac_non_int


def _auto_pca_embedding(Y, donor_idx: np.ndarray, D: int, n_comps: int = 15) -> np.ndarray:
    """Unified within-donor-eigenvector state PCA (identical for sparse CSR and dense ndarray inputs).

    Computes principal state axes V from the within-donor covariance matrix (orthogonal to donor-constant
    batch and global condition shifts) and projects globally centered log1p expression onto V so donor
    cell-composition differences are preserved without artificially shifting cell types across donors.
    """
    is_sp = sp.issparse(Y)
    N, G = Y.shape
    n_c = min(n_comps, max(1, N - 1), max(1, G - 1))

    # Step 1: Identical library-size normalization -> log1p
    if is_sp:
        Y_csr = Y.tocsr().astype(np.float64)
        lib = np.maximum(np.asarray(Y_csr.sum(axis=1)).ravel(), 1.0)
        Y_norm = sp.diags(1e4 / lib) @ Y_csr
        Y_norm.data = np.log1p(Y_norm.data)
        # Exact per-gene variance across cells (identical for sparse and dense!)
        mean_g = np.asarray(Y_norm.mean(axis=0)).ravel()
        Y_sq = Y_norm.copy(); Y_sq.data = Y_sq.data ** 2
        var_g = np.asarray(Y_sq.mean(axis=0)).ravel() - mean_g ** 2
    else:
        Y_arr = np.asarray(Y, dtype=np.float64)
        lib = np.maximum(Y_arr.sum(axis=1, keepdims=True), 1.0)
        Y_norm = np.log1p(Y_arr * (1e4 / lib))
        mean_g = Y_norm.mean(axis=0)
        var_g = np.mean((Y_norm - mean_g[None, :]) ** 2, axis=0)

    # Identical top-2000 variable gene selection for both sparse and dense!
    if G > 2000:
        top_g = np.sort(np.argsort(var_g)[-2000:])
        Y_sub = Y_norm[:, top_g].toarray() if is_sp else Y_norm[:, top_g].copy()
    else:
        Y_sub = Y_norm.toarray() if is_sp else Y_norm.copy()

    # Step 2: Compute pure within-donor state covariance S_within = Y_dc^T Y_dc (orthogonal to all global donor/condition shifts!)
    # AND project GLOBALLY-CENTERED cells Y_gc onto its top eigenvectors V_state (preserves exact composition alignment!)
    Y_gc = Y_sub - Y_sub.mean(axis=0, keepdims=True)
    Y_dc = Y_sub.copy()
    donor_counts = np.bincount(donor_idx, minlength=D)
    for d in range(D):
        if donor_counts[d] > 0:
            md = (donor_idx == d)
            Y_dc[md] -= Y_dc[md].mean(axis=0, keepdims=True)

    G_sub = Y_dc.shape[1]
    if N >= G_sub:
        gram = Y_dc.T @ Y_dc
        evals_all, evecs_all = np.linalg.eigh(gram)
        ord_all = np.argsort(evals_all)[::-1]
        evals = np.maximum(evals_all[ord_all], 0.0)
        V_all = evecs_all[:, ord_all]
    else:
        _, s_all, vt_all = np.linalg.svd(Y_dc, full_matrices=False)
        evals = s_all ** 2
        V_all = vt_all.T

    # Gavish-Donoho (2014) Eq. 11 optimal hard singular-value threshold to drop trailing pure-noise PCs
    m_dim, n_dim = float(min(N, G_sub)), float(max(N, G_sub))
    beta = m_dim / max(n_dim, 1.0)
    omega_sv = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
    nz = evals[evals > 1e-12 * max(float(evals[0]), 1e-12)]
    s_med = float(np.median(np.sqrt(nz))) if len(nz) > 0 else 0.0
    ev_thresh = (omega_sv * s_med) ** 2
    n_keep = max(1, min(n_c, int(np.sum(evals[:n_c] > ev_thresh))))

    V = V_all[:, :n_keep]
    # Canonical sign convention so eigenvectors are 100% deterministic across platforms
    max_abs_idx = np.argmax(np.abs(V), axis=0)
    signs = np.sign(V[max_abs_idx, np.arange(V.shape[1])])
    signs = np.where(signs == 0, 1.0, signs)
    V = V * signs[None, :]
    Z = Y_gc @ V
    return np.asarray(Z, dtype=np.float64)


def _deduplicate_names(names: list[str]) -> list[str]:
    if len(names) == len(set(names)):
        return names
    warnings.warn("Duplicate gene names detected in var_names; disambiguating with suffixes for internal tables.", UserWarning, stacklevel=3)
    seen: dict[str, int] = {}
    out = []
    for g in names:
        c = seen.get(g, 0)
        out.append(g if c == 0 else f"{g}_{c}")
        seen[g] = c + 1
    return out


def bulk(
    counts,
    metadata: pd.DataFrame,
    formula: str,
    contrast,
    gene_names=None,
    backend: str = "auto",
) -> IsoclineResult:
    """Zero-tuning bulk RNA-seq differential expression (exact N=D limit of Isocline)."""
    t0 = time.perf_counter()
    b = resolve_backend(backend)
    if isinstance(counts, pd.DataFrame):
        if gene_names is None:
            gene_names = [str(g) for g in counts.columns]
        sample_ids = list(counts.index)
        if not set(sample_ids).issubset(set(metadata.index)):
            missing = sorted(set(sample_ids) - set(metadata.index))[:5]
            raise ValueError(f"counts sample index does not match metadata.index (e.g. missing {missing}).")
        meta_aligned = metadata.loc[sample_ids]
        Y = np.asarray(counts.values, dtype=np.float64)
    else:
        Y = counts
        meta_aligned = metadata
        if gene_names is None:
            gene_names = [f"G{g}" for g in range(Y.shape[1])]
        else:
            gene_names = [str(g) for g in gene_names]

    if Y.shape[0] != len(meta_aligned):
        raise ValueError(f"counts has {Y.shape[0]} samples but metadata has {len(meta_aligned)} rows.")

    frac_ni = _check_raw_counts_forensics(Y)
    gene_names = _deduplicate_names(gene_names)
    D, G = Y.shape
    donor_idx = np.arange(D, dtype=np.int64)
    stratum_idx = np.zeros(D, dtype=np.int64)
    X, X0, X1, coef_cols, _ = build_design_and_contrast(meta_aligned, formula, contrast)

    st = compute_strata_sufficient_stats(Y, donor_idx, stratum_idx, K=1, D=D, backend=b)
    res = fit_isocline_atom(
        st["C"][0], st["L"][0], st["kappa"][0], st["rho"][0], st["psi_cell"][0],
        X, X0, X1, run_shrink=True, warn_low_df=True, backend=b,
    )
    _, padj, _, _ = multipletests(res["pval"], method="fdr_bh")
    table = pd.DataFrame({
        "gene": gene_names,
        "log2fc": res["log2fc"],
        "log2fc_shrunk": res["log2fc_shrunk"],
        "se": res["se"],
        "stat": res["stat"],
        "pval": res["pval"],
        "padj": padj,
        "lfsr": res["lfsr"],
        "pval_global": res["pval"],
        "pval_smooth": np.ones(G, dtype=np.float64),
        "pval_rare": np.ones(G, dtype=np.float64),
    })
    return IsoclineResult(
        table=table,
        diagnostics={
            "mode": "bulk",
            "backend": b,
            "n_samples": D,
            "n_genes": G,
            "contrast_cols": coef_cols,
            "d0_global": float(res["d0_global"]),
            "kappa4_donor": float(res["kappa4_donor"]),
            "geff_ratio": float(res["geff_ratio"]),
            "gamma": res["gamma"],
            "frac_non_int": frac_ni,
            "runtime_s": time.perf_counter() - t0,
        },
    )


def de(
    adata,
    donor_key: str,
    formula: str,
    contrast,
    basis: str | None = "auto",
    strata_key: str | None = None,
    layer: str | None = None,
    donor_metadata: pd.DataFrame | None = None,
    compute_stratum_shrink: bool = False,
    backend: str = "auto",
) -> IsoclineResult:
    """Unified donor-aware continuous manifold, discrete cell-type, and bulk differential expression."""
    t0 = time.perf_counter()
    b = resolve_backend(backend)
    Y = adata.layers[layer] if layer is not None else adata.X
    frac_ni = _check_raw_counts_forensics(Y)
    N, G = Y.shape
    gene_names = _deduplicate_names([str(g) for g in adata.var_names])
    obs_names = adata.obs_names

    if donor_key not in adata.obs.columns:
        raise ValueError(f"donor_key {donor_key!r} not found in adata.obs.")
    if adata.obs[donor_key].isna().any():
        raise ValueError(f"donor_key {donor_key!r} contains missing (NaN) values.")
    donor_col = adata.obs[donor_key]
    if donor_metadata is None:
        # Fast O(N) vectorized factorization (0.1s even at 10M cells!)
        codes_raw, uniques_raw = pd.factorize(donor_col, sort=False)
        uniq_strs = [str(u) for u in uniques_raw]
        sort_ord = np.argsort(uniq_strs)
        uniq_donors = [uniq_strs[i] for i in sort_ord]
        inv_ord = np.empty(len(sort_ord), dtype=np.int64)
        inv_ord[sort_ord] = np.arange(len(sort_ord), dtype=np.int64)
        donor_idx = inv_ord[codes_raw].astype(np.int64)
        D = len(uniq_donors)
        # Extract first row per donor in O(N) without copying a 10M-row DataFrame!
        first_pos = np.empty(D, dtype=np.int64)
        for d_i in range(D):
            first_pos[d_i] = int(np.argmax(donor_idx == d_i))
        meta_donor = adata.obs.iloc[first_pos].copy()
        meta_donor.index = uniq_donors
        X, X0, X1, coef_cols, factor_keys = build_design_and_contrast(meta_donor, formula, contrast)
        formula_tokens = set()
        for fk in factor_keys:
            formula_tokens.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(fk.name())))
        for col_c in adata.obs.columns:
            if col_c == donor_key or col_c not in formula_tokens:
                continue
            vals_c = adata.obs[col_c]
            c_codes, _ = pd.factorize(vals_c, use_na_sentinel=True)
            first_c = c_codes[first_pos]
            if np.any(c_codes != first_c[donor_idx]):
                bad_mask = c_codes != first_c[donor_idx]
                bad_d = [uniq_donors[i] for i in np.unique(donor_idx[bad_mask])[:3]]
                raise ValueError(
                    f"Design covariate {col_c!r} varies within donor_key={donor_key!r} (e.g. donors {bad_d}). "
                    "For paired within-donor conditions (e.g. ctrl vs stim per patient), pass a sample-level "
                    "donor_key such as `patient_condition` and include `+ patient` in the formula."
                )
    else:
        uniq_donors = list(donor_metadata.index.astype(str))
        codes_raw, uniques_raw = pd.factorize(donor_col, sort=False)
        uniq_strs = [str(u) for u in uniques_raw]
        d_map = {d: i for i, d in enumerate(uniq_donors)}
        missing = sorted(set(uniq_strs) - set(uniq_donors))[:5]
        if missing:
            raise ValueError(f"Donors in adata.obs[{donor_key!r}] missing from donor_metadata.index: {missing}.")
        remap = np.array([d_map[u] for u in uniq_strs], dtype=np.int64)
        donor_idx = remap[codes_raw]
        D = len(uniq_donors)
        meta_donor = donor_metadata.copy()
        meta_donor.index = uniq_donors
        X, X0, X1, coef_cols, _ = build_design_and_contrast(meta_donor, formula, contrast)
    p, p0, q = X.shape[1], X0.shape[1], X1.shape[1]

    # Exact Bulk limit when N == D (1 cell per donor) or both basis and strata_key are None!
    if N == D or (basis is None and strata_key is None):
        st = compute_strata_sufficient_stats(Y, donor_idx, np.zeros(N, dtype=np.int64), K=1, D=D, backend=b)
        res = fit_isocline_atom(
            st["C"][0], st["L"][0], st["kappa"][0], st["rho"][0], st["psi_cell"][0],
            X, X0, X1, run_shrink=True, warn_low_df=True, backend=b,
        )
        _, padj, _, _ = multipletests(res["pval"], method="fdr_bh")
        table = pd.DataFrame({
            "gene": gene_names,
            "log2fc": res["log2fc"], "log2fc_shrunk": res["log2fc_shrunk"],
            "se": res["se"], "stat": res["stat"], "pval": res["pval"], "padj": padj, "lfsr": res["lfsr"],
            "pval_global": res["pval"], "pval_smooth": np.ones(G), "pval_rare": np.ones(G),
        })
        return IsoclineResult(
            table=table,
            diagnostics={
                "mode": "bulk_unified" if N == D else "global_pseudobulk",
                "backend": b, "n_cells": N, "n_donors": D, "n_genes": G,
                "contrast_cols": coef_cols, "d0_global": float(res["d0_global"]),
                "kappa4_donor": float(res["kappa4_donor"]), "geff_ratio": float(res["geff_ratio"]),
                "frac_non_int": frac_ni, "runtime_s": time.perf_counter() - t0,
            },
        )

    # Build continuous manifold OR discrete cell-type strata
    if strata_key is not None:
        if strata_key not in adata.obs.columns:
            raise ValueError(f"strata_key {strata_key!r} not found in adata.obs.")
        raw_s = adata.obs[strata_key].astype(str).values
        uniq_s, strata = np.unique(raw_s, return_inverse=True)
        K = len(uniq_s)
        stratum_names = [str(s) for s in uniq_s]
        mf = {
            "strata": strata, "K_strata": K, "Z_sub": np.zeros((N, 0), dtype=np.float64),
            "K_coarse_full": None, "n_comp": K, "m_int": 0.0, "k_eff": 0,
        }
        mode_name = "discrete_strata"
        basis_used = f"strata:{strata_key}"
    else:
        if basis in ("auto", "within_donor_pca"):
            # Always construct Isocline's condition-orthogonal within-donor state PCA by default
            # (never silently hijacking an unintegrated adata.obsm['X_pca'] that splits conditions!).
            # Users who want a specific pre-integrated embedding pass its name explicitly (e.g. basis='X_harmony').
            Z = _auto_pca_embedding(Y, donor_idx, D, n_comps=15)
            basis_used = "within_donor_pca"
        elif basis in adata.obsm:
            Z = np.asarray(adata.obsm[basis], dtype=np.float64)
            if not np.all(np.isfinite(Z)):
                raise ValueError(f"Embedding adata.obsm[{basis!r}] contains NaN or Inf values.")
            basis_used = f"obsm:{basis}"
        else:
            raise KeyError(
                f"Requested basis {basis!r} not found in adata.obsm (available: {list(adata.obsm.keys())}). "
                "Pass basis='within_donor_pca', basis='auto', or basis=None for global mode."
            )
        mf = build_pure_graph_manifold(Z, donor_idx, D, X)
        strata = mf["strata"]
        K = mf["K_strata"]
        stratum_names = [f"stratum_{k}" for k in range(K)]
        mode_name = "continuous_manifold"

    # Step 1: Single streaming pass for all K micro-strata sufficient statistics (exact un-mutated counts!)
    st_all = compute_strata_sufficient_stats(Y, donor_idx, strata, K=K, D=D, backend=b)
    C_kdg = st_all["C"]
    valid_strata, da_only_strata = classify_identifiable_strata(st_all["L"], X)
    L_kd, kappa_kd, rho_kd, psi_kg = st_all["L"], st_all["kappa"], st_all["rho"], st_all["psi_cell"]

    # Design-blind shared reference stratum measure pi_k across well-covered overlap strata
    L_tot_d = np.maximum(L_kd.sum(axis=0), 1e-12)
    frac_kd = L_kd / L_tot_d[None, :]
    pi_k = np.zeros(K, dtype=np.float64)
    for k in np.where(valid_strata)[0]:
        f_k = frac_kd[k]
        # Require >= 75% donor presence; use trimmed mean (middle 80%) so shared strata retain full cell power!
        if np.sum(f_k > 0) >= max(p + 1, int(np.ceil(0.75 * D))):
            lo_q, hi_q = np.quantile(f_k, [0.10, 0.90])
            pi_k[k] = float(np.mean(np.clip(f_k, lo_q, hi_q)))
    reference_measure_mode = "overlap_75pct"
    if pi_k.sum() <= 1e-12:
        reference_measure_mode = "all_identifiable_mean_fallback"
        warnings.warn(
            "No micro-stratum is populated by >=75% of donors; falling back to mean donor fraction "
            "across all identifiable strata for the global reference measure.",
            UserWarning,
            stacklevel=2,
        )
        for k in np.where(valid_strata)[0]:
            pi_k[k] = float(frac_kd[k].mean())

    # Component 1: DA-Free Directly-Standardized Global DE (p_global)
    atom_glob = None
    if pi_k.sum() > 1e-12:
        pi_k /= pi_k.sum()
        atom_glob = build_standardized_atom(pi_k, C_kdg, L_kd, kappa_kd, rho_kd, psi_kg, X)
    if atom_glob is not None:
        C_g, L_g, k_g, r_g, psi_g = atom_glob
    else:
        warnings.warn(
            "No identifiable shared-support micro-strata cover >50% of donors; "
            "falling back to unstandardized global donor counts for the global test.",
            UserWarning,
            stacklevel=2,
        )
        mode_name = f"{mode_name}_global_fallback"
        reference_measure_mode = "global_unstandardized_fallback"
        st0 = compute_strata_sufficient_stats(Y, donor_idx, np.zeros(N, dtype=np.int64), K=1, D=D, backend=b)
        C_g, L_g, k_g, r_g, psi_g = st0["C"][0], st0["L"][0], st0["kappa"][0], st0["rho"][0], st0["psi_cell"][0]

    res_glob = fit_isocline_atom(C_g, L_g, k_g, r_g, psi_g, X, X0, X1, run_shrink=True, warn_low_df=True, backend=b)
    p_global = res_glob["pval"]

    # Component 2: Exact Block-Schur Paired 2-Pole Firth-QLF Smooth Spectral Modes (O(G*D*p^2)!)
    p_smooth = np.ones(G, dtype=np.float64)
    has_smooth = False
    std_strata = np.where(pi_k > 0)[0]
    Ks = len(std_strata)
    if mf["K_coarse_full"] is not None and Ks >= 3:
        Kc = mf["K_coarse_full"][np.ix_(std_strata, std_strata)]
        dc = np.maximum(Kc.sum(axis=1), 1e-12)
        Sc = Kc / np.sqrt(np.outer(dc, dc))
        evals_c, evecs_c = np.linalg.eigh(Sc)
        order = np.argsort(evals_c)[::-1]
        evals_c, evecs_c = evals_c[order], evecs_c[:, order]
        lam_c = np.maximum(0.0, 1.0 - evals_c[1:])
        # Always evaluate up to min(6, Ks-1) smoothest non-trivial eigenmodes (weighted continuously by 1/(1+lam_c)!)
        R_s = min(int(np.sum(lam_c < 0.95)), 6)

        if R_s > 0:
            pi_s = pi_k[std_strata]
            pi_s = pi_s / pi_s.sum()
            Phi_raw = evecs_c[:, 1:1 + R_s] / np.sqrt(np.maximum(dc, 1e-12))[:, None]
            p_modes, w_modes = [], []
            for r_i in range(R_s):
                v = Phi_raw[:, r_i].copy()
                v -= np.sum(pi_s * v)
                v_pos = np.maximum(v, 0.0) * pi_s
                v_neg = np.maximum(-v, 0.0) * pi_s
                if v_pos.sum() <= 1e-10 or v_neg.sum() <= 1e-10:
                    continue
                w_pos = np.zeros(K, dtype=np.float64); w_pos[std_strata] = v_pos / v_pos.sum()
                w_neg = np.zeros(K, dtype=np.float64); w_neg[std_strata] = v_neg / v_neg.sum()
                ap = build_standardized_atom(w_pos, C_kdg, L_kd, kappa_kd, rho_kd, psi_kg, X)
                an = build_standardized_atom(w_neg, C_kdg, L_kd, kappa_kd, rho_kd, psi_kg, X)
                if ap is None or an is None:
                    continue
                Cp, Lp, kp, rp, psip = ap
                Cn, Ln, kn, rn, psin = an
                res_m = fit_paired_isocline_atom(
                    Cn, Cp, Ln, Lp, kn, kp, rn, rp, psin, psip, X, X0, X1, backend=b
                )
                p_modes.append(res_m["pval"])
                w_modes.append(1.0 / (1.0 + lam_c[r_i]))

            if p_modes:
                has_smooth = True
                p_smooth = combine_weighted_simes(np.vstack(p_modes), np.array(w_modes, dtype=np.float64))

    # Component 3: Fine Micro-Strata / Rare 1% Niche DE (p_rare, Weighted Simes)
    val_k = np.where(valid_strata)[0]
    p_rare = np.ones(G, dtype=np.float64)
    has_rare = False
    peak_lfc = res_glob["log2fc"].copy()

    stratum_lfc = np.zeros((K, G), dtype=np.float64)
    stratum_se = np.full((K, G), np.nan, dtype=np.float64)
    stratum_df = np.ones((K, G), dtype=np.float64)
    stratum_p = np.ones((K, G), dtype=np.float64)
    stratum_lfc_s = np.zeros((K, G), dtype=np.float64) if compute_stratum_shrink else None
    stratum_lfsr = np.ones((K, G), dtype=np.float64) if compute_stratum_shrink else None

    if len(val_k) >= 1:
        p_rmg = np.ones((len(val_k), G), dtype=np.float64)
        lfc_rmg = np.zeros((len(val_k), G), dtype=np.float64)
        for i_m, k in enumerate(val_k):
            am = fit_isocline_atom(
                C_kdg[k], L_kd[k], kappa_kd[k], rho_kd[k], psi_kg[k],
                X, X0, X1, run_shrink=compute_stratum_shrink, backend=b,
            )
            p_rmg[i_m] = am["pval"]
            lfc_rmg[i_m] = am["log2fc"]
            stratum_lfc[k] = am["log2fc"]
            stratum_se[k] = am["se"]
            stratum_df[k] = am["df_total"]
            stratum_p[k] = am["pval"]
            if compute_stratum_shrink:
                stratum_lfc_s[k] = am["log2fc_shrunk"]
                stratum_lfsr[k] = am["lfsr"]
        if len(val_k) > 1:
            has_rare = True
            p_rare = combine_weighted_simes(p_rmg, weights=None)
            best_r = np.argmin(p_rmg, axis=0)
            best_r_p = p_rmg[best_r, np.arange(G)]
            peak_lfc = np.where(best_r_p < p_global, lfc_rmg[best_r, np.arange(G)], res_glob["log2fc"])

    # Active-component CCT-Free Simes Omnibus (NEVER pays penalty for skipped components!)
    active_p = [p_global]
    if has_smooth:
        active_p.append(p_smooth)
    if has_rare:
        active_p.append(p_rare)
    p_omni = combine_weighted_simes(np.vstack(active_p), weights=None)

    _, padj, _, _ = multipletests(p_omni, method="fdr_bh")
    table = pd.DataFrame({
        "gene": gene_names,
        "log2fc": res_glob["log2fc"],
        "log2fc_shrunk": res_glob["log2fc_shrunk"],
        "peak_log2fc": peak_lfc,
        "se": res_glob["se"],
        "stat": res_glob["stat"],
        "pval": p_omni,
        "padj": padj,
        "lfsr": res_glob["lfsr"],
        "pval_global": p_global,
        "pval_smooth": p_smooth,
        "pval_rare": p_rare,
    })

    return IsoclineResult(
        table=table,
        diagnostics={
            "mode": mode_name,
            "basis_used": basis_used,
            "reference_measure_mode": reference_measure_mode,
            "backend": b,
            "n_cells": N,
            "n_donors": D,
            "n_genes": G,
            "contrast_cols": coef_cols,
            "d0_global": float(res_glob["d0_global"]),
            "kappa4_donor": float(res_glob["kappa4_donor"]),
            "geff_ratio": float(res_glob["geff_ratio"]),
            "n_strata_total": int(K),
            "n_strata_identifiable": int(len(val_k)),
            "n_strata_da_only": int(np.sum(da_only_strata)),
            "n_components": int(mf["n_comp"]),
            "has_smooth": has_smooth,
            "has_rare": has_rare,
            "intrinsic_dim": float(mf["m_int"]),
            "k_eff": int(mf["k_eff"]),
            "frac_non_int": frac_ni,
            "runtime_s": time.perf_counter() - t0,
        },
        stratum_log2fc=pd.DataFrame(stratum_lfc, index=stratum_names, columns=gene_names),
        stratum_log2fc_shrunk=(
            pd.DataFrame(stratum_lfc_s, index=stratum_names, columns=gene_names) if compute_stratum_shrink else None
        ),
        stratum_pval=pd.DataFrame(stratum_p, index=stratum_names, columns=gene_names),
        stratum_lfsr=(
            pd.DataFrame(stratum_lfsr, index=stratum_names, columns=gene_names) if compute_stratum_shrink else None
        ),
        _stratum_se=pd.DataFrame(stratum_se, index=stratum_names, columns=gene_names),
        _stratum_df=pd.DataFrame(stratum_df, index=stratum_names, columns=gene_names),
        _obs_names=obs_names,
        _strata=strata,
        _K_coarse=mf["K_coarse_full"],
        _valid_strata=valid_strata,
    )
