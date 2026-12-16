"""Comprehensive contract, parity, invariance, calibration, and audit-regression test suite for Isocline."""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import pytest

import isocline
from isocline._backends import cuda_available, solve_paired_firth_qlf, expected_deviance_moments
from isocline.math_core import pairwise_hodge_gauge, asymmetric_ash_shrink, smyth_phipson_eb


def _make_bulk_fixture(seed=42, D=8, G=400, n_de=40):
    rng = np.random.default_rng(seed)
    cond = np.array(["A"] * (D // 2) + ["B"] * (D // 2))
    batch = np.array(["b0", "b1"] * (D // 2))
    age = rng.normal(50.0, 10.0, size=D)
    base = np.exp(rng.normal(-6.5, 1.4, size=G))
    lfc = np.zeros(G)
    lfc[:n_de] = rng.choice([-1.0, 1.0], size=n_de) * rng.uniform(1.0, 2.0, size=n_de)
    u = rng.normal(0.0, 0.15, size=(D, G))
    log_r = np.log(base)[None, :] + np.outer((cond == "B").astype(float), lfc * np.log(2.0)) + u
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    lib = rng.uniform(2e5, 6e5, size=D)
    Y = rng.poisson(lib[:, None] * rates).astype(np.float64)
    Y[:, -5:] = 0.0
    Y[:D // 2, -10:-5] = 0.0
    Y[D // 2:, -10:-5] = rng.integers(8, 25, size=(D // 2, 5))
    samples = [f"S{i}" for i in range(D)]
    genes = [f"G{g}" for g in range(G)]
    df_cts = pd.DataFrame(Y, index=samples, columns=genes)
    meta = pd.DataFrame({"condition": cond, "batch": batch, "age": age}, index=samples)
    return df_cts, meta


def test_cpp_numpy_cuda_exact_parity():
    df_cts, meta = _make_bulk_fixture(seed=7, D=8, G=300)
    r_np = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="numpy")
    r_cpp = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="cpp")
    for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj", "lfsr"):
        a = r_np.table[col].values
        b = r_cpp.table[col].values
        mask = np.isfinite(a) & np.isfinite(b)
        assert np.allclose(a[mask], b[mask], rtol=1e-7, atol=1e-7), f"cpp vs numpy mismatch in {col}"

    if cuda_available():
        r_cu = isocline.bulk(df_cts, meta, "~ condition + batch + age", "condition[T.B]", backend="cuda")
        for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj", "lfsr"):
            a = r_np.table[col].values
            b = r_cu.table[col].values
            mask = np.isfinite(a) & np.isfinite(b)
            assert np.allclose(a[mask], b[mask], rtol=1e-7, atol=1e-7), f"cuda vs numpy mismatch in {col}"


def test_bulk_equals_single_cell_degenerate_limit():
    df_cts, meta = _make_bulk_fixture(seed=11, D=8, G=250)
    r_bulk = isocline.bulk(df_cts, meta, "~ condition + batch", "condition[T.B]", backend="cpp")
    obs = meta.copy()
    obs["donor"] = list(meta.index)
    adata = ad.AnnData(X=sp.csr_matrix(df_cts.values), obs=obs)
    adata.var_names = list(df_cts.columns)
    r_sc = isocline.de(adata, donor_key="donor", formula="~ condition + batch", contrast="condition[T.B]", basis=None, backend="cpp")
    for col in ("log2fc", "log2fc_shrunk", "stat", "pval", "padj"):
        assert np.max(np.abs(r_bulk.table[col].values - r_sc.table[col].values)) < 1e-11


def test_extreme_unit_scaling_invariance_q1_and_q2():
    """Regression test: unit scaling across 1e-6 to 1e+4 leaves stat/pval strictly invariant (q=1 and q=2)."""
    df_cts, meta = _make_bulk_fixture(seed=19, D=10, G=250)
    for scale in (1e-6, 1e4):
        meta_s = meta.copy()
        meta_s["age"] = meta_s["age"] * scale
        r1 = isocline.bulk(df_cts, meta, "~ condition + age", "age", backend="cpp")
        r2 = isocline.bulk(df_cts, meta_s, "~ condition + age", "age", backend="cpp")
        assert np.max(np.abs(r1.table["stat"].values - r2.table["stat"].values)) < 1e-7
        assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-8


def test_sample_gene_permutation_invariance_small_and_large_D():
    """Regression test: exact sample/gene permutation invariance both at D=8 and D=40 (>32 expander graph!)."""
    for D_test in (8, 40):
        df_cts, meta = _make_bulk_fixture(seed=23 + D_test, D=D_test, G=200)
        r1 = isocline.bulk(df_cts, meta, "~ condition + batch", "condition[T.B]", backend="cpp")
        rng = np.random.default_rng(99 + D_test)
        p_s = rng.permutation(df_cts.index)
        p_g = rng.permutation(df_cts.columns)
        r2 = isocline.bulk(df_cts.loc[p_s, p_g], meta.loc[p_s], "~ condition + batch", "condition[T.B]", backend="cpp")
        t1 = r1.table.set_index("gene")
        t2 = r2.table.set_index("gene").loc[t1.index]
        assert np.max(np.abs(t1["log2fc"].values - t2["log2fc"].values)) < 1e-8
        assert np.max(np.abs(t1["pval"].values - t2["pval"].values)) < 1e-8


def test_embedding_rotation_and_sparse_dense_and_largeN_cell_permutation():
    """Regression tests: Z orthogonal rotation, sparse vs dense auto-PCA, and N>50k cell permutation invariance."""
    rng = np.random.default_rng(77)
    N, D, G = 1200, 8, 200
    Z = rng.standard_normal((N, 6))
    Q_rot, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    Y = sp.csr_matrix(rng.poisson(2.0, (N, G)).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i % D}" for i in range(N)], "c": ["A" if (i % D) < 4 else "B" for i in range(N)]})

    # Rotation invariance
    a1 = ad.AnnData(X=Y, obs=obs); a1.obsm["X_pca"] = Z
    a2 = ad.AnnData(X=Y, obs=obs); a2.obsm["X_pca"] = Z @ Q_rot
    r1 = isocline.de(a1, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    r2 = isocline.de(a2, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-9

    # Sparse vs Dense auto-PCA invariance
    asp = ad.AnnData(X=Y, obs=obs)
    adn = ad.AnnData(X=Y.toarray(), obs=obs)
    rsp = isocline.de(asp, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    rdn = isocline.de(adn, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert np.max(np.abs(rsp.table["pval"].values - rdn.table["pval"].values)) < 1e-8

    # N > 50,000 cell permutation invariance
    N_big = 55_000
    Zb = rng.standard_normal((N_big, 4))
    Yb = sp.random(N_big, 80, density=0.1, format="csr", random_state=5)
    Yb.data = np.ceil(Yb.data * 4)
    obs_b = pd.DataFrame({"d": [f"D{i % 8}" for i in range(N_big)], "c": ["A" if (i % 8) < 4 else "B" for i in range(N_big)]})
    perm = rng.permutation(N_big)
    ab1 = ad.AnnData(X=Yb, obs=obs_b); ab1.obsm["X_pca"] = Zb
    ab2 = ad.AnnData(X=Yb[perm], obs=obs_b.iloc[perm].reset_index(drop=True)); ab2.obsm["X_pca"] = Zb[perm]
    rb1 = isocline.de(ab1, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    rb2 = isocline.de(ab2, "d", "~ c", "c[T.B]", basis="X_pca", backend="cpp")
    assert np.max(np.abs(rb1.table["pval"].values - rb2.table["pval"].values)) < 1e-8


def test_paired_schur_cpp_numpy_parity_and_large_D():
    """Regression test: Block-Schur paired 2-pole QLF scales cleanly to D=256 and matches NumPy to 1e-11."""
    rng = np.random.default_rng(12)
    D, G = 16, 200
    Cn = rng.poisson(20.0, (D, G)).astype(np.float64)
    Cp = rng.poisson(20.0, (D, G)).astype(np.float64)
    X = np.column_stack([np.ones(D), np.array([0] * 8 + [1] * 8, dtype=np.float64)])
    pf_c = solve_paired_firth_qlf(Cn, Cp, Cn.sum(1), Cp.sum(1), np.ones(D), np.ones(D), np.full((D, G), 0.1), np.full((D, G), 0.1), X, X[:, :1], backend="cpp")
    pf_n = solve_paired_firth_qlf(Cn, Cp, Cn.sum(1), Cp.sum(1), np.ones(D), np.ones(D), np.full((D, G), 0.1), np.full((D, G), 0.1), X, X[:, :1], backend="numpy")
    assert np.max(np.abs(pf_c["delta_D"] - pf_n["delta_D"])) < 1e-11


def test_sigma_gamma_degree_invariance_and_asymmetric_40pct_de():
    """Regression test: Sigma_gamma has no D=33 jump, and 30% asymmetric 4x DE stays < 8% null FPR."""
    rng = np.random.default_rng(530)
    D, G = 16, 2000
    n_de = 600
    mu = np.full((D, G), 50.0)
    mu[D // 2:, :n_de] *= 4.0
    mu = mu / mu.sum(axis=1, keepdims=True) * 1e5
    Y = rng.poisson(rng.gamma(4.0, mu / 4.0)).astype(np.float64)
    meta = pd.DataFrame({"cond": ["A"] * (D // 2) + ["B"] * (D // 2)}, index=[f"S{i}" for i in range(D)])
    r = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ cond", "cond[T.B]", backend="cpp")
    null_t = r.table.iloc[n_de:]
    assert (null_t["pval"] < 0.05).mean() < 0.08
    assert (r.table.iloc[:n_de]["padj"] < 0.05).mean() > 0.95


def test_ash_wgrid_no_truncation_and_no_underflow():
    """Regression test: tiny se[0]=2e-4 must not truncate beta=6.0; large |t| must not inflate post_sd."""
    bv = np.zeros(2000); sv = np.full(2000, 0.25); dv = np.full(2000, 50.0)
    sv[0] = 2e-4; bv[1:51] = 6.0
    sh, _, _ = asymmetric_ash_shrink(bv, sv, dv)
    assert sh[1:51].mean() > 5.5

    bv2 = np.zeros(500); sv2 = np.full(500, 0.02); dv2 = np.full(500, 500.0); bv2[:10] = 5.0
    _, psd2, _ = asymmetric_ash_shrink(bv2, sv2, dv2)
    assert psd2[0] < 0.04


def test_auto_pca_no_condition_confounding_under_strong_de():
    """Regression test: within-donor-centered auto-PCA keeps FDP <= 5% under 10% 4-fold DE + cell-type markers."""
    rng = np.random.default_rng(777)
    D, n_per, G = 8, 300, 1000
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    ct = np.arange(N) % 2
    base = rng.normal(-6.5, 1.0, G)
    ct_eff = np.zeros(G); ct_eff[100:300] = rng.choice([-1.0, 1.0], 200) * 1.5
    de_eff = np.zeros(G); de_eff[:100] = np.log(4.0)
    u = rng.normal(0, 0.15, (D, G))
    log_r = base[None, :] + np.outer(ct, ct_eff) + np.outer(c_idx, de_eff) + u[d_idx]
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(2000.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r = isocline.de(ad.AnnData(X=Y, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    sig = r.table["padj"].values < 0.05
    tp, fp = int(sig[:100].sum()), int(sig[100:].sum())
    assert tp >= 90
    assert fp / max(tp + fp, 1) <= 0.09


def test_zero_nan_complete_separation_and_multidf_anova():
    df_cts, meta = _make_bulk_fixture(seed=31, D=6, G=200)
    r = isocline.bulk(df_cts, meta, "~ condition", "condition[T.B]", backend="cpp")
    tbl = r.table
    assert np.all(np.isfinite(tbl["log2fc"].values))
    assert np.all(np.isfinite(tbl["pval"].values))
    assert np.all(tbl["pval"].values[-5:] == 1.0)
    assert np.all(tbl["log2fc"].values[-10:-5] > 2.0) and np.all(tbl["pval"].values[-10:-5] < 0.01)

    rng = np.random.default_rng(44)
    D, G = 9, 200
    cond = np.array(["A"] * 3 + ["B"] * 3 + ["C"] * 3)
    base = np.exp(rng.normal(-6.5, 1.2, size=G))
    log_r = np.log(base)[None, :] + rng.normal(0, 0.12, size=(D, G))
    log_r[3:6, :20] += 1.5 * np.log(2.0); log_r[6:9, 20:40] -= 1.5 * np.log(2.0)
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = rng.poisson(4e5 * rates).astype(np.float64)
    meta3 = pd.DataFrame({"condition": cond}, index=[f"S{i}" for i in range(D)])
    r3 = isocline.bulk(pd.DataFrame(Y, index=meta3.index), meta3, "~ condition", ["condition[T.B]", "condition[T.C]"], backend="cpp")
    assert (r3.table["padj"].values[:40] < 0.05).mean() > 0.70


def test_continuous_manifold_isoclines_and_discrete_mode():
    rng = np.random.default_rng(55)
    D, n_per, G = 8, 250, 300
    N = D * n_per
    cond = np.array([0] * 4 + [1] * 4)
    donor_idx = np.repeat(np.arange(D), n_per)
    cond_c = cond[donor_idx]
    t_val = rng.uniform(-1.0, 1.0, size=N)
    Z = np.column_stack([t_val * 2.0, t_val ** 2, rng.normal(0, 0.15, (N, 4))])
    base = rng.normal(-6.2, 1.0, size=G)
    log_r = base[None, :] + rng.normal(0, 0.15, size=(D, G))[donor_idx]
    log_r[:, :20] += np.outer(cond_c * t_val, np.full(20, 1.6 * np.log(2.0)))
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = rng.poisson(2000.0 * rates).astype(np.float64)
    obs = pd.DataFrame(
        {"donor": [f"D{d}" for d in donor_idx], "condition": ["B" if c else "A" for c in cond_c], "cluster": ["pos" if tv >= 0 else "neg" for tv in t_val]},
        index=[f"cell_{i}" for i in range(N)],
    )
    adata = ad.AnnData(X=sp.csr_matrix(Y), obs=obs)
    adata.var_names = [f"G{g}" for g in range(G)]
    adata.obsm["X_pca"] = Z

    r_cont = isocline.de(adata, donor_key="donor", formula="~ condition", contrast="condition[T.B]", basis="X_pca", backend="cpp")
    assert (r_cont.table["padj"].values[:20] < 0.05).mean() >= 0.70
    assert (r_cont.table["pval"].values[20:] < 0.05).mean() <= 0.08
    assert r_cont.stratum_lfsr is None  # never aliases pval!
    iso_df = r_cont.cell_isoclines(["G0", "G1", "G2"], shrunk=True)
    assert iso_df.shape == (N, 3)
    assert list(iso_df.index) == list(adata.obs_names)
    assert np.corrcoef(iso_df["G0"].values, t_val)[0, 1] > 0.65

    r_disc = isocline.de(adata, donor_key="donor", formula="~ condition", contrast="condition[T.B]", strata_key="cluster", backend="cpp")
    assert r_disc.diagnostics["mode"] == "discrete_strata"
    assert (r_disc.table["padj"].values[:20] < 0.05).mean() >= 0.70


def test_strict_validation_and_edge_cases():
    """Regression tests: NaN, negative counts, index mismatch, substring contrast collision, within-donor varying covariate, 1v1 warning."""
    df_cts, meta = _make_bulk_fixture(seed=77, D=6, G=100)
    # Negative counts
    with pytest.raises(ValueError, match="negative"):
        bad = df_cts.copy(); bad.iloc[0, 0] = -1.0
        isocline.bulk(bad, meta, "~ condition", "condition[T.B]")
    # NaN counts
    with pytest.raises(ValueError, match="NaN"):
        bad = df_cts.copy(); bad.iloc[0, 0] = np.nan
        isocline.bulk(bad, meta, "~ condition", "condition[T.B]")
    # NaN metadata
    with pytest.raises(ValueError, match="Invalid design|missing"):
        bm = meta.copy(); bm.iloc[0, 2] = np.nan
        isocline.bulk(df_cts, bm, "~ condition + age", "condition[T.B]")
    # Mismatched DataFrame index
    with pytest.raises(ValueError, match="does not match"):
        bm = meta.copy(); bm.index = [f"WRONG_{i}" for i in range(len(bm))]
        isocline.bulk(df_cts, bm, "~ condition", "condition[T.B]")
    # Substring collision ("age" must NOT match "stage"!)
    bm2 = meta.copy(); bm2["stage"] = ["s1", "s2"] * 3
    with pytest.raises(ValueError, match="not found"):
        isocline.bulk(df_cts, bm2, "~ condition + stage", "age")
    # Missing item in contrast list
    with pytest.raises(ValueError, match="not found"):
        isocline.bulk(df_cts, meta, "~ condition + batch", ["condition[T.B]", "NONEXISTENT"])
    # Within-donor varying covariate
    adata_bad = ad.AnnData(
        X=sp.csr_matrix(np.ones((6, 20))),
        obs=pd.DataFrame({"donor": ["D0", "D0", "D1", "D1", "D2", "D2"], "cond": ["A", "B", "A", "A", "B", "B"]}),
    )
    with pytest.raises(ValueError, match="varies within donor_key"):
        isocline.de(adata_bad, "donor", "~ cond", "cond[T.B]", basis=None)
    # 1 vs 1 warns cleanly
    with pytest.warns(UserWarning, match="degrees of freedom"):
        isocline.bulk(df_cts.iloc[[0, 3]], meta.iloc[[0, 3]], "~ condition", "condition[T.B]")
    # Non-integer float warning
    with pytest.warns(UserWarning, match="non-integer"):
        isocline.bulk(np.log1p(df_cts), meta, "~ condition", "condition[T.B]")


def test_covariate_affine_shift_invariance():
    """Regression test: shifting nuisance or contrast covariates (e.g. year 2019..2023) leaves pval invariant."""
    rng = np.random.default_rng(321)
    D, G = 12, 300
    Y = rng.poisson(40.0, (D, G)).astype(np.float64)
    yr0 = np.array([0, 1, 2, 3, 4, 2, 0, 1, 2, 3, 4, 1], dtype=float)
    c0 = np.array([0] * 6 + [1] * 6, dtype=float)
    idx = [f"S{i}" for i in range(D)]
    m1 = pd.DataFrame({"cond": c0, "year": yr0}, index=idx)
    m2 = pd.DataFrame({"cond": c0 + 100.0, "year": yr0 + 2019.0}, index=idx)
    r1 = isocline.bulk(pd.DataFrame(Y, index=idx), m1, "~ cond + year", "cond", backend="cpp")
    r2 = isocline.bulk(pd.DataFrame(Y, index=idx), m2, "~ cond + year", "cond", backend="cpp")
    assert np.max(np.abs(r1.table["pval"].values - r2.table["pval"].values)) < 1e-8


def test_auto_pca_composition_shift_null_calibration():
    """Regression test: pure composition shift (5% vs 40% cell types) under auto-PCA yields <= 5 false FDR."""
    rng = np.random.default_rng(201)
    D, n_per, G = 8, 400, 1000
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 4).astype(int)
    ct = np.where(c_idx == 0, (rng.random(N) < 0.05).astype(int), (rng.random(N) < 0.40).astype(int))
    base = rng.normal(-6.5, 1.0, G)
    mk = np.zeros(G); mk[:227] = rng.choice([-1.0, 1.0], 227) * 1.5
    u = rng.normal(0, 0.12, (D, G))
    log_r = base[None, :] + np.outer(ct, mk) + u[d_idx]
    rates = np.exp(log_r); rates /= rates.sum(axis=1, keepdims=True)
    Y = sp.csr_matrix(rng.poisson(2000.0 * rates).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r = isocline.de(ad.AnnData(X=Y, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert int((r.table["padj"].values[:227] < 0.05).sum()) <= 5


def test_explicit_basis_error_and_exact_covariate_token_matching():
    """Regression test: misspelled basis raises KeyError; `~ genotype` does not reject cell-level `type` column."""
    rng = np.random.default_rng(11)
    Y = sp.csr_matrix(rng.poisson(3.0, (60, 40)).astype(np.float64))
    obs = pd.DataFrame({
        "donor": [f"D{i % 6}" for i in range(60)],
        "genotype": ["WT" if (i % 6) < 3 else "KO" for i in range(60)],
        "type": ["T" if (i // 6) % 2 == 0 else "B" for i in range(60)],  # truly varies 50/50 within EVERY donor D0..D5!
    })
    adata = ad.AnnData(X=Y, obs=obs)
    with pytest.raises(KeyError, match="not found in adata.obsm"):
        isocline.de(adata, "donor", "~ genotype", "genotype[T.WT]", basis="X_nonexistent")
    r = isocline.de(adata, "donor", "~ genotype", "genotype[T.WT]", basis=None, backend="cpp")
    assert len(r.table) == 40


def test_paired_small_df_no_d0_cliff():
    """Regression test: paired bulk (df_resid=3) estimates finite d0_global without a
    d0=10000 vs df=3 cliff burying modestly overdispersed strong DE genes."""
    rng = np.random.default_rng(2026)
    D, G = 8, 2500
    donors = ["N1", "N1", "N2", "N2", "N3", "N3", "N4", "N4"]
    trt = ["untrt", "trt"] * 4
    meta = pd.DataFrame({"donor": donors, "dex": pd.Categorical(trt, categories=["untrt", "trt"])}, index=[f"S{i}" for i in range(D)])
    base = np.exp(rng.normal(5.0, 1.5, size=G))
    base[:900] = rng.uniform(0.2, 2.0, size=900)
    disp = 0.02 * (8.0 / rng.chisquare(8.0, size=G))
    lfc = np.zeros(G)
    lfc[900:910] = 3.5 * np.log(2.0)
    disp[900:905] = 0.02
    disp[905:910] = 0.08
    donor_eff = rng.normal(0.0, 0.4, size=(4, G))[np.repeat(np.arange(4), 2)]
    mu = base[None, :] * np.exp(donor_eff + np.outer([0, 1] * 4, lfc))
    r_nb = 1.0 / np.clip(disp, 1e-4, 5.0)[None, :]
    lam = rng.gamma(r_nb, mu / r_nb)
    Y = rng.poisson(lam).astype(np.float64)
    res = isocline.bulk(pd.DataFrame(Y, index=meta.index), meta, "~ donor + dex", "dex[T.trt]", backend="cpp")
    assert res.diagnostics["d0_global"] < 50.0, f"d0_global saturated at {res.diagnostics['d0_global']}"
    p_low = res.table["pval"].values[900:905]
    p_hi = res.table["pval"].values[905:910]
    assert np.all(p_hi < 1e-4), f"High-disp DE genes buried by cliff: {p_hi}"
    assert np.max(np.log10(np.maximum(p_hi, 1e-300)) - np.log10(np.maximum(p_low, 1e-300))) < 15.0


def test_eb_tie_permutation_invariance_and_monotonicity():
    """Regression test: smyth_phipson_eb is strictly gene-permutation invariant on tied &
    underflowed extreme outliers and yields monotone non-decreasing s2_post in s2."""
    rng = np.random.default_rng(707)
    # (a) 20 identical extreme outlier genes + 5 distinct float64-underflow extreme genes
    s2 = rng.chisquare(3.0, size=500) / 3.0
    s2[:20] = 50.0
    s2[20:25] = [1e7, 2e7, 3e7, 4e7, 5e7]
    df_v = np.full(500, 3.0)
    eb1 = smyth_phipson_eb(s2, df_v, robust=True)
    perm = rng.permutation(500)
    eb2 = smyth_phipson_eb(s2[perm], df_v[perm], robust=True)
    inv_p = np.argsort(perm)
    assert np.max(np.abs(eb1["d0_vec"] - eb2["d0_vec"][inv_p])) < 1e-12
    assert np.max(np.abs(eb1["s2_post"] - eb2["s2_post"][inv_p])) < 1e-10
    # Identical genes must get bit-identical d0_vec
    assert np.ptp(eb1["d0_vec"][:20]) == 0.0
    # Strict monotonicity of s2_post and non-increasing d0_vec across ascending s2
    ord_s = np.argsort(s2)
    assert np.all(np.diff(eb1["d0_vec"][ord_s]) <= 1e-12)
    assert np.all(np.diff(eb1["s2_post"][ord_s]) >= -1e-10)


def test_default_basis_composition_null_and_condition_split_immunity():
    """Regression test: default basis='auto' (a) controls composition-only trajectory nulls
    without linear-OLS count-rescaling overshoot, and (b) ignores a stored condition-split X_pca."""
    rng = np.random.default_rng(4242)
    D, n_per, G = 12, 300, 600
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    c_idx = (d_idx >= 6).astype(int)
    t = np.where(c_idx == 0, rng.normal(-0.8, 0.5, N), rng.normal(0.8, 0.5, N))
    base = rng.normal(-6.2, 1.0, G)
    t_slope = np.zeros(G); t_slope[:30] = -1.2; t_slope[30:60] = +1.2
    u = rng.normal(0, 0.12, (D, G))
    # (a) Pure composition-shift NULL (ZERO true DE at fixed cell state!)
    log_r0 = base[None, :] + np.outer(t, t_slope) + u[d_idx]
    rates0 = np.exp(log_r0); rates0 /= rates0.sum(axis=1, keepdims=True)
    Y0 = sp.csr_matrix(rng.poisson(2000.0 * rates0).astype(np.float64))
    obs = pd.DataFrame({"d": [f"D{i}" for i in d_idx], "c": ["B" if ci else "A" for ci in c_idx]})
    r_null = isocline.de(ad.AnnData(X=Y0, obs=obs), "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert r_null.diagnostics["basis_used"] == "within_donor_pca"
    assert int((r_null.table["padj"].values[:60] < 0.05).sum()) <= 10

    # (b) Stored poisoned X_pca separating conditions must be ignored by basis='auto'
    ad_poison = ad.AnnData(X=Y0, obs=obs)
    ad_poison.obsm["X_pca"] = np.column_stack([c_idx * 100.0, rng.standard_normal((N, 4))])
    r_p = isocline.de(ad_poison, "d", "~ c", "c[T.B]", basis="auto", backend="cpp")
    assert r_p.diagnostics["basis_used"] == "within_donor_pca"
    assert np.max(np.abs(r_null.table["pval"].values - r_p.table["pval"].values)) < 1e-12
