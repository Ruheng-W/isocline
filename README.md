# Isocline v0.2.1

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/isocline/blob/main/paper/ISOCLINE.pdf)

https://github.com/user-attachments/assets/77d42478-b831-4df8-a472-26b8a0edb83d

**Donor-aware continuous single-cell, mixed/blocked, and bulk RNA-seq differential expression with zero tuning knobs.**

https://github.com/user-attachments/assets/f66d1737-4989-424c-a6bb-e3b7a6f87992

Single-cell differential expression usually fails in one of two ways. Cell-level tests (Wilcoxon, t-test, MAST) treat cells from one donor as independent and give 20–82% false-positive rates on real donor-shuffled nulls. Cluster pseudobulk (DESeq2, edgeR, limma-voom) erases continuous gradients, misses rare sub-populations, and leaks composition shifts into gene-level calls.

Isocline handles bulk RNA-seq, paired and repeated-measures cohorts, discrete cell-type DE and cluster-free continuous manifold DE with one donor-level count model. It supports design formulas (`~ condition + batch + sex + age`), arbitrary contrasts, `TREAT` fold-change thresholds, per-gene offsets and weights, and out-of-core `.h5ad`, Zarr and Dask inputs.

![Null calibration and compositional closure](figures/fig1_calibration_and_closure.png)

## What's new in v0.2.1

- **Rare-island recall:** a symmetric Ashman's D split/rejoin guard lifts 5-seed rare-1% 56-cell recall from 0.0% to 94.0%, with 0/80 false calls on pure-DA nulls.
- **Tighter null calibration:** Kang control-split false discoveries fall from 11 to 2 (2.98% FPR), and Haber 2017 rises to 397 / 52 (from 373).
- **v0.2.0 recap:** streaming to 50M cells in 5.43 GB, `block=` paired and random-intercept designs, general contrasts, `TREAT`, offsets and weights.

Full release notes are in [CHANGELOG.md](CHANGELOG.md). Benchmark tables below were measured on v0.2.0.

## Installation

```bash
pip install isocline
```

Prebuilt C++17/OpenMP wheels are built with `cibuildwheel` for Linux (`manylinux_2_28`), macOS `arm64` and Windows. Source installs compile the bundled engine once into `~/.cache/isocline/`, with a `RuntimeWarning` if they fall back to pure NumPy. For optional CUDA acceleration:

```bash
pip install "isocline[gpu]"
```

## Quick start

### Continuous single-cell DE (in-memory or backed `.h5ad`)

```python
import anndata as ad
import isocline

adata = ad.read_h5ad("atlas.h5ad", backed="r")  # raw UMI counts (backed or in-memory)
res = isocline.de(
    adata,
    donor_key="donor_id",
    formula="~ condition + batch + sex",
    contrast="condition[T.Disease]",
    basis="auto",           # streaming condition-orthogonal within-donor PCA
)

print(res.table.sort_values("pval").head(10))
# Columns: gene, log2fc, log2fc_shrunk, peak_log2fc, se, stat, pval, padj, lfsr,
#          pval_global, pval_smooth, pval_rare, converged

# Memory-safe compact stratum-diffused log2FC fields: (K x genes DataFrame, strata codes)
stratum_fields, strata_codes = res.cell_isoclines(["ISG15", "CXCL10"], compact=True)
```

### Paired, multi-timepoint or repeated-measures designs (`block=`)

```python
# Paired / multi-timepoint within-patient contrast (exact block-Schur solver)
res_paired = isocline.bulk(
    counts_df, meta_df,
    formula="~ treatment",
    contrast="treatment[T.treated]",
    block="patient_id",
)

# Between-donor contrast with several tissues/replicates per donor (random-intercept mixed model)
res_mixed = isocline.bulk(
    counts_df, meta_df,
    formula="~ disease + tissue",
    contrast=("disease", "Case", "Control"),
    block="donor_id",
)
```

<details><summary>General contrasts, tximport offsets, quality weights and TREAT</summary>

```python
res = isocline.bulk(
    counts_df, meta_df,
    formula="~ group + batch",
    contrast=("group", "C", "B"),  # or numeric contrast vector/matrix L (L @ beta = 0)
    offset=log_length_offset_dg,   # optional (D, G) per-gene offset matrix
    weights=sample_weights_dg,     # optional (D, G) scale-invariant observation weights
    lfc_threshold=0.5,             # optional McCarthy-Smyth TREAT |log2FC| > 0.5 test (q == 1)
)
```

</details>

## Benchmarks

### Null calibration and ground-truth recovery

False-positive rate on donor-shuffled nulls, with the number of genes at FDR < 0.05 in brackets.

| Cohort / benchmark | Scale | v0.1.1 | **v0.2.0** | edgeR / MAST |
|---|---|---:|---:|---:|
| Myocarditis heart, 42 donors (unintegrated) | 205,596 × 23,573 | 8.37% (142) | **3.43% (47)** | 27.06% (1,081) / 81.56% (19,049) |
| Smillie 2019 UC, 30 donors (unintegrated) | 235,229 × 17,388 | 5.35% (44) | **3.88% (76)** | 3.20% (0) / 80.26% (13,749) |
| Kang 2018 PBMC control, 4 vs 4 | 12,315 × 11,077 | 3.07% | **2.71%** | 5.84% / 23.53% |
| Heavy-tailed t₃ ZINB null, 3 vs 3 | 3,000 × 2,000 | 1.85% (0) | **2.00% (0)** | — |
| Composition-only gradient null, 21 seeds | 3,600 × 600 | median 2/60 | **median 0.0/60** | — |
| Pure DA, zero DE trajectory, 6 seeds | 18,000 × 1,500 | 0–2 FDR calls | **0, 1, 0, 0, 0, 0 FDR calls** | edgeR 385 (71.7%) |
| Opposing gradient / rare 1% niche recall (`basis="auto"`) | 10,000 × 1,500 | 83.3% / 0.0% | **98.3% / 85.0%** | edgeR, limma 0.0% / 0.0% |
| Opposing gradient / rare 1% niche recall (`basis="X_pca"`) | 10,000 × 1,500 | 98.3% / 98.3% | **98.3% / 95.0%** | 0.0% / 0.0% |
| Compositional 10× storm, bias / AUPRC | Bulk 6 × 2,000 | +0.029 / 0.934 | **+0.028 / 0.935** | edgeR −0.209 / 0.833 |

### Real biology

| Cohort | Scale | v0.1.1 | **v0.2.0** | Incumbent |
|---|---|---|---|---|
| GSE52778 paired airway (`block="donor"`, matches `~ donor + dex` to 7.3e-9) | 8 × 22,000 | 8/8 qPCR genes in top 223 | **8/8 in top 251; 4,766 significant; `ZBTB16` #1** | — |
| Reyfman GSE122960 IPF, 16 donors | 79,242 × 20k | 10/10 marker signs (`FABP4` −0.06) | **10/10 signs (`FABP4` −0.80, `SPP1` +1.87, `CHI3L1` +2.30)** | — |
| Kang 2018 IFN-β (`block="replicate"`) | 24,673 × 10k | 12/12 ISGs | **12/12 ISGs (12.4 s)** | — |
| Haber 2017 intestine, *Salmonella* vs control | 5,010 × 11,907 | 531 genes (66 local-only) | **373 (55 local-only)** | edgeR pseudobulk 325 |
| GSE152075 SARS-CoV-2 bulk, 484 donors | 484 × 26,133 | 25.9 s, 10/10 ISGs | **32.7 s, 10/10 ISGs** | edgeR 47.5 s |

![Continuous isoclines and real biology](figures/fig2_continuous_isoclines_and_biology.png)

### Scale (peak RSS and wall time)

| Workload | Scale | v0.1.1 | **v0.2.0** | Gain |
|---|---|---:|---:|---:|
| 50M-cell streaming kernels (accumulator + 3-pass PCA, K=36) | 50M × 30k × 500 donors | 8,400 GB (OOM) | **5.43 GB** (16.1 s accumulate) | 1,548× less RAM |
| 10M-cell end-to-end `de()`, `basis="auto"` | 10M × 2k × 12 donors | 480+ GB (OOM) | **5.02 GB** (3.00% null FPR) | 96× less RAM |
| 500 paired patients via `block=` | 1,000 × 5,000 | 60 GB (OOM) | **1.00 GB, 59.2 s** (5.36% null FPR, 0 FDR) | Unrunnable → 1.0 GB |
| Covariate back-transform (p = 50 / 101, 30k genes) | 30k × p² | 4.3 min / 91 min | **0.67 s / 8.30 s** | 388× / 658× faster |
| Gauge-variance contraction (D = 500 / 5,000) | 30k × D | 14 s / 20 min | **0.25 s / 2.41 s** | 57× / 500× faster |
| Donor-graph spectral gap (D = 500 / 5,000) | Expander graph | 0.171 / 0.0017 | **4.000 / 4.000** | 2,350× stronger |

The 50M-cell kernels run on a repeated 100k CSR template at 40 nonzeros per cell (~15.8 GB at K=128).

![Blind held-out cohorts and scaling](figures/fig3_blind_heldout_and_scaling.png)

Figures 1–3 show v0.1.1 provenance plots; v0.2.0 numbers are in the tables.

## How it works

1. **One count equation** covers bulk (one observation per donor), discrete cell-type strata (`strata_key`) and continuous manifolds (`basis="auto"` or your own embedding).
2. **Out-of-core streaming:** a native C++17/OpenMP accumulator and 3-pass within-donor PCA never build per-donor second-moment tensors, so memory stays flat from thousands to tens of millions of cells.
3. **Paired and repeated measures:** within-block contrasts use an exact block-Schur Firth QLF solver; between-block contrasts run a random-intercept mixed model with Empirical-Bayes correlation moderation.
4. **Compositional closure:** donor pairs are aligned on a sparse expander graph so composition shifts don't leak into gene-level calls.
5. **Exact NB moments and shrinkage:** continuous NB deviance moments for all (μ, φ), monotone Empirical-Bayes variance moderation, effect-size shrinkage and Benjamini–Hochberg FDR.

<details><summary>Model details</summary>

- **Streaming:** row-chunked C++17/OpenMP accumulator templated on stored dtypes (`float32`/`float64`/`int32`/`int64` counts, `int32`/`int64` indices), 2-pass `(K, G)` dispersion accumulation that never allocates `(K, D, G)` tensors, and 3-pass exact within-donor Gram PCA (32 MB Gram matrix).
- **Within-block contrasts:** an O(G · D · p²) block-diagonal Schur-complement Firth QLF solver matches explicit `+ patient` fixed effects to < 1e-8 on the complete pair graph (D ≤ 32), adds within-block links above D = 32, and scales to 500+ paired patients (1,000 samples) in 1.0 GB.
- **Between-block contrasts:** e.g. `~ disease + tissue` with `block="donor"` runs an exchangeable random-intercept model with pooled-ANOVA EB correlation moderation, WLS sandwich variance inflation, residual bias correction and donor-bounded degrees of freedom.
- **Contrasts and ergonomics:** `L @ beta = 0`, DESeq2-style `("group", "C", "B")` tuples, multi-df F-tests (q ≥ 1), McCarthy–Smyth `lfc_threshold` (q = 1), per-gene `offset` matrices used in both IRLS and the compositional gauge, and scale-invariant `weights`.
- **NB moments:** mode-centered discrete summation (sd ≤ 45) plus a discrete atom (k = 0..32) and split 32-point Gauss–Legendre tail quadrature (sd > 45), bicubic-interpolated at 3.7 ns per entry (< 0.1% error for μ in [1e-4, 1e6], φ in [1e-6, 10]; no discontinuity at μ = 25).
- **Donor graph and alignment:** complete pair graph up to D ≤ 32, logarithmic doubling-stride expander above (spectral gap 4.0), sparse O(D) Laplacian solve, SQUAREM-accelerated pairwise-Hodge plus multi-df Stage B alignment, and exact O(G · D) gauge-variance contraction.
- **Manifold strata:** top-down Voronoi partitioning (converged at ≤ 0.1% reassignments, `max_strata = 128`) with Gavish–Donoho signal rank (≤ 50 PCs) and a harmonic-mean donor-overlap reference measure.
- **Moderation and FDR:** chi-square-weighted `Q_90 - Q_50` EB variance moderation with monotone outlier protection, tested-gene BH FDR (`padj = NaN` for never-expressed genes) and explicit convergence flags.

</details>

## Limitations

- The random-intercept model assumes equal within-donor correlation, not random slopes such as `(1 + time | donor)`.
- On steep composition-only gradients, 2 of 21 seeds leaked up to 60/60 calls; supplying an integrated embedding removes this.
- Unintegrated clinical biopsies still give 47–76 genes at `padj < 0.05`, against 1,081 for edgeR and 13,749–19,049 for MAST.
- End-to-end `de()` was run up to 10M cells; the 50M-cell numbers profile only the streaming kernels.
- The CUDA backend accelerates only the Firth IRLS kernel; the default C++ backend is usually faster on CPU.

<details><summary>Full limitations</summary>

1. **Random-intercept scope:** the exchangeable model assumes equal within-block correlation across replicates of a donor (`block="donor"`), like `limma::duplicateCorrelation`, rather than nested random slopes. Across balanced, unbalanced and continuous-covariate multi-replicate nulls (3v3 × 10 through 10v10 unbalanced, 20 seeds each), null FPR averages 4.4%–6.5% with unbiased null fold changes (mean absolute median log2FC ≤ 0.011). Power matches donor-summed pseudobulk at ICC ≤ 0.4 and is modestly lower at ICC = 0.8. In `isocline.de()`, smooth spectral modes are skipped when `block=` is set and do not use `weights=`.
2. **Steep composition-only trajectories:** across 21 seeds (`N(-0.8, 0.5)` vs `N(+0.8, 0.5)`), median false discoveries are 0.0 / 60, but 2 of 21 seeds where auto-PCA aligns poorly with the gradient leak up to 60/60 calls. An integrated embedding removes this.
3. **Unintegrated clinical biopsies:** null FPR is below 5% (Smillie 3.88%, Myocarditis 3.43%), but 47–76 genes still reach `padj < 0.05` because of patient-specific tissue sampling (vs 1,081 for edgeR on Myocarditis and 13,749–19,049 for MAST).
4. **50M-cell scope:** 5.43 GB (K=36) and 15.8 GB (K=128) profile the accumulator and 3-pass PCA on a repeated 100k CSR template; end-to-end `isocline.de()` ran live up to 10M cells (5.02 GB). Streaming PCA takes ~12 min at 50M cells on CPU; a precomputed embedding skips it.
5. **CUDA scope:** `backend="cuda"` accelerates only `solve_firth_qlf`; with OpenMP, the default `backend="cpp"` is usually faster end-to-end.
6. **Single-sample bulk bursts:** extreme one-donor 100× spike-burst nulls reach ~9% raw p < 0.05 (0 BH discoveries).
7. **Figures:** relative figure links render on GitHub but may not render on PyPI.

</details>

<details><summary>Fixed internal constants</summary>

Isocline has zero statistical tuning knobs in its public API. Internal numerical safeguards and architectural constants:

- **Numerical and solver guards:** `eta in [-25, 25]`, leverage `h in [0, 0.999]`, `df_eff >= 0.5`, IRLS `max_iter = 25` (with a `converged` column), SQUAREM `max_cycles = 20` (`tol = 1e-10`, step damping ≤ 1.0, `alpha in [-10, -1]`), 121 × 81 Catmull–Rom table (`log10(mu) in [-6, 6]`, `log10(phi) in [-6, 2]`) over exact NB summation (sd ≤ 45) and a discrete atom (k = 0..32) + split 32-point Gauss–Legendre tail quadrature (`y_left = max(32.5, y_mid - 8*sd)`), non-integer check stride 64 (> 5% warning threshold).
- **Graph, manifold and embedding:** complete donor pair graph for `Da <= 32`, doubling-stride expander above (plus same-block links for blocks of size 2..16); streaming top-2,000 raw `log1p(CP10K)` variable genes (`chunk_size` 100,000 / 25,000); Gavish–Donoho (2014) truncation capped at `max_comps = 50`; Voronoi splitting with `min_leaf_cells = max(2*(p+1), 2*D)` accepted when Ashman's D ≥ 6.0, mutual-nearest-neighbor rejoin of leaves below `min_split_cells` when Ashman's D < 6.0, `min_split_cells = max(2*(p+1), 10*D, N//200)`, `max_strata = 128`, convergence at ≤ 0.1% reassignments (max 15 / 8 passes); harmonic-mean donor-overlap measure (`eps = 1e-4 / K`); up to 6 smooth eigenmodes with λ < 0.95.
- **Empirical Bayes, random intercept and shrinkage:** `psi_cell` clip 500.0; plug-in `phi_cell_dg` shot-noise excess cap 20.0 (floor `mu_est >= 1.0`); [0.10, 0.90] Winsorized bin means in dispersion trends (shared by paired `tau2_e`); chi-square-weighted `Q_90 - Q_50` prior-df estimation (`w_inf = df_info_frac * mu^2 / (mu^2 + 25)`, `d0_global in [0.5, 100]`, lower bisection bound 0.1 → 0.0); random-intercept ANOVA ICC (5%-trimmed pooled mean, `rho in [0, 0.95]`, EB weight `df_between / (df_between + 20)`, `s2_bias_corr` floor 0.2, `p_between = tr(H P_B)` with `w_within_df = ((1-rho)/(1+(m0-1)*rho))^2`); 98% upper Winsorization on donor kurtosis (`kappa4 in [0, 20]`, `geff_ratio >= 1e-4`); asymmetric unimodal Student-t ASH grid (√2 spacing, 6..32 components, +1 null pseudo-count); 8-component spike-and-slab variances 4^0..4^7 (`pi0 in [0.05, 0.999]`, `se_cut = q75` Stage B init).

</details>

## Citation

If you use Isocline in published work, please cite [`CITATION.cff`](CITATION.cff) or:

> Tarashansky, A. (2026). *Isocline: Donor-aware continuous single-cell and bulk differential expression with zero tuning knobs.* MIT License. https://github.com/openevidence/isocline

```bibtex
@software{tarashansky2026isocline,
  author  = {Tarashansky, Alexander},
  title   = {Isocline: Zero-Tuning Donor-Aware Continuous Single-Cell and Bulk Differential Expression},
  year    = {2026},
  version = {0.2.1},
  url     = {https://github.com/openevidence/isocline},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
