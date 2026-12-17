# Isocline v0.3.0

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/isocline/blob/main/paper/ISOCLINE.pdf)

https://github.com/user-attachments/assets/77d42478-b831-4df8-a472-26b8a0edb83d

**Donor-aware continuous single-cell, mixed/blocked, and bulk RNA-seq differential expression with zero tuning knobs.**

https://github.com/user-attachments/assets/f66d1737-4989-424c-a6bb-e3b7a6f87992

Single-cell differential expression usually fails in one of two ways. Cell-level tests (Wilcoxon, t-test, MAST) treat cells from one donor as independent and give 20–82% false-positive rates on real donor-shuffled nulls. Cluster pseudobulk (DESeq2, edgeR, limma-voom) erases continuous gradients, misses rare sub-populations, and leaks composition shifts into gene-level calls.

Isocline handles bulk RNA-seq, paired and repeated-measures cohorts, discrete cell-type DE and cluster-free continuous manifold DE with one donor-level count model. It supports design formulas (`~ condition + batch + sex + age`), arbitrary contrasts, `TREAT` fold-change thresholds, per-gene offsets and weights, and out-of-core `.h5ad`, Zarr and Dask inputs.

![Null calibration and compositional closure](figures/fig1_calibration_and_closure.png)

## What's new in v0.3.0

- **Exact NB profile MLE gauge:** cuts 20× unequal-depth pairwise bias 27× (−2.747 to −0.101 log2FC) and depth-confounded bulk RMSE 4.3×.
- **Exact scaled-NB deviance moments:** eliminates −87% variance-moment scaling error and extends the bicubic table accurately up to φ = 1,000.
- **Outlier-proof splitting + rare-island guard:** drops 21-seed gradient-null false calls from max 60/60 to max 1/60 while keeping v0.2.1's Ashman's D rare-island guard.
- **Joint stratum-blocked global and smooth tests:** drops synthetic count pooling and unlocks smooth spectral modes under `block=`, `offset=`, `weights=`, and `TREAT`.
- **Fuller–Battese whitened GLS:** removes 109× fake `G_eff` inflation at ICC = 0.8 and lifts unbalanced TPR from 0.0% to 17.1% (AUPRC 0.493 → 0.679).

Full release notes and tradeoffs are in [CHANGELOG.md](CHANGELOG.md).

## Installation

```bash
pip install isocline
```

Prebuilt C++17/OpenMP wheels are built with `cibuildwheel` for Linux (`manylinux_2_28`), macOS `arm64` and Windows. Source installs compile the bundled C++17 engine automatically into `~/.cache/isocline/` and warn if falling back to chunked NumPy. For optional CUDA acceleration:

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

# Between-donor contrast with several tissues/replicates per donor (Fuller-Battese whitened GLS)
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

### Mathematical invariants and mixed-model power (v0.2.0 vs v0.3.0)

| Benchmark | v0.2.0 | v0.3.0 | Change |
|---|---:|---:|---:|
| Unequal-depth NB gauge bias (20× depth, φ = 1.0, 10k nulls) | −2.747 log2FC | **−0.101 log2FC** | 27× lower bias |
| Depth-confounded bulk null (6v6, 5× depth, φ = 0.5, 5k genes) | RMSE 0.066 | **RMSE 0.015** | 4.3× lower RMSE |
| Scaled-NB deviance moments (k = 10, φ = 1.0) | −37.7% E / −87.1% V | **0.00% E / 0.00% V** | Exact invariance |
| Single-outlier collapse (2-cluster / gradient + 1 outlier) | 17 → 1 / 12 → 1 strata | **20 → 21 / 13 → 14 strata** | No collapse |
| Missing-stratum dropout null (40% drop stratum 0) | −0.017 log2FC (0 FDR) | **−0.006 log2FC (0 FDR)** | 3× lower bias |
| Random-intercept `G_eff / G` (10 × 10, ICC = 0.8, indep.) | 0.0092 | **1.0000** (4.10% FPR) | 109× inflation fixed |
| Unbalanced random-intercept (B = 10, m ∈ [1, 10], ICC = 0.8) | 0.0% TPR / 0.493 AUPRC | **17.1% TPR / 0.679 AUPRC** | +17.1 pp / +0.186 |

### Null calibration and ground-truth recovery

False-positive rate on donor-shuffled nulls, with the number of genes at FDR < 0.05 in parentheses.

| Cohort / benchmark | Scale | v0.2.0 | v0.3.0 | edgeR / MAST |
|---|---|---:|---:|---:|
| Kang 2018 PBMC control, 4 vs 4 | 12,315 × 11,077 | 2.69% (6), 96.4 s | **1.40% (4)**, 57.2 s | 5.84% / 23.53% |
| Smillie 2019 UC, 30 donors (unintegrated)† | 235,229 × 17,388 | 3.88% (76) | **4.17% (65)**, 1,882 s | 3.20% (0) / 80.26% (13,749) |
| Myocarditis heart, 42 donors (unintegrated)† | 205,596 × 23,573 | **3.43% (47)** | 8.91% (108), 2,209 s | 27.06% (1,081) / 81.56% (19,049) |
| Heavy-tailed t₃ ZINB null, 3 vs 3 | 3,000 × 2,000 | **2.00% (0)** | 5.90% (0) | — |
| Composition-only gradient null, 21 seeds | 3,600 × 600 | median 0/60 (max 60) | **median 0/60 (max 1)** | — |
| Composition-only gradient null + 5 outliers, 5 seeds | 3,600 × 600 | 40, 40, 40, 40, 40 | **0, 1, 0, 0, 0** | — |
| Pure DA, zero DE trajectory, 6 seeds | 18,000 × 1,500 | **0, 1, 0, 0, 0, 0** | 3, 2, 2, 0, 2, 1 | edgeR 385 (71.7%) |
| Rare 1% 56-cell island, 5 seeds (`basis="auto"`, v0.2.1: 94.0%‡) | 5,600 × 350 | — | 90.0% (4 FPs: 0,0,1,3,0; 5/5 intact) | — |
| Two-island 48-cell pure-DA null, 80 seeds (v0.2.1: 0/80‡) | 2,496 × 200 | — | 5/80 runs (6/16,000 genes) | — |
| Opposing gradient / rare 1% niche (`basis="auto"`) | 10,000 × 1,500 | **98.3% / 85.0%** | 86.7% / 8.3% | edgeR, limma 0.0% / 0.0% |
| Opposing gradient / rare 1% niche (`basis="X_pca"`) | 10,000 × 1,500 | **98.3% / 95.0%** | 98.3% / 93.3% | 0.0% / 0.0% |
| Compositional 10× storm, bias / AUPRC | Bulk 6 × 2,000 | **+0.028 / 0.935** | +0.031 / 0.933 | edgeR −0.209 / 0.833 |

### Real biology

| Cohort | Scale | v0.2.0 | v0.3.0 | Incumbent |
|---|---|---|---|---|
| GSE52778 paired airway (`block="donor"`) | 8 × 22,000 | **8/8 top 251** (4,766 sig, `ZBTB16` #1), 12.3 s | 8/8 top 257 (4,774 sig, `ZBTB16` #1), **4.5 s** | — |
| Reyfman GSE122960 IPF, 16 donors† | 79,242 × 20k | 10/10 signs (`SPP1` +1.87, `CHI3L1` +2.30) | **10/10 signs (`SPP1` +3.13, `CHI3L1` +2.24)**, 975 s | — |
| Kang 2018 IFN-β (`block="replicate"`, `X_pca`) | 24,673 × 10k | 12/12 ISGs (2,954 sig, smooth off), 94.4 s | **12/12 ISGs (4,218 sig, 1,073 smooth)**, 140.0 s | — |
| Haber 2017 intestine, *Salmonella* vs control† | 5,010 × 11,907 | 373 (55 local-only) | 1,066 (88 local-only), 183.2 s | edgeR pseudobulk 325 |
| GSE152075 SARS-CoV-2 bulk, 484 donors† | 484 × 26,133 | **32.7 s**, 10/10 ISGs | 114.3 s, 10/10 ISGs (21,228 sig) | edgeR 47.5 s |

*†Measured pre-rebase before adding the v0.2.1 Ashman's D guard (e.g. Kang control moved 1 → 4 calls). Smillie, Myocarditis, Reyfman, and 500-pair/Haber ran concurrently across 4 jobs on a 32-core Linux runner.*

*‡From v0.2.1 release notes; the rare-island lift originates in v0.2.1 PR #2.*

![Continuous isoclines and real biology](figures/fig2_continuous_isoclines_and_biology.png)

### Scale (peak RSS and wall time)

Rows marked *(v0.2.0)* are unchanged streaming/kernel baselines from v0.2.0.

| Workload | Scale | v0.1.1 | v0.2.0 | v0.3.0 |
|---|---|---:|---:|---:|
| 50M-cell streaming kernels *(v0.2.0)* | 50M × 30k × 500 donors | 8,400 GB (OOM) | **5.43 GB** (16.1 s accumulate) | *inherited kernel* |
| 10M-cell end-to-end `de()` *(v0.2.0)* | 10M × 2k × 12 donors | 480+ GB (OOM) | **5.02 GB** (3.00% null FPR) | *inherited kernel* |
| 500 paired patients via `block=` | 1,000 × 5,000 | 60 GB (OOM) | **1.00 GB, 59.2 s** (5.36% FPR) | 3.33 GB*, 185.5 s (5.36% FPR) |
| Covariate back-transform *(v0.2.0)* | 30k × p² (p = 50 / 101) | 4.3 min / 91 min | **0.67 s / 8.30 s** | *inherited kernel* |
| Gauge-variance contraction *(v0.2.0)* | 30k × D (D = 500 / 5,000) | 14 s / 20 min | **0.25 s / 2.41 s** | *inherited kernel* |
| Donor-graph spectral gap *(v0.2.0)* | D = 500 / 5,000 | 0.171 / 0.0017 | **4.000 / 4.000** | **4.000 / 4.000** |

*\*Measured in the same process that also ran Haber 2017, concurrently with 3 other large-cohort runs.*

![Blind held-out cohorts and scaling](figures/fig3_blind_heldout_and_scaling.png)

Figures 1–3 show v0.1.1 provenance plots; v0.2.0 and v0.3.0 numbers are in the tables.

## How it works

1. **One count equation** covers bulk (one observation per donor), discrete cell-type strata (`strata_key`) and continuous manifolds (`basis="auto"` or your own embedding).
2. **Out-of-core streaming:** a native C++17/OpenMP accumulator and 3-pass within-donor PCA never build per-donor second-moment tensors, keeping memory flat up to tens of millions of cells.
3. **Outlier-proof strata with rare-island preservation:** trimmed principal-axis feasible-interval 1D Ward bisection protects against outlier collapse while the Ashman's D ≥ 6.0 guard preserves isolated rare islands.
4. **Joint stratum-blocked global and smooth inference:** native-count block-Schur Firth QLF combines strata without synthetic pooling, and influence-function smooth modes work under `block=`, `offset=`, `weights=`, and `TREAT`.
5. **Paired, repeated-measures, and shrinkage:** within-block contrasts use exact block-Schur Firth QLF; between-block contrasts run Fuller–Battese whitened GLS; monotone EB moderation, ASH shrinkage, and BH FDR finish inference.

<details><summary>Model details</summary>

- **Streaming:** row-chunked C++17/OpenMP accumulator templated on stored dtypes (`float32`/`float64`/`int32`/`int64` counts, `int32`/`int64` indices), 2-pass `(K, G)` dispersion accumulation, and 3-pass exact within-donor Gram PCA (32 MB Gram matrix).
- **Compositional gauge:** exact closed-form quadratic NB profile MLE inside SQUAREM-accelerated Pairwise-Hodge on a complete graph (D ≤ 32) or doubling-stride expander (D > 32, spectral gap 4.0), plus multi-df Stage B refinement.
- **Within-block contrasts:** exact O(G · D · p²) block-diagonal Schur-complement Firth QLF matches explicit `+ patient` fixed effects to < 1e-8 (D ≤ 32) and scales to 500+ paired patients.
- **Between-block contrasts:** exact O(G · D · p²) Fuller–Battese whitened exchangeable GLS Wald testing (2 outer pooled-ANOVA EB ICC updates) with whitened `G_eff` and exact `R(rho_g)^{-1}` gauge-variance contraction.
- **NB deviance moments:** 121 × 91 Catmull–Rom table (`log10(mu) in [-6, 6]`, `log10(phi) in [-6, 3]`) with exact scaling invariance (`mu_e = mu / k`, `phi_e = phi`, and `mu * w`, `phi / w` under precision weights).

</details>

## Limitations

- Myocarditis heart donor-shuffled null† rises from 3.43% (47 FDR) to 8.91% (108 FDR; still 10× below edgeR), and pure-DA 6-seed FDR calls move from 0, 1, 0, 0, 0, 0 to 3, 2, 2, 0, 2, 1.
- The random-intercept model assumes equal within-donor correlation rather than nested random slopes such as `(1 + time | donor)`, with 6.46% mean null FPR on unbalanced ICC = 0.8 tests.
- On the synthetic `basis="auto"` rare-1% benchmark, small-leaf admission isolates a 50-cell island (45 case, 5 control; 8.3% recall vs 80.0% pre-rebase, 85.0% v0.2.0; `basis="X_pca"` stays 93.3%).
- Against v0.2.1 rare-island benchmarks, 5-seed 56-cell recall is 90.0% with 4 FPs (vs 94.0%) and two-island 48-cell nulls hit 5/80 runs (6/16,000 genes, near nominal 5%, vs 0/80).
- On large cohorts, finer K = 128 partitioning increases wall time (for example GSE152075† 32.7 s → 114.3 s on a 32-core Linux runner).
- End-to-end `de()` was run up to 10M cells; the 50M-cell numbers profile only the streaming kernels, and CUDA accelerates only the Firth IRLS kernel.

<details><summary>Full limitations</summary>

1. **Random-intercept scope:** the exchangeable Fuller–Battese GLS Wald model assumes equal within-block correlation across replicates of a donor (`block="donor"`), like `limma::duplicateCorrelation`, rather than nested random slopes. It uses deviance-moment effective df in the Empirical-Bayes step and reaches 6.46% mean null FPR (1.6 mean false discoveries) across 10 unbalanced ICC = 0.8 seeds.
2. **Unintegrated clinical biopsies:** Kang control drops from 6 to 4 FDR calls (1.40% FPR; `HBB` and `HBA2` remain significant; 1 FDR pre-rebase), Smillie UC† drops from 76 to 65 FDR calls (4.17% FPR), and Myocarditis† rises from 3.43% (47 FDR) to 8.91% (108 FDR; vs 1,081 for edgeR and 19,049 for MAST).
3. **Within-stratum curvature:** on an extreme confounded synthetic test (slope 1.5 with strong composition shift), piecewise-constant strata leave 44/50 gradient-null FDR calls (vs 39/50 in v0.2.0; DE slope ratio 0.802 vs 0.833; background null FPR 9.0%). On a nonlinear quadratic pure-DA null, they show 32.0% FPR (2/50 FDR vs 20.0% / 0 in v0.2.0; background null FPR 4.7%).
4. **50M-cell and CUDA scope:** 5.43 GB (K = 36) profiles the accumulator and 3-pass PCA on a repeated 100k CSR template; end-to-end `isocline.de()` ran live up to 10M cells (5.02 GB). `backend="cuda"` accelerates only `solve_firth_qlf`.
5. **Single-sample bulk bursts and figures:** extreme one-donor 100× spike-burst nulls reach ~9% raw p < 0.05 (0 BH discoveries). Relative figure links render on GitHub but may not render on PyPI.

</details>

<details><summary>Fixed internal constants</summary>

Isocline has zero statistical tuning knobs in its public API. Internal numerical safeguards and architectural constants:

- **Numerical and solver guards:** `eta in [-25, 25]`, leverage `h in [0, 0.999]`, `df_eff >= 0.5`, IRLS `max_iter = 25`, GLS step damping cap 2.0 (convergence 1e-9), SQUAREM `max_cycles = 20` (`tol = 1e-10`, step damping ≤ 1.0, `alpha in [-10, -1]`), 121 × 91 Catmull–Rom table (`log10(mu) in [-6, 6]`, `log10(phi) in [-6, 3]`) over exact NB summation (sd ≤ 45; heavy-tail `r < 2` right bound `ceil(40 / -log(q)) + 50` capped at 200,000) and discrete atom (k = 0..32) + split 32-point Gauss–Legendre tail quadrature (`y_left = max(32.5, y_mid - 8*sd)`), non-integer check stride 64 (> 5% warning).
- **Graph, manifold and embedding:** complete donor pair graph for `Da <= 32`, doubling-stride expander above (plus same-block links for blocks of size 2..16); streaming top-2,000 within-donor `log1p(CP10K)` variable genes (pooled fallback when `D * G > 10^8`); Gavish–Donoho (2014) truncation capped at `max_comps = 50`; principal-axis feasible-interval 1D Ward bisection (`max_axes = 5`, trim `min(0.01, 0.25 * min_leaf_cells / n)`, contrast-singleton guard `h_full >= 1 - 1e-6` and `h_full - h_nuisance > 1e-6`, `min_leaf_cells = max(2*(p+1), 2*D)` accepted when Ashman's D ≥ 6.0 and `cnt >= 2` is identifiable, `min_split_cells = max(2*(p+1), 10*D, N//200)`, streaming 1,024-bin histogram over `[0.001, 0.999]` above `n_k = 10^6`, `max_strata = 128`, polish max 8 passes, mutual-nearest-neighbor rejoin below `min_split_cells` when Ashman's D < 6.0); up to 6 abundance-weighted smooth eigenmodes with λ < 0.95.
- **Empirical Bayes, random intercept and shrinkage:** `psi_cell` clip 500.0; default fallback dispersion `tau2 = 0.05`; legacy `phi_cell_dg` shot-noise cap 20.0 (floor `mu_est >= 1.0`) and `[0.10, 0.90]` Winsorized paired `tau2_e`; chi-square-weighted `Q_90 - Q_50` prior-df estimation (`w_inf = df_info_frac * mu^2 / (mu^2 + 25)`, `d0_global in [0.5, 100]`, lower bisection bound 0.1 → 0.0); random-intercept ANOVA ICC (5%-trimmed pooled mean, `rho in [0, 0.95]`, 2 outer GLS/ICC updates, EB weight `df_between / (df_between + 20)`, `p_between = tr(H P_B)` with `w_within_df = ((1-rho)/(1+(m0-1)*rho))^2`); 98% upper Winsorization on donor kurtosis (`kappa4 in [0, 20]`, `geff_ratio >= 1e-4`); asymmetric unimodal Student-t ASH grid (√2 spacing, 6..32 components, +1 null pseudo-count); 8-component spike-and-slab variances 4^0..4^7 (`pi0 in [0.05, 0.999]`, `se_cut = q75` Stage B init).

</details>

## Citation

If you use Isocline in published work, please cite [`CITATION.cff`](CITATION.cff) or:

> Tarashansky, A. (2026). *Isocline: Donor-aware continuous single-cell and bulk differential expression with zero tuning knobs.* MIT License. https://github.com/openevidence/isocline

```bibtex
@software{tarashansky2026isocline,
  author  = {Tarashansky, Alexander},
  title   = {Isocline: Zero-Tuning Donor-Aware Continuous Single-Cell and Bulk Differential Expression},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/openevidence/isocline},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
