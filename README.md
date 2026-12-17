# Isocline

[![Paper (v0.1.0 preprint)](https://img.shields.io/badge/Paper-PDF-b31b1b)](paper/ISOCLINE.pdf)


https://github.com/user-attachments/assets/77d42478-b831-4df8-a472-26b8a0edb83d

**Donor-aware continuous single-cell and bulk RNA-seq differential expression with zero tuning knobs.**

Single-cell differential expression typically breaks in two opposite directions: cell-level tests (`Wilcoxon`, `t-test`, `MAST`) treat cells from the same donor as independent observations and produce 20–82% false-positive rates on real donor-shuffled nulls, whereas discrete cluster pseudobulk (`DESeq2`, `edgeR`, `limma-voom`) destroys continuous developmental or activation gradients, misses rare sub-populations, and leaks donor-level cell-composition shifts into gene-level false discoveries.

**Isocline** unifies **bulk RNA-seq**, **discrete cell-type DE**, and **cluster-free continuous manifold DE** under one donor-level count-physics engine—supporting general multi-covariate design formulas (`~ condition + batch + sex + age`), multi-degree-of-freedom contrasts, compositional-closure alignment, Empirical-Bayes variance and effect-size shrinkage, and zero-subsampling scaling to 10,000,000 cells on CPU (C++20/OpenMP) or optional CUDA GPU.

---

## Key Capabilities

- **One unified count-physics equation** across bulk RNA-seq (`N = D`, `kappa = rho = 1`, `psi_cell = 0`), discrete cell-type strata (`strata_key`), and continuous single-cell manifolds (`basis="auto"` / `"within_donor_pca"`, or a named `adata.obsm` embedding).
- **Zero tuning knobs:** no user-tuned neighborhood `k`, resolution parameter, pseudocount, dispersion cap, or shrinkage threshold; fixed dimensionless and numerical constants are documented transparently in the [Constants Audit](#constants-audit) below.
- **Block-QR Heinze–Schemper Firth quasi-likelihood:** handles complete separation (`{0,0,0}` vs `{8,12,15}`), arbitrary affine shifts/rescalings of covariates (e.g., `year = 2019..2023`), and arbitrary rank-`q` contrasts without Hauck–Donner collapse.
- **Two-stage compositional closure defense:** Overdispersed Pairwise-Hodge Scale-Model Gauge with donor-shared sandwich covariance plus contrast-space asymmetric spike-and-slab mode refinement (for scalar contrasts), tempered by finite-rank-debiased effective independent gene count (`G_eff / G`).
- **Robust Empirical-Bayes moderation:** upper-half log-`F` prior degrees of freedom estimated on continuous-count genes (`mean_mu_eff >= 5`) with log-survival order-statistic upper-tail protection and a monotone running-minimum envelope (tie- and permutation-invariant, smooth on small-df paired bulk designs).
- **Continuous state-resolved differential expression:** Gavish–Donoho within-donor state PCA + deterministic Lloyd-refined Voronoi landmark manifold (zero count mutation) + directly-standardized global test + `O(G D p^2)` block-Schur paired two-pole smooth spectral modes + fine micro-strata Weighted Simes + zero-subsampling cell-level continuous isoclines (`res.cell_isoclines()`).
- **Pure-CPU installable with automatic native C++20/OpenMP acceleration** (on-demand cached compilation into `~/.cache/isocline/`, graceful NumPy fallback, optional PyTorch/CUDA acceleration via `pip install "isocline[gpu]"`).

---

## Installation

```bash
pip install isocline
# Optional PyTorch/CUDA acceleration:
pip install "isocline[gpu]"
```

Requires Python `>= 3.10`. A C++20 compiler (`g++` or `clang++`) is used automatically on first run to compile the native OpenMP engine into a local user cache (`~/.cache/isocline/`); if no compiler is present, Isocline falls back cleanly to its pure-NumPy backend.

---

## Quick Start

### 1. Continuous Single-Cell Manifold DE (`AnnData`, zero subsampling)

```python
import anndata as ad
import isocline

adata = ad.read_h5ad("cohort.h5ad")  # raw nonnegative integer counts in .X (or layer="counts")
res = isocline.de(
    adata,
    donor_key="donor_id",
    formula="~ condition + batch + sex + age",
    contrast="condition[T.treated]",
    basis="auto",  # computes condition-orthogonal within-donor state PCA (or pass e.g. basis="X_harmony")
)

# Gene-level summary table (omnibus + global / smooth-gradient / rare-niche p-values + shrunk log2FC + lfsr)
print(res.table.nsmallest(10, "padj"))

# Smooth continuous cell-level log2FC fields across ALL cells (zero subsampling)
iso = res.cell_isoclines(genes=["ISG15", "CXCL10"], shrunk=True)
```

### 2. Discrete Cell-Type DE

```python
res_ct = isocline.de(
    adata,
    donor_key="donor_id",
    formula="~ condition + sex",
    contrast="condition[T.treated]",
    strata_key="cell_type",
)
```

### 3. Bulk RNA-seq DE (exact `N = D` limit of the same engine)

```python
import pandas as pd
import isocline

res_bulk = isocline.bulk(
    counts_df,     # (samples x genes) raw count DataFrame
    metadata_df,   # sample metadata aligned on index
    formula="~ cell + dex",
    contrast="dex[T.untrt]",
)
```

---

## Benchmarks (`v0.1.1`)

All benchmarks were run with zero cell subsampling on raw nonnegative integer counts against installed `edgeR` (v4.4.0 QLF), `limma-voom` (v3.62.1), `PyDESeq2` (v0.7.0), `Scanpy` (v1.13.1 `wilcoxon` / `t-test`), and a `MAST`-style hurdle baseline. Six real public cohorts (`1.04M` analyzed single cells + `484` bulk donors) were held out from development design (see [Honest Limitations](#honest-limitations) for re-evaluation history after correctness bug fixes).

### Calibration & Compositional Closure

![Null calibration and compositional closure](figures/fig1_calibration_and_closure.png)

| Real Donor-Shuffled Null Cohort | Split | Scale (Cells / Donors / Genes) | Isocline FPR@5% | edgeR-QLF | limma-voom | Scanpy Wilcox / t-test | MAST-hurdle |
|---|---|---|---:|---:|---:|---:|---:|
| Kang 2018 PBMC (`ctrl`, 5 splits) | Dev | 12,315 / 8 / 11,077 | **3.07%** | 5.84% | 5.60% | 5.80% / 21.58% | 23.53% |
| Bhattacherjee PFC (`3 vs 3`) | Dev | 12,936 / 6 / 16,023 | **1.49%** | 1.12% | 0.84% | 13.64% | 27.13% |
| CVID Blood PBMC (CELLxGENE, multi-cov, 3 splits) | Dev | 95,064 / 18 / 15,784 | **3.59%** | 2.33% | 2.07% | 35.37% | 49.15% |
| GSE126848 Human Liver Bulk (`3 vs 3`, 5 splits) | Dev | Bulk / 6 / 14,042 | **2.98%** | 2.12% | 1.47% | — | — |
| **Smillie 2019 Ulcerative Colitis** | **Held-Out** | **235,229 / 30 / 17,388** | **5.35%** | 3.20% | 3.17% | 25.75% | 80.26% |
| **Zhang 2021 TNBC Immunotherapy** | **Held-Out** | **489,490 / 22 / 17,270** | **6.97%** | 4.39% | 3.37% | 73.66% (`t-test`) | 77.57% |
| **Human Heart Myocarditis (CELLxGENE)** | **Held-Out** | **205,596 / 42 / 23,573** | **8.37%** | **27.06%** | 24.77% | 76.72% (`t-test`) | 81.56% |
| **Clonal Hematopoiesis (CELLxGENE)** | **Held-Out** | **66,985 / 24 / 16,209** | **3.69%** | 2.10% | 1.49% | 28.03% | 41.72% |
| **Atrial Fibrillation (CELLxGENE)** | **Held-Out** | **41,279 / 12 / 18,020** | **3.96%** | 4.96% | 4.40% | 26.52% | 57.01% |
| **GSE152075 SARS-CoV-2 Bulk (`3v3` / `10v10`)** | **Held-Out** | **Bulk / 484 / 20,508** | **1.22% / 4.43%** | — | — | — | — |

### Continuous Manifold Power, Rare 1% Niches & Real Biological Discovery

![Continuous manifold isoclines and biological discovery](figures/fig2_continuous_isoclines_and_biology.png)

| Adversarial & Biological Benchmark | Metric | Isocline | edgeR-QLF | limma-voom | PyDESeq2 |
|---|---|---:|---:|---:|---:|
| Opposing Continuous Gradient (`+1.4/-1.4`; supplied `basis="X_pca"` / default `basis="auto"`) | Recall @ FDR<5% | **98.3%** / 83.3% | 0.0% | 0.0% | 0.0% |
| Rare 1% Sub-Population DE (supplied `basis="X_pca"` / default `basis="auto"`) | Recall @ FDR<5% | **98.3%** / 0.0% | 0.0% | 0.0% | 0.0% |
| Compositional 10× Storm (`3 vs 3`, heterogeneous + correlated) | Null LFC Bias / AUPRC | **+0.0287 / 0.934** | -0.2090 / 0.833 | -0.2133 / 0.810 | -0.1302 / 0.927 |
| Pure-DA + Zero-DE Curved Trajectory (`basis="auto"`, see Limitations) | Gradient False FDR<5% | **0** (`8.5%` FPR) | 385 (`71.7%` FPR) | 378 (`72.3%` FPR) | — |
| Haber 2017 Intestinal Crypt-Villus Infection | Total / Local-Only Sig Genes | **531 (66 local-only)** | 325 (0 local) | — | — |
| Kang 2018 Paired IFN-β (24,673 PBMCs, integrated `X_pca`) | Canonical ISGs / Total Sig | **12/12** (`3,702`) | — | — | — |
| Perturb-seq (12 CRISPRi target knockdowns) | On-Target Recovery @ FDR<5% | **12/12** | — | — | — |
| Bulk `airway` (`~ cell + dex`, 22,369 genes) | Spearman LFC vs edgeR / Time | **0.9971 / 2.49s** | 1.0000 / 6.33s | — / 2.80s | — / 23.72s |
| Bulk `GSE152075` SARS-CoV-2 (484 donors, 20,508 genes) | Canonical ISGs / Spearman / Time | **10/10 / 0.9574 / 25.9s** | — / 1.0000 / 47.5s | — / — / 8.1s | — |

### Held-Out Generalization & 10M-Cell Scaling

![Held-out generalization and scaling to 10M cells](figures/fig3_blind_heldout_and_scaling.png)

| Dataset Scale (Zero Subsampling; note gene count varies across workloads) | Nonzeros | CPU C++20/OpenMP | H100 CUDA | Null FPR@5% |
|---|---:|---:|---:|---:|
| Bulk `12 × 20,000` | dense | **1.99 s** | 2.46 s | — |
| Bulk `100 × 20,000` | dense | **7.13 s** | 7.24 s | — |
| scRNA `50,000 × 10,000` (12 donors) | 15M | **34.59 s** | 37.34 s | 3.27% |
| scRNA `250,000 × 5,000` (12 donors) | 37.5M | **14.16 s** | 15.63 s | 3.90% |
| scRNA `1,000,000 × 2,000` (12 donors) | 100M | **9.03 s** | 9.67 s | 4.50% |
| scRNA `10,000,000 × 2,000` (12 donors) | 400M | **39.89 s** | **41.38 s** | 4.20% |

---

## Constants Audit

Isocline requires **zero dataset-specific tuning knobs** for inference (`cell_isoclines(smooth_steps=2)` exposes an optional visualization diffusion smoothing count). Fixed dimensionless, statistical, and computational constants retained in `src/isocline/` are documented openly below:

| Module | Constant(s) | Role & Justification |
|---|---|---|
| `_core_cpp.cpp` | `eta in [-25, 25]`, `h <= 0.999`, step damp `2.0`, tol `1e-10`, `max_iter = 25`, relative ridge `1e-12` | Numerical stability guards in orthonormalized QR IRLS coordinates. |
| `_core_cpp.cpp` | `mu_e < 25` discrete NB sum (`K_hi in [30, 600]`, tail stop `0.99999`) vs Gamma limit; clamps `e in [0.05, 5]`, `v in [0.05, 25]` | Quadrature rule for expected NB deviance moments. |
| `_core_cpp.cpp` | `slab_vars = 2^(0, 2, ..., 14)`, `pi0 in [0.05, 0.999]`, `40` EM iters, `tol = 1e-10` | Broad geometric variance grid in Pairwise-Hodge spike-and-slab shift estimation. |
| `math_core.py` | Fibonacci strides `(1, 2, 3, 5, 8, 13, D//2)` | Canonical expander graph for `O(D)` Pairwise-Hodge scaling (complete graph for `D <= 13`). |
| `math_core.py` | Smooth dispersion trend bins (`<= 10`), clips `[1e-4, 4.0]`, Winsorization `[0.10, 0.90]`, `psi_cell` clip `20.0` | Robust mean-dispersion baseline initialization. |
| `math_core.py` | `df_eff >= 0.5`, `d0_global in [0.5, 100]` (`d0_g in [0, d0_global]`, bisection lower bound `0.1` -> `0.0`), continuous-count filter `mean_mu_eff >= 5` (fallback to all valid when `< 30`), trend minimum `n_val >= 40` / `>= 8` per bin (`n_val < 10` unmoderated fallback), upper-half `Q_90 - Q_50` log-F matching, `0.98` kurtosis Winsorization (`kappa4 <= 20`, `geff >= 1e-4`) | Finite-sample Empirical-Bayes regularization, heavy-tail df adjustment, and monotone upper-tail outlier protection. |
| `math_core.py` | Stage B contrast mode refinement (`Ge >= 50`, `se_cut = q75`, `slab_vars = 2^(0..12)`, `40` iters) | Group-level asymmetric closure refinement for scalar contrasts. |
| `math_core.py` | ASH `n_grid in [6, 32]` (`geomspace(w_min, w_max)`), `400` EM iters, `tol = 1e-7`, `log_p` tail threshold `-50` | Unimodal asymmetric scale-mixture shrinkage grid and convergence tolerance. |
| `manifold.py` | `K_target = clip(N // max(15*D, 60), 1, 36)`, `5` deterministic Lloyd iterations, `k_lm = ceil(log2 K)`, affinity prune `1e-3`, majority support `cov_d > 0.5` | Computational resolution cap, Voronoi refinement, and donor-identifiability support filter (zero count mutation). |
| `api.py` | `n_comps <= 15` with Gavish–Donoho (2014) unknown-noise median rule `omega(beta)` truncation, top `2000` variable genes in `within_donor_pca`, `75%` donor-presence rule & `[0.10, 0.90]` trimmed mean for `pi_k`, up to `6` smooth eigenmodes (`lam < 0.95`), `smooth_steps = 2` | Dimensionality, shared-support reference measure, and spectral mode caps. |

---

## Honest Limitations

- **Held-out re-evaluation history:** The six held-out cohorts were initially evaluated on v0.1.0, then re-evaluated after correctness fixes (64-bit indexing, block-QR design invariance, unified streaming manifold, Gavish–Donoho within-donor state PCA, and monotone Empirical-Bayes prior-df moderation). No dataset-specific hyperparameters were tuned on the held-out cohorts.
- **Strong global perturbation + cell-type-specific shocks:** `basis="auto"` always computes Isocline's condition-orthogonal within-donor state PCA rather than silently reading an unintegrated `adata.obsm["X_pca"]`. When a perturbation induces massive cell-type-specific expression shifts (such as IFN-β in PBMCs), passing a batch-integrated embedding explicitly via `basis` recovers full statistical power across all cell states (e.g., on Kang 2018 paired IFN-β, default `basis="auto"` recovers 12/12 canonical ISGs with 316 total discoveries vs 3,702 with pre-integrated `basis="X_pca"`). Similarly, isolating ultra-rare (~1%) sub-populations in continuous mode requires a supplied embedding that separates the rare niche (`sim_gradient_and_rare1pct` achieves 98.3% opposing-gradient / 98.3% rare-1% recall on supplied `basis="X_pca"`, vs 60.0–83.3% opposing-gradient / 0.0% rare-1% recall across seeds 404–406 on default `basis="auto"`, because within-donor PCA does not isolate 100 rare cells into a single identifiable stratum).
- **Large multi-tissue biopsy cohorts:** On held-out multi-patient clinical atlases with unmodeled batch/site structure (Smillie 2019 UC, Zhang 2021 TNBC, Human Heart Myocarditis), continuous-manifold null FPR@5% sits at **5.35%–8.37%** (25–142 false calls at FDR 5%, vs 13,181–19,049 for cell-level `MAST` across these three biopsy cohorts and 1,081 for `edgeR` on Myocarditis, though above `edgeR`'s 0 on Smillie/Zhang).
- **Extreme continuous composition shifts & outlier bursts:** Under pure composition shifts along a steep 1D trajectory with zero true DE (`3.2 SD` condition separation), default `basis="auto"` yields a median of 2/60 gradient false calls across 21 seeds (bimodal range 0–53: 16/21 seeds give 0–7, 5/21 give 14–53) and 3.8–12.0% per-gene `p < 0.05` on curved trajectories (`0–2 / 600` BH discoveries across seeds 202–207 on `sim_pure_da_zero_de`; `0` on seed 202). On single-sample 100× outlier bursts or hypervariable null genes at `df = 2–3`, per-gene `p < 0.05` can reach 13–29% (0 BH false discoveries); very low-count bulk nulls are conservative (~1.3% at `p < 0.05`).
- **Multi-df contrasts (`q > 1`) & high dispersion (`phi >= 1`):** Stage B contrast-space refinement runs for scalar (`q = 1`) contrasts only; the expected-deviance quadrature switch at `mu_e = 25` exhibits a modest jump for `phi >= 2`, and the NumPy fallback can differ from C++ by up to `3e-5` in `p` in continuous mode.
- **Very high donor counts (`D > 500`) in continuous paired smooth modes:** While the block-Schur paired Firth solver is linear in `D`, the Pairwise-Hodge alignment around each smooth mode scales as `O(D * G)` and takes several minutes at `D = 4,000`.
- **Extreme global hypertranscription (>50% of genes shifting uniformly):** Without spike-ins, no purely compositional method can distinguish a >50% uniform global shift from library scaling; gauge covariance widens standard errors conservatively when the null core shrinks.

---

## Citation

If you use Isocline in your work, please cite `CITATION.cff`:

```bibtex
@software{tarashansky2026isocline,
  author  = {Tarashansky, Alexander},
  title   = {Isocline: Zero-Tuning Donor-Aware Continuous Single-Cell and Bulk Differential Expression},
  year    = {2026},
  version = {0.1.1},
  license = {MIT},
  url     = {https://github.com/openevidence/isocline}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
