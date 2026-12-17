# Changelog

All notable changes to Isocline (`isocline`).

## v0.2.1 — 2026-12-17

- **Rare-island leaves with a symmetric Ashman's D guard** (#2, @birnayt): `min_leaf_cells = max(2*(p+1), 2*D)` is separated from `min_split_cells = max(2*(p+1), 10*D, N//200)` under an Ashman's D ≥ 6.0 disjoint-mode gate, with mutual-nearest-neighbor rejoin when D < 6.0.
  - Rare-1% 56-cell recall over 5 seeds rises from 0.0% to 94.0% (40/40 intact pure leaves).
  - Two-disjoint 48-cell pure-DA nulls stay at 0/80 BH false positives (0/16,000 genes); paired 96-cell island splits are fixed (52/52, 0/52 false positives); streaming 480k / 1.2M runs are unchanged (21 s / 47 s).
- **Null calibration and plug-in variance** (#3, @birnayt): the `psi_cell` clip rises from 20.0 to 500.0, `build_standardized_atom` propagates the exact plug-in `phi_cell_dg`, and paired `tau2_e` uses [0.10, 0.90] Winsorization. Kang control split 0 false discoveries fall from 11 (v0.2.0) to 2 (2.98% FPR), and Haber 2017 rises to 397 / 52 (from 373).
- **Docs:** clarified rejoin wording (any two mutually nearest leaves below `min_split_cells` with Ashman's D < 6.0, and 6σ equal-variance separation).

## v0.2.0 — 2026-12-17

- Row-chunked streaming accumulator and 3-pass exact within-donor PCA: 50M-cell RAM falls from 8.4 TB to 5.43 GB, and 10M-cell end-to-end `de()` runs in 5.02 GB, with backed `.h5ad`, Zarr and Dask input.
- Two-GEMM back-transform (91 min → 8.3 s, 658x faster) and O(G · D) gauge variance (20 min → 2.4 s, 500x faster).
- `block=` Schur paired and random-intercept designs (500 pairs in 1.0 GB / 59 s), general linear contrasts `L @ beta = 0`, `TREAT`, per-gene offsets and observation weights.
- Exact continuous NB deviance moments (< 0.05% error across 325 regimes) and a log-stride expander donor graph.
- Uncapped strata and rank lift rare-1% recall from 0% to 85% and bring unintegrated Myocarditis and UC null FPR below 5%.
- Precompiled C++17 + OpenMP wheels.

## v0.1.1 — 2026-12-16

- A monotone quantile-matched EB prior-df estimator removes the small-df paired-bulk cliff (airway `d0_global` 10,000 → 5.66; all 8/8 qPCR genes in the top 223, `ZBTB16` from #2,613 to #1; 0 monotonicity inversions across 192 stress configurations).
- Removes count-mutating OLS debiasing and defaults `basis='auto'` to condition-orthogonal within-donor PCA (10/10 Reyfman IPF markers keep their sign at 2.1x speed; 10M × 2k cells in 39.9 s on CPU, 41.4 s on H100).

## v0.1.0 — 2026-12-16

- First release: donor-aware continuous single-cell and bulk DE (C++20/OpenMP, optional CUDA).
- 98.3% opposing-gradient and 90.0% rare 1%-niche recall vs 0.0% for edgeR, limma and PyDESeq2; 1.0–7.7% blind donor-shuffled FPR across 1.04M clinical cells vs MAST 42–82% and edgeR 27.1% on Myocarditis; compositional storm bias +0.029; 10M cells (400M nonzeros) in 79 s.
