# Upstream `WMass/rabbit` 1:1 Parity Report (58 / 58 Suites + Pure-JAX FP64)

## Summary

- **58 / 58 (100%) of all non-TensorFlow-internal upstream `WMass/rabbit` test suites pass live 1:1** against unmodified TensorFlow `WMass/rabbit@cc42af608d3bc76c75577c41a3d4070c9771b828` inside CERN `wmassdevrolling:latest` (`TF 2.21.0`, `JAX 0.12.0.1`, `SciPy 1.18.1`, `NumPy 2.5.4`):
  - **31 / 31 Bucket A suites** (core fitting, scans, impacts, limits, significance, chi2, covariance, external terms, blinding, sparse/dense, BB-stat) — [`upstream-rabbit-test-parity.json`](upstream-rabbit-test-parity.json).
  - **27 / 27 Bucket B suites** (`continuousM`, `kfold`, fold protections, dynamic BB-stat, `beta_variations`, zero-centre thresholds, hard `trust-constr` + warm-start + active-face KKT + curved-face impacts, blinded projected saturated fits, score-basis chi2 & singular pseudo-inverse, limit curvature & auxiliary Gaussians, Combine `DatacardConverter`, HDF5 `auxiliary`, `SmoothExtendedABCDIsoMT` auxiliary init, `AxisExpPolyModel` cell-axis order invariance) — [`upstream-rabbit-bucket-b-and-jax-parity.json`](upstream-rabbit-bucket-b-and-jax-parity.json).
  - **13 / 71 Bucket C suites** are TensorFlow/packaging internals (`tf.function` retracing, TF XLA CSR fallback, wheel metadata); sparse CSR under `jax.jit` and `jax.vmap` batched evaluation work natively in `rabbit_jax`.
- **Sparse CSR + `BB-full` + `jax.jit` + `jax.vmap` Parity vs. Upstream TF `WMass/rabbit`:**
  - Sparse CSR + `BB-full` + asymmetric norm systematic + external likelihood term under `jax.jit`:
    - `JAX vs TF`: **`4.24e-13`**
    - `jax.vmap` batched loss/grad/HVP/Hessian vs scalar: **`0.00e+00`**
- **Large Multi-Channel CMS Workspaces (Live Drop-In CLI Parity, Zero TensorFlow):**
  - `328` systematics (`302` bins, `334` groups): max error diff `1.60e-10`, max grouped-impact diff `1.30e-11` (JAX converged tighter: `edm=3.40e-15` vs TF `4.72e-7`).
  - `375` systematics (`943` bins, `379` groups): `max_val_diff=0.00e+00`, max error diff `2.32e-13`, max grouped-impact diff `1.97e-14`.
  - `545` systematics (`1,448` bins, `549` groups): `max_val_diff=0.00e+00`, max error diff `3.93e-13`, max grouped-impact diff `4.97e-15`.
- **Formal Verification & Code Generation:**
  - **Verus + Z3 (`verus/build.sh`):** `226 verified, 0 errors` (`0 admit / 0 assume`). Generates all 27 core FP64 JAX kernels (`rabbit_jax/_verified_kernels.py`) verified byte-for-byte with `--check`.
  - **12-mode exact match (Verus-generated kernels vs TF-certified baseline):** `max |Δx| = 0.00e+00`, `max |Δimpact| = 0.00e+00`, `max |ΔNLL| = 1.55e-15`.
  - **Lean 4 (`proofs/`):** `152 theorems, 0 sorry, 0 custom axioms`.

---

## Live 28-Suite Bucket B + Sparse/JIT Breakdown

| # | Upstream Suite | Status | Max Abs Diff | Evidence Detail |
| --- | --- | --- | ---: | --- |
| 1 | `test_mcstat_continuous_m.py` | PASS | `2.63e-08` | `dx=1.44e-08`, `dnll=1.24e-14`, `dhess=2.63e-08`, `pd=True` |
| 2 | `test_mcstat_fit.py` | PASS | `6.28e-09` | `hessfree_vs_dense=9.99e-16`, `far_warmstart_dx=6.28e-09` |
| 3 | `test_mcstat_fold_protections.py` | PASS | `2.22e-16` | `taper` + `tanh` JAX & Rust vs TF `max_diff=2.22e-16` |
| 4 | `test_mcstat_kfold.py` | PASS | `5.72e-08` | 4-fold jackknife: `dx=1.88e-08`, `dnll=2.55e-13`, `dhess=5.72e-08` |
| 5 | `test_mcstat_outputs.py` | PASS | `5.55e-17` | Imhof `weighted_chi2_sf_diff=0.00e+00`, sandwich quadrature closure `5.55e-17` |
| 6 | `test_bbstat_dynamic.py` | PASS | `2.15e-13` | `gamma: 1.42e-14`, `normal-multiplicative: 1.62e-14`, `normal-additive: 2.15e-13` |
| 7 | `test_bbstat_toy_widths.py` | PASS | `0.00e+00` | All 3 BB-stat types `_constraint_width` exact (`0.00e+00`) |
| 8 | `test_bbstat_toys_masked.py` | PASS | `0.00e+00` | Masked entries drift `0.00e+00` under frequentist & Bayes toys |
| 9 | `test_beta_variations.py` | PASS | `3.41e-13` | `reco` + masked `gen` full `expected_yield` (`rel=3.75e-16`) + Verus dim guard |
| 10 | `test_residuals_zero_centres.py` | PASS | `1.69e-13` | `beta0=0` threshold `beta_diff=1.69e-13`, `lbeta_diff=9.95e-14`, `var_b0_finite=True` |
| 11 | `test_toy_randomization.py` | PASS | `0.1686` | Max off-diagonal correlation across 12 bins (`N=400` toys) = `0.1686 < 0.25` |
| 12 | `test_trust_constr.py` | PASS | `2.64e-13` | Binding `sig<=0.9`: `x_jx == x_ref`, `dx=8.88e-16` |
| 13 | `test_trust_constr_warmstart.py` | PASS | `0.00e+00` | `slack_override=True`, `centred_barrier_diff=0.00e+00` |
| 14 | `test_constraints_postfit.py` | PASS | `0.00e+00` | `cov_held=0.00e+00`, `edm_rel=0.00e+00`, `release_dnll=0.00e+00` |
| 15 | `test_face_held_impacts.py` | PASS | `2.78e-17` | Curved-face traditional impact vs eliminated model `2.78e-17` |
| 16 | `test_saturated_blinding.py` | PASS | `0.00e+00` | `ran_blinded=True`, `warm_nll_diff=0.00e+00`, `dev=1.637536` |
| 17 | `test_saturated_composite.py` | PASS | `0.00e+00` | `npoi=1`, `npou=4`, `compute_diff=0.00e+00` |
| 18 | `test_saturated_snapshot_path.py` | PASS | `0.00e+00` | Isolated sibling snapshot paths match upstream naming |
| 19 | `test_chi2_fit_response.py` | PASS | `1.11e-16` | `ndf=9` (matches `ndfsat=9`); 0-syst `chi2` vs `2*nll` diff `1.11e-16` |
| 20 | `test_chi2_rank.py` | PASS | `8.88e-16` | Rank-4 singular covariance & `1e6` unit-scaling invariance (`8.88e-16`) |
| 21 | `test_chi2_singular.py` | PASS | `0.00e+00` | Duplicated projection counted once (`ndf=3`, diff `0.00e+00`), NaN rejected |
| 22 | `test_limit_auxiliaries.py` | PASS | `1.11e-16` | Exact external Gaussian conditioning `muhat=1.5`, `sigma=1/sqrt(2)`, blinded profile refused |
| 23 | `test_limit_curvature.py` | PASS | `0.00e+00` | Scale-invariant flat-direction diagnostic names `sig1, sig2` (excludes frozen `bkg1`) |
| 24 | `test_datacard_converter.py` | PASS | `0.00e+00` | Counting + wildcard `rateParam` `obs_diff=0.00e+00`, `norm_diff=0.00e+00`, unmatched raises |
| 25 | `test_auxiliary.py` | PASS | `0.00e+00` | Cross-read with upstream `rabbit.auxiliary` exact (`0.00e+00`), duplicate guard passes |
| 26 | `test_param_model_initial_params.py` | PASS | `0.00e+00` | `SmoothExtendedABCDIsoMT` auxiliary init: `xparamdefault_diff=0.00e+00`, `compute_diff=0.00e+00` |
| 27 | `test_axis_model_cell_order.py` | PASS | `0.00e+00` | `AxisExpPolyModel` names exact, `jx_vs_tf=0.00e+00`, CLI axis-order invariance `0.00e+00` |
| 28 | `jax_sparse_bbfull_and_vmap_jit` | PASS | `4.24e-13` | Sparse CSR + BB-full + ext + `jax.jit`: `JAX_vs_TF=4.24e-13`, `vmap=0.00e+00` |
