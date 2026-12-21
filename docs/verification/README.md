# Verification Summary: `Rabbit (Profile Likelihood Fits)`

> Generated automatically from source code (`verus-audit docs`). Nothing here is hand-maintained.
> **Measured parity vs. original:** 18k-bin CMS W-mass fit delta m_W = 1.4e-5 MeV vs TensorFlow 2 (8.5 vs 30.8+ GiB VRAM) (commit `6da9753`)
> **Upstream reference:** https://github.com/WMass/rabbit/blob/main/

## What Is Proved vs. Only Tested

| Property | Status | Evidence |
| :--- | :--- | :--- |
| Array and slice bounds | **PROVED** | 5,024 of 5,257 Rust lines (95.6%) verified; 0 skipped proofs |
| 64-bit integer overflow | **PROVED** | All indexing and layout integer math checked by Verus (95 public functions) |
| No unsafe memory code in verified core | **PROVED** | 0 unsafe blocks in verified Rust (14 in thin C wrappers) |
| Generated Python/JAX formulas match verified code | **PROVED** | Verified code generator + byte-for-byte build check (see `verus-audit equations`) |
| Sparse/dense layout equivalence | **PROVED** | 38 machine-checked helper proofs verified with 0 errors |
| Floating-point rounding & GPU compilers | **TESTED ONLY** | Not proved by Verus; checked by differential tests against the original code |
| Python, C++, and CLI glue | **TESTED ONLY** | 6,097 core + 14,396 wrapper lines outside Rust proofs; checked by unit & analysis tests |

**Summary:** `5,024 / 5,257` Rust lines verified (95.6%) · `1,309` specification lines (**75.1%** proof/implementation code hidden).

## Verified Physics Formulas (28 formulas)

> **Build byte-check:** PASS (`emit_rabbit_jax --check` matched `_verified_kernels.py` byte-for-byte) · [Browse all topics](equations/README.md)

| Physics Topic | Formulas | Measured Parity |
| :--- | :---: | :--- |
| [Barlow–Beeston Bin-by-Bin Uncertainties](equations/barlow_beeston_bin_by_bin_uncertainties.md) | 15 | KKT optimality proved; matches TF2 lite/full fits across 18k bins |
| [Systematic Morphing & Expected Yields](equations/systematic_morphing_expected_yields.md) | 5 | Sparse/dense systematic packing matches dense TF2 table bit-for-bit |
| [Likelihoods & Nuisance Constraints](equations/likelihoods_nuisance_constraints.md) | 5 | Baker-Cousins saturated NLL matches TF2 to 1e-12; delta m_W = 1.4e-5 MeV |
| [Parameter Impacts](equations/parameter_impacts.md) | 2 | Global & nuisance impacts match TF2 on CMS W-mass fits |
| [Other Verified Formulas](equations/other_verified_formulas.md) | 1 | Covered by suite |

## Verified Subsystems

| Subsystem | What It Covers | Verified | Functions |
| :--- | :--- | :---: | :---: |
| [Preprocess](modules/preprocess.md) | Verus-verified Native Host Preprocessing, Packing & Validation Kernels. | 99.9% | 13 |
| [Sparse Partition](modules/sparse_partition.md) | Verus-verified Hybrid Dense + Sparse Column Tri-Partition & Algebraic Equivalence Proofs. | 99.7% | 3 |
| [Vram Budget](modules/vram_budget.md) | Verus-verified GPU VRAM Working-Set Budget Proofs & Chunk-Size Calculators. | 99.6% | 7 |

## Maintainer Reference

- **[Maintainer Internals & Proof Modules](internals.md)** — 7 internal Rust/proof file(s) & build details
- **[Unverified Glue Files (Python / C++)](unverified_glue.md)** — 6,097 core + 14,396 wrapper lines outside Rust proofs
