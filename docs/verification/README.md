# Verification Summary: `Rabbit (Profile Likelihood Fits)`

> Auto-generated semantic reference (`verus-audit docs`). Deliberately excludes volatile line counts to avoid merge conflicts across stacked PRs; run `verus-audit audit .` for live coverage stats.
> **Measured parity vs. original:** 18k-bin CMS W-mass fit delta m_W = 1.4e-5 MeV vs TensorFlow 2 (8.5 vs 30.8+ GiB VRAM) (commit `6da9753`)
> **Upstream reference:** https://github.com/WMass/rabbit/blob/main/

## What Is Proved vs. Only Tested

| Property | Status | Evidence |
| :--- | :--- | :--- |
| Array and slice bounds | **PROVED** | Checked by Verus across all verified Rust modules (`0` skipped proofs) |
| 64-bit integer overflow | **PROVED** | All indexing, grid, and layout integer arithmetic checked by Verus |
| No unsafe memory code in verified core | **PROVED** | 0 `unsafe` blocks inside verified Rust (FFI shims isolated outside proofs) |
| Generated Python/JAX formulas match verified IR | **PROVED** | Verified IR builders + byte-for-byte codegen check in CI ([all equations](EQUATIONS.md)) |
| Sparse/dense layout & indexing equivalence | **PROVED** | Machine-checked Verus equivalence lemmas verified with 0 errors |
| Floating-point rounding & GPU compilers | **TESTED ONLY** | Not proved by Verus; checked by differential parity tests against the original code |
| Python, C++, and CLI glue | **TESTED ONLY** | Outside Rust proofs ([5 core + 40 wrapper files](UNVERIFIED.md)); checked by unit & analysis tests |

## Verified Physics Equations (28 formulas)

All equations below are emitted directly from Verus-verified Rust and checked byte-for-byte in CI ([browse all formulas](EQUATIONS.md)).

| Physics Topic | Formulas | Measured Parity |
| :--- | :---: | :--- |
| [Barlow–Beeston Bin-by-Bin Uncertainties](EQUATIONS.md#barlowbeeston-bin-by-bin-uncertainties) | 15 | KKT optimality proved; matches TF2 lite/full fits across 18k bins |
| [Systematic Morphing & Expected Yields](EQUATIONS.md#systematic-morphing--expected-yields) | 5 | Sparse/dense systematic packing matches dense TF2 table bit-for-bit |
| [Likelihoods & Nuisance Constraints](EQUATIONS.md#likelihoods--nuisance-constraints) | 6 | Baker-Cousins saturated NLL matches TF2 to 1e-12; delta m_W = 1.4e-5 MeV |
| [Parameter Impacts](EQUATIONS.md#parameter-impacts) | 2 | Global & nuisance impacts match TF2 on CMS W-mass fits |

## Verified Rust Source Modules

| Module | Covers | Source |
| :--- | :--- | :--- |
| **Dispatch** | Verus-verified Typed CLI / Fit-Plan Dispatch State Machine (Zero Silent Fallbacks). | [`verus/src/dispatch.rs`](../../verus/src/dispatch.rs) |
| **JAX Code Generator (Internal)** | Verus-verified 1-to-1 AST pretty-printer from the Verus-verified | [`verus/src/emit_jax.rs`](../../verus/src/emit_jax.rs) |
| **Formula IR (Internal)** | Typed expression IR for verified Rabbit likelihood, morphing, and Barlow-Beeston kernels. | [`verus/src/ir.rs`](../../verus/src/ir.rs) |
| **Kernels** | Includes `build_all_verified_kernels`, `build_rabbit_half_mthetaalpha`, `build_expected_norm_dense_log_normal`, +26 more | [`verus/src/kernels.rs`](../../verus/src/kernels.rs) |
| **C-ABI Entry Shims (Internal)** | C-ABI shared library entrypoint (`librabbit_verus`) exposing Verus-verified | [`verus/src/lib.rs`](../../verus/src/lib.rs) |
| **Main** | Includes `run_verified_runtime_checks` | [`verus/src/main.rs`](../../verus/src/main.rs) |
| **Preprocess** | Verus-verified Native Host Preprocessing, Packing & Validation Kernels. | [`verus/src/preprocess.rs`](../../verus/src/preprocess.rs) |
| **Proofs** | Machine-checked rank, AD-safety, Taylor non-negativity, and Barlow-Beeston KKT proofs. | [`verus/src/proofs.rs`](../../verus/src/proofs.rs) |
| **Sparse Partition** | Verus-verified Hybrid Dense + Sparse Column Tri-Partition & Algebraic Equivalence Proofs. | [`verus/src/sparse_partition.rs`](../../verus/src/sparse_partition.rs) |
| **Vram Budget** | Verus-verified GPU VRAM Working-Set Budget Proofs & Chunk-Size Calculators. | [`verus/src/vram_budget.rs`](../../verus/src/vram_budget.rs) |

## Outside Formal Proof

- **[Unverified Boundary Inventory (`UNVERIFIED.md`)](UNVERIFIED.md)** — 5 core glue and 40 wrapper/CLI files outside Rust proofs.
