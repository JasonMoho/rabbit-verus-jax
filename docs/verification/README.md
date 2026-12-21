# Verification Summary: `Rabbit (Profile Likelihood Fits)`

> Auto-generated from live source (`verus-audit docs`). Checked for drift in CI.
> **Measured parity vs. original:** 18k-bin CMS W-mass fit delta m_W = 1.4e-5 MeV vs TensorFlow 2 (8.5 vs 30.8+ GiB VRAM) (commit `6da9753`)
> **Upstream reference:** https://github.com/WMass/rabbit/blob/main/

## What Is Proved vs. Only Tested

| Property | Status | Evidence |
| :--- | :--- | :--- |
| Array and slice bounds | **PROVED** | 4,985 of 5,218 Rust lines (95.5%) verified; 0 skipped proofs |
| 64-bit integer overflow | **PROVED** | All indexing and layout integer math checked by Verus (94 public functions) |
| No unsafe memory code in verified core | **PROVED** | 0 unsafe blocks in verified Rust (14 in thin C wrappers) |
| Generated Python/JAX formulas match verified code | **PROVED** | Verified code generator + byte-for-byte build check (see `verus-audit equations`) |
| Sparse/dense layout equivalence | **PROVED** | 38 machine-checked helper proofs verified with 0 errors |
| Floating-point rounding & GPU compilers | **TESTED ONLY** | Not proved by Verus; checked by differential tests against the original code |
| Python, C++, and CLI glue | **TESTED ONLY** | 6,097 core + 14,518 wrapper lines outside Rust proofs; checked by unit & analysis tests |

**Verified Rust:** `4,985 / 5,218` lines (95.5%) · `0` skipped proofs · `1,302` public specification lines (75.0% proof/implementation code hidden).

## Verified Physics Equations (27 formulas)

All equations below are emitted directly from Verus-verified Rust and checked byte-for-byte in CI ([browse all formulas](EQUATIONS.md)).

| Physics Topic | Formulas | Measured Parity |
| :--- | :---: | :--- |
| [Barlow–Beeston Bin-by-Bin Uncertainties](EQUATIONS.md#barlowbeeston-bin-by-bin-uncertainties) | 15 | KKT optimality proved; matches TF2 lite/full fits across 18k bins |
| [Systematic Morphing & Expected Yields](EQUATIONS.md#systematic-morphing--expected-yields) | 5 | Sparse/dense systematic packing matches dense TF2 table bit-for-bit |
| [Likelihoods & Nuisance Constraints](EQUATIONS.md#likelihoods--nuisance-constraints) | 5 | Baker-Cousins saturated NLL matches TF2 to 1e-12; delta m_W = 1.4e-5 MeV |
| [Parameter Impacts](EQUATIONS.md#parameter-impacts) | 2 | Global & nuisance impacts match TF2 on CMS W-mass fits |

## Verified Rust Source Modules

| Module | Covers | Verified | Source |
| :--- | :--- | :---: | :--- |
| **Dispatch** | Verus-verified Typed CLI / Fit-Plan Dispatch State Machine (Zero Silent Fallbacks). | 99.6% | [`verus/src/dispatch.rs`](../../verus/src/dispatch.rs) |
| **JAX Code Generator (Internal)** | Verus-verified 1-to-1 AST pretty-printer from the Verus-verified | 99.3% | [`verus/src/emit_jax.rs`](../../verus/src/emit_jax.rs) |
| **Formula IR (Internal)** | Typed expression IR for verified Rabbit likelihood, morphing, and Barlow-Beeston kernels. | 99.9% | [`verus/src/ir.rs`](../../verus/src/ir.rs) |
| **Kernels** | Includes `build_all_verified_kernels`, `build_rabbit_half_mthetaalpha`, `build_expected_norm_dense_log_normal`, +25 more | 99.7% | [`verus/src/kernels.rs`](../../verus/src/kernels.rs) |
| **C-ABI Entry Shims (Internal)** | C-ABI shared library entrypoint (`librabbit_verus`) exposing Verus-verified | 0.0% | [`verus/src/lib.rs`](../../verus/src/lib.rs) |
| **Main** | Includes `run_verified_runtime_checks` | 68.5% | [`verus/src/main.rs`](../../verus/src/main.rs) |
| **Preprocess** | Verus-verified Native Host Preprocessing, Packing & Validation Kernels. | 99.9% | [`verus/src/preprocess.rs`](../../verus/src/preprocess.rs) |
| **Proofs** | Machine-checked rank, AD-safety, Taylor non-negativity, and Barlow-Beeston KKT proofs. | 99.8% | [`verus/src/proofs.rs`](../../verus/src/proofs.rs) |
| **Sparse Partition** | Verus-verified Hybrid Dense + Sparse Column Tri-Partition & Algebraic Equivalence Proofs. | 99.7% | [`verus/src/sparse_partition.rs`](../../verus/src/sparse_partition.rs) |
| **Vram Budget** | Verus-verified GPU VRAM Working-Set Budget Proofs & Chunk-Size Calculators. | 99.6% | [`verus/src/vram_budget.rs`](../../verus/src/vram_budget.rs) |

## Outside Formal Proof

- **[Unverified Boundary Inventory (`UNVERIFIED.md`)](UNVERIFIED.md)** — 6,097 core + 14,518 wrapper lines of Python/C++ outside Rust proofs.
