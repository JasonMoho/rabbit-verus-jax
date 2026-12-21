[← Back to Verification Summary](README.md)

# Maintainer Internals: `Rabbit (Profile-Likelihood Fitter)`

> Internal Rust modules, proof libraries, C-ABI shims, and unverified Python/C++ glue.

- **[Unverified Glue Files (`unverified_glue.md`)](unverified_glue.md)** — 6,097 core + 14,380 wrapper lines outside Rust proofs

## Internal Rust & Proof Modules

| Module | Contents | Verified | Public Entry Points |
| :--- | :--- | :---: | :---: |
| [`dispatch.rs`](modules/dispatch.md) | Verus-verified Typed CLI / Fit-Plan Dispatch State Machine (Zero Silent Fallbacks). | 99.6% | 2 |
| [`emit_jax.rs`](modules/emit_jax.md) | Verus-verified 1-to-1 AST pretty-printer from the Verus-verified | 99.3% | 2 |
| [`ir.rs`](modules/ir.md) | Typed expression IR for verified Rabbit likelihood, morphing, and Barlow-Beeston kernels. | 99.9% | 3 |
| [`kernels.rs`](modules/kernels.md) | Includes `build_all_verified_kernels`, `build_rabbit_half_mthetaalpha`, `build_expected_norm_dense_log_normal`, +25 more | 99.7% | 1 |
| [`lib.rs`](modules/lib.md) | C-ABI shared library entrypoint (`librabbit_verus`) exposing Verus-verified | 0.0% | 0 |
| [`main.rs`](modules/main.md) | Includes `run_verified_runtime_checks` | 68.5% | 1 |
| [`proofs.rs`](modules/proofs.md) | Machine-checked rank, AD-safety, Taylor non-negativity, and Barlow-Beeston KKT proofs. | 99.8% | 0 |
