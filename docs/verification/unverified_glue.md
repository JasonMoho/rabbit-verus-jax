[← Back to Verification Summary](README.md)

# Unverified Glue Files (Python / C++)

> Files outside Rust/Verus proofs. Checked by unit tests, differential parity tests, and downstream physics jobs.

<details>
<summary><strong>Core glue (C++ bridges, binary caches, runtime solvers)</strong> — 5 files (6,097 lines)</summary>

| File | Lines |
| :--- | :---: |
| `rabbit_jax/fitter.py` | 4,131 |
| `rabbit_jax/constraints.py` | 1,712 |
| `rabbit_jax/_verus_native.py` | 230 |
| `rabbit/constraints/constraints.py` | 17 |
| `rabbit/fitter.py` | 7 |

</details>

<details>
<summary><strong>Wrappers & CLI (Python scripts, plotting, entrypoints)</strong> — 40 files (14,346 lines)</summary>

| File | Lines |
| :--- | :---: |
| `tools/verus_audit.py` | 3,065 |
| `rabbit_jax/param_models.py` | 2,377 |
| `rabbit_jax/io_and_aux.py` | 2,260 |
| `rabbit_jax/mcstat.py` | 1,307 |
| `rabbit_jax/diagnostics.py` | 1,002 |
| `rabbit_jax/bbstat.py` | 970 |
| `bin/rabbit_fit.py` | 642 |
| `rabbit/io_tools.py` | 479 |
| `rabbit_jax/_verified_kernels.py` | 468 |
| `rabbit/parsing.py` | 277 |
| `rabbit_jax/_verified_dispatch.py` | 271 |
| `tools/ir_ad_fuzzer.py` | 271 |
| `rabbit_jax/hybrid_logk.py` | 259 |
| `rabbit_jax/__init__.py` | 216 |
| `bin/rabbit_text2hdf5.py` | 70 |
| `rabbit/param_models/__init__.py` | 48 |
| `rabbit/constraints/helpers.py` | 45 |
| `rabbit/param_models/param_model.py` | 45 |
| `rabbit/datacard_converter.py` | 35 |
| `rabbit/debugdata.py` | 22 |
| `rabbit/constraints/postfit.py` | 19 |
| `rabbit/__init__.py` | 17 |
| `rabbit/auxiliary.py` | 17 |
| `rabbit/bbstat/bbstat.py` | 17 |
| `rabbit/constraints/warm_start.py` | 17 |
| `rabbit/bbstat/__init__.py` | 15 |
| `rabbit/chi2.py` | 15 |
| `rabbit/mappings/mapping.py` | 15 |
| `rabbit/regularization/regularizer.py` | 14 |
| `rabbit/asymptotic_limits.py` | 13 |
| `rabbit/constraints/__init__.py` | 11 |
| `rabbit/blinding.py` | 9 |
| `rabbit/common.py` | 5 |
| `rabbit/constraints/scipy_adapter.py` | 5 |
| `rabbit/inputdata.py` | 5 |
| `rabbit/param_models/helpers.py` | 5 |
| `rabbit/snapshot.py` | 5 |
| `rabbit/tensorwriter.py` | 5 |
| `rabbit/mappings/__init__.py` | 4 |
| `rabbit/regularization/__init__.py` | 4 |

</details>
