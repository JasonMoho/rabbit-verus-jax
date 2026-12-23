[← Back to Verification Summary](README.md)

# Unverified Glue Files (Python / C++)

> Files outside Rust/Verus proofs. Checked by unit tests, differential parity tests, and downstream physics jobs.

<details>
<summary><strong>Core glue (C++ bridges, binary caches, runtime solvers)</strong> — 5 files</summary>

- `rabbit/constraints/constraints.py`
- `rabbit/fitter.py`
- `rabbit_jax/_verus_native.py`
- `rabbit_jax/constraints.py`
- `rabbit_jax/fitter.py`

</details>

<details>
<summary><strong>Wrappers & CLI (Python scripts, plotting, entrypoints)</strong> — 55 files</summary>

- `bin/rabbit_fit.py`
- `bin/rabbit_text2hdf5.py`
- `rabbit/__init__.py`
- `rabbit/asymptotic_limits.py`
- `rabbit/auxiliary.py`
- `rabbit/bbstat/__init__.py`
- `rabbit/bbstat/bbstat.py`
- `rabbit/blinding.py`
- `rabbit/chi2.py`
- `rabbit/common.py`
- `rabbit/constraints/__init__.py`
- `rabbit/constraints/helpers.py`
- `rabbit/constraints/postfit.py`
- `rabbit/constraints/scipy_adapter.py`
- `rabbit/constraints/warm_start.py`
- `rabbit/datacard_converter.py`
- `rabbit/debugdata.py`
- `rabbit/inputdata.py`
- `rabbit/io_tools.py`
- `rabbit/mappings/__init__.py`
- `rabbit/mappings/mapping.py`
- `rabbit/param_models/__init__.py`
- `rabbit/param_models/helpers.py`
- `rabbit/param_models/param_model.py`
- `rabbit/parsing.py`
- `rabbit/regularization/__init__.py`
- `rabbit/regularization/regularizer.py`
- `rabbit/snapshot.py`
- `rabbit/tensorwriter.py`
- `rabbit_jax/__init__.py`
- `rabbit_jax/_verified_dispatch.py`
- `rabbit_jax/_verified_kernels.py`
- `rabbit_jax/bbstat.py`
- `rabbit_jax/diagnostics.py`
- `rabbit_jax/hybrid_logk.py`
- `rabbit_jax/io_and_aux.py`
- `rabbit_jax/mcstat.py`
- `rabbit_jax/param_models.py`
- `tools/hepqual/__init__.py`
- `tools/hepqual/__main__.py`
- `tools/hepqual/adapters/__init__.py`
- `tools/hepqual/adapters/rabbit.py`
- `tools/hepqual/bench.py`
- `tools/hepqual/cli.py`
- `tools/hepqual/compare.py`
- `tools/hepqual/contracts.py`
- `tools/hepqual/fuzz.py`
- `tools/hepqual/guards.py`
- `tools/hepqual/hardware.py`
- `tools/hepqual/numerics.py`
- `tools/hepqual/paths.py`
- `tools/hepqual/perf.py`
- `tools/hepqual/receipts.py`
- `tools/ir_ad_fuzzer.py`
- `tools/verus_audit.py`

</details>
