# rabbit-verus-jax

A standalone, TensorFlow-free drop-in replacement for [`WMass/rabbit`](https://github.com/WMass/rabbit) built around **one** engine: **a Verus-verified array-expression IR that generates the FP64 JAX kernels the fitter executes.**

```
verus/src/{ir,proofs,kernels}.rs   ──▶  Verus + Z3 (226 verified, 0 errors)
                 │
                 ▼  (frozen 1-to-1 AST printer: verus/src/emit_jax.rs)
  rabbit_jax/_verified_kernels.py  ──▶  AUTO-GENERATED (CI-checked byte-for-byte)
                 │
                 ▼
  rabbit_jax/ + rabbit/ + bin/     ──▶  Single FP64 JAX engine (CPU/GPU, zero TF)
```

---

## Architecture

All core statistical formulas live in one verified source of truth:

1. **Verus proves the Rabbit math (`verus/src/`):** All 27 core statistical kernels — `RabbitHalf` $C^2$ hinge morphing, dense/sparse log-normal & normal template morphing, cancellation-free Baker–Cousins Poisson NLL, chi-square & covariance NLLs, Gaussian nuisance constraints, the NaN-free double-where quadratic solver, all 10 closed-form Barlow–Beeston profiles (`lite`/`full` × `gamma`/`normal-multiplicative`/`normal-additive` × `poisson`/`chisq`), Barlow–Beeston `lbeta` constraints, and global impacts — are constructed in a typed SSA IR verified in Verus (`226 verified, 0 errors`).
2. **A small, frozen emitter generates JAX (`verus/src/emit_jax.rs`):** A ~180-line pretty-printer with zero physics formulas prints each verified IR node 1-to-1 to FP64 JAX primitives (`rabbit_jax/_verified_kernels.py`).
3. **CI prevents drift (`--check`):** Running `bash verus/build.sh rabbit_jax/_verified_kernels.py --check` fails if `_verified_kernels.py` differs from the Verus-verified IR output by even one byte.
4. **JAX / XLA runs the fit:** JAX provides FP64 JIT compilation, exact forward-over-reverse Hessian-vector products (`jax.jvp(jax.grad(...))`), `jax.vmap` batching, and CPU/GPU execution with zero TensorFlow dependency.

---

## Quick Start

```bash
git clone https://github.com/JasonMoho/rabbit-verus-jax.git
cd rabbit-verus-jax
pip install -e .        # requires numpy, scipy, h5py, jax
# or: source setup.sh   # puts bin/ on PATH and repo root on PYTHONPATH
```

Run your existing `rabbit` commands or Python imports unchanged:

```bash
rabbit_text2hdf5.py datacard.txt -o out/
rabbit_fit.py out/datacard.hdf5 -t 0 -1 --doImpacts --globalImpacts --unblind -o out/
```

```python
from rabbit import fitter, inputdata, io_tools
from rabbit.param_models.helpers import load_model
```

`rabbit_fit.py` writes the standard `fitresults*.hdf5` layout consumable by upstream print/plot scripts and `rabbit.io_tools.get_fitresult`.

---

## External / Non-JAX Parameter Models & User Constraints

Custom `ParamModel`s and `Constraints` subclasses can be loaded directly from the CLI by dotted import path (`--paramModel mypkg.models.MyModel ...`, `--constraints mypkg.cons.MyConstraint ...`).

When wrapping an external or non-JAX forward model (e.g. a NumPy, C++, or external library evaluator) inside a `ParamModel`:

1. **Use `jax.pure_callback` under `@jax.custom_jvp` — not `@jax.custom_vjp`.** Trust-region solvers (`trust-krylov`, `trust-ncg`, `trust-constr`) compute Hessian-vector products via forward-over-reverse autodiff (`jax.jvp(jax.grad(...))`). JAX cannot differentiate forward-mode (`jvp`) through a `custom_vjp` rule.
2. **Set `vmap_method="sequential"` on `jax.pure_callback`** (or override `compute_batched`) so batched evaluations (`compute_batched` via `jax.vmap`) work without raising a `vmap` error.
3. **Keep the primal differentiable in `defjvp`:** call `val = ext_fn(p)` for the primal output and guard a first-order Jacobian callback with `jax.lax.stop_gradient(p)` (yielding exact gradients and Gauss-Newton HVPs; use a nested `custom_jvp` on the Jacobian if exact second-order external curvature is required).

```python
import jax
import jax.numpy as jnp

@jax.custom_jvp
def external_rates(p):
    out_spec = jax.ShapeDtypeStruct((nbins, nproc), jnp.float64)
    return jax.pure_callback(host_eval_rates, out_spec, p, vmap_method="sequential")

@external_rates.defjvp
def _external_rates_jvp(primals, tangents):
    (p,), (t,) = primals, tangents
    val = external_rates(p)
    jac_spec = jax.ShapeDtypeStruct((nbins, nproc, p.shape[0]), jnp.float64)
    jac = jax.pure_callback(
        host_eval_jac, jac_spec, jax.lax.stop_gradient(p), vmap_method="sequential"
    )
    return val, jnp.einsum("bpk,k->bp", jac, t)
```

For expensive external callbacks under constrained `trust-constr` fits, you can skip the final dense Hessian and post-fit covariance during minimization with `--noHessian --noEDM` (checking convergence directly from `minimizer_status` / `minimizer_result` in `fitresults.hdf5`), then run a second pass with `--externalPostfit <pass1.hdf5> --noFit` to compute post-fit uncertainties.

---

## Re-Verifying & Regenerating Kernels

You do **not** need Verus or Rust installed just to run fits (the verified `_verified_kernels.py` is committed and CI-checked). If you modify any kernel formula in `verus/src/`, re-verify and regenerate:

```bash
bash verus/build.sh                                      # verifies with Verus & regenerates _verified_kernels.py
bash verus/build.sh rabbit_jax/_verified_kernels.py --check  # checks byte-for-byte identity
```

To check the standalone Lean 4 real-analysis proofs (`152` theorems, `0 sorry`):

```bash
cd proofs && lake build
```

---

## What Is Proved vs. Trusted (TCB)

| Layer | Status | Scope |
| --- | --- | --- |
| `verus/src/{ir,proofs,kernels}.rs` | **Formally verified (Verus + Z3, `226 verified, 0 errors`)** | SSA well-scopedness, static rank/broadcast soundness, AD/NaN-safety guards (`ClippedExp`, `DoubleWhereSqrt`, `SafeLog`, `SafeLog1p`, `SafeDiv`), `RabbitHalf` $C^2$ continuity & antisymmetry, Baker–Cousins 5th-order Taylor sum-of-squares non-negativity, `solve_quad_eq` root & positivity, Barlow–Beeston KKT stationarity, Asimov fixed points, and Schur-complement identities across all 27 kernels. |
| `proofs/` | **Formally verified (Lean 4, `152` theorems, `0 sorry`)** | Continuous real-analysis theorems for the likelihood, morphing, and HVP mathematics. |
| `verus/src/emit_jax.rs` | **Trusted (TCB, ~180 lines)** | Pure 1-to-1 AST-to-JAX syntax pretty-printer containing zero physics formulas. |
| JAX / XLA, SciPy, NumPy, HDF5, CLI orchestration (`rabbit_jax/`, `rabbit/`, `bin/`) | **Trusted runtime & tested 1:1** | Array/autodiff execution, `scipy.optimize` (`trust-exact`/`trust-krylov`/`trust-constr`), HDF5 I/O, `ParamModel`s, MC-stat debiasing, blinding, scans, toys. |

---

## Parity & Verification Evidence

- **58 / 58 (100%)** non-TF-internal upstream `WMass/rabbit` test suites matched live against unmodified TensorFlow `WMass/rabbit@cc42af608d3bc76c75577c41a3d4070c9771b828` (see [`results/parity-report.md`](results/parity-report.md)).
- **12 / 12** dense & sparse likelihood/BB-stat modes verified against the TF reference baseline (`max |Δx| = 0.00e+00`, `max |Δimpact| = 0.00e+00`, `max |ΔNLL| = 1.55e-15`).
- **3 real multi-channel CMS workspaces** (`328`, `375`, `545` systematics): max fitted error difference `1.60e-10`–`3.93e-13`, max grouped-impact difference `1.30e-11`–`4.97e-15` across up to `549` groups, zero TensorFlow imported.
- **Not included:** Custom TensorFlow-internal subclasses (`tf.function` retracing hooks, `tf.SparseTensor` XLA fallbacks).

---

## CPU Performance vs. Upstream TensorFlow `WMass/rabbit`

Measured side-by-side on CPU (4 threads, Intel Xeon Silver 4216, identical HDF5 workspaces, `WMass/rabbit@cc42af6`):

| Benchmark | Upstream TF `rabbit` | `rabbit-verus-jax` | Speedup |
| --- | ---: | ---: | ---: |
| 328 systs (`302` bins), cold CLI + impacts | `55.77 s` | **`15.76 s`** | **`3.54×`** |
| 375 systs (`943` bins), cold CLI + impacts | `51.15 s` | **`14.13 s`** | **`3.62×`** |
| 545 systs (`1,448` bins), cold CLI + impacts | `55.81 s` | **`18.72 s`** | **`2.98×`** |
| 375 systs, cold init + first `minimize()` (no import) | `14.68 s` | **`3.57 s`** | **`4.11×`** |
| 375 systs, warm `minimize()` (scans / toys) | `2.89 s` | **`0.39 s`** | **`7.41×`** |

*(GPU and 5,000+ systematic workspaces have not been benchmarked head-to-head yet.)*

---

## License

Apache License 2.0 (see [`LICENSE`](LICENSE)), matching upstream `WMass/rabbit`.
