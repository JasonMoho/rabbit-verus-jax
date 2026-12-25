[← Back to Verification Summary](../README.md)

# Parameter Impacts — `Rabbit (Profile Likelihood Fits)`

> **3 Verus-emitted formulas** (`_verified_kernels.py`). Verus proves structural IR well-formedness and byte-checked code generation; physics correctness and gradients are verified numerically by `hepqual`.
> **Recorded parity note:** Global & nuisance impacts match TF2 on CMS W-mass fits (topic-level snapshot, commit `6da9753`)

**Symbols:** $w_{c,s}$: Subset constraint weights · $w_c$: Constraint weight (inverse prior variance)

## `global_impacts_x0`

$$
\begin{aligned}
t_{1} &= \max\!\left(w_{c,s}, 0\right) \\
f(\mathrm{cov}_{\mathrm{t\_systs}}, w_{c,s}) &= \mathrm{cov}_{\mathrm{t\_systs}} \cdot \sqrt{t_{1}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_global_impacts_x0`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `global_impacts_data_stat_rem`

$$
\begin{aligned}
t_{1} &= \max\!\left(\sigma_{\mathrm{tot}}^2 - \sum \left(\mathrm{cov}_{\mathrm{t}}^2 \cdot w_c\right) - \sigma_{\mathrm{BB}}^2, 0\right) \\
f(\sigma_{\mathrm{tot}}^2, \mathrm{cov}_{\mathrm{t}}, w_c, \sigma_{\mathrm{BB}}^2) &= \sqrt{t_{1}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 4 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_global_impacts_data_stat_rem`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `global_impacts_bb_var`
*`sum_last(dx_db0^2 * var_b0)`.*

$$
f(dx_{\mathrm{db0}}, \mathrm{var}_{\mathrm{b0}}) = \sum \left(dx_{\mathrm{db0}}^2 \cdot \mathrm{var}_{\mathrm{b0}}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_global_impacts_bb_var`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`
