[← Back to Verification Summary](../README.md)

# Barlow–Beeston Bin-by-Bin Uncertainties — `Rabbit (Profile Likelihood Fits)`

> **49 Verus-emitted formulas** (`_verified_kernels.py`). Verus proves structural IR well-formedness and byte-checked code generation; physics correctness and gradients are verified numerically by `hepqual`.
> **Recorded parity note:** KKT optimality proved; matches TF2 lite/full fits across 18k bins (topic-level snapshot, commit `6da9753`)

**Symbols:** $k_{\mathrm{stat}}$: MC effective-event scale factor · $\beta_0$: Nominal bin-by-bin MC stat scale · $n_{\mathrm{obs}}$: Observed bin count · $\sigma_{\mathrm{obs}}^2$: Observed bin variance · $\beta$: Bin-by-bin MC stat scale factor · $n_{\mathrm{exp}}$: Expected bin yield

## `solve_quad_eq`

$$
\begin{aligned}
t_{1} &= \max\!\left(b^2 - 4 \cdot a \cdot c, 0\right) \\
f(a, b, c) &= \frac{\frac{1}{2} \cdot \left(-b + \sqrt{t_{1}}\right)}{a}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_solve_quad_eq`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `gamma_full_beta`

$$
f(k_{\mathrm{stat}}, \beta_0, \mathrm{den}) = \frac{k_{\mathrm{stat}} \cdot \beta_0}{\mathrm{den}}
$$

- **Edge-case / AD guards:** when $\beta_0 = 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_gamma_full_beta`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_profile_poisson_gamma_lite`

$$
\begin{aligned}
t_{1} &= n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{active\_safe}} + k_{\mathrm{stat}}\right) \\
t_{2} &= n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{zero\_var}} - n_{\mathrm{obs}} - \beta_0 \cdot k_{\mathrm{stat}}\right) + k_{\mathrm{stat}} \cdot n_{\mathrm{zero\_var}} \\
t_{3} &= \max\!\left(t_{2}^2 - 4 \cdot t_{1} \cdot -\left(\beta_0 \cdot k_{\mathrm{stat}} \cdot n_{\mathrm{zero\_var}}\right), 0\right) \\
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{1}{2} \cdot \left(-t_{2} + \sqrt{t_{3}}\right)}{t_{1}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{3} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 6 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_profile_poisson_gamma_lite`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_profile_poisson_normal_mult_lite`

$$
\begin{aligned}
t_{1} &= n_{\mathrm{active\_safe}}^2 - k_{\mathrm{stat}} \cdot \beta_0 \cdot n_{\mathrm{active\_safe}} + k_{\mathrm{stat}} \cdot n_{\mathrm{zero\_var}} \\
t_{2} &= \max\!\left(t_{1}^2 - 4 \cdot k_{\mathrm{stat}} \cdot n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{zero\_var}} - n_{\mathrm{obs}}\right) - k_{\mathrm{stat}} \cdot \beta_0 \cdot n_{\mathrm{zero\_var}}\right), 0\right) \\
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{1}{2} \cdot \left(-t_{1} + \sqrt{t_{2}}\right)}{k_{\mathrm{stat}} \cdot n_{\mathrm{active\_safe}}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{2} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 6 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_profile_poisson_normal_mult_lite`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_profile_poisson_normal_mult_full`

$$
\begin{aligned}
t_{1} &= \begin{cases} 0, & \mathrm{betamask} \\ \frac{\mathrm{norm}_{\mathrm{profile}}^2}{k_{\mathrm{stat}}}, & \text{otherwise} \end{cases} \\
t_{2} &= \sum \left(t_{1} - \beta_0 \cdot \mathrm{norm}_{\mathrm{profile}}\right) \\
t_{3} &= \max\!\left(t_{2}^2 - 4 \cdot -n_{\mathrm{obs}} \cdot \sum \left(t_{1}\right), 0\right) \\
f(\mathrm{norm}_{\mathrm{profile}}, n_{\mathrm{obs}}, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \beta_0 + \frac{\left(\frac{n_{\mathrm{obs}}}{\frac{\frac{1}{2} \cdot \left(-t_{2} + \sqrt{t_{3}}\right)}{1}} - 1\right) \cdot \mathrm{norm}_{\mathrm{profile}}}{k_{\mathrm{stat}}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{3} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 5 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_profile_poisson_normal_mult_full`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_profile_poisson_normal_add_lite`

$$
\begin{aligned}
t_{1} &= \mathrm{varbeta} + {n_{\mathrm{exp}}}_{\mathrm{profile}} - \mathrm{sbeta} \cdot \beta_0 \\
t_{2} &= \max\!\left(t_{1}^2 - 4 \cdot \mathrm{sbeta} \cdot \left(\mathrm{sbeta} \cdot \left({n_{\mathrm{exp}}}_{\mathrm{profile}} - n_{\mathrm{obs}}\right) - {n_{\mathrm{exp}}}_{\mathrm{profile}} \cdot \beta_0\right), 0\right) \\
f({n_{\mathrm{exp}}}_{\mathrm{profile}}, n_{\mathrm{obs}}, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) &= \begin{cases} \beta_0, & \mathrm{varbeta} = 0 \\ \frac{\frac{1}{2} \cdot \left(-t_{1} + \sqrt{t_{2}}\right)}{\mathrm{sbeta}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{2} \le 0$, returns $0$ (AD-safe); when $\mathrm{varbeta} = 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 5 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_profile_poisson_normal_add_lite`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_profile_poisson_normal_add_full`

$$
\begin{aligned}
t_{1} &= \sum \left(\mathrm{varbeta} - \mathrm{sbeta} \cdot \beta_0 - \mathrm{norm}_{\mathrm{profile}}\right) \\
t_{2} &= \max\!\left(t_{1}^2 - 4 \cdot -n_{\mathrm{obs}} \cdot \sum \left(\mathrm{varbeta}\right), 0\right) \\
f(\mathrm{norm}_{\mathrm{profile}}, n_{\mathrm{obs}}, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) &= \beta_0 + \left(\frac{n_{\mathrm{obs}}}{\frac{\frac{1}{2} \cdot \left(-t_{1} + \sqrt{t_{2}}\right)}{1}} - 1\right) \cdot \mathrm{sbeta}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{2} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 5 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_profile_poisson_normal_add_full`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_profile_chisq_gamma_lite`

$$
\begin{aligned}
t_{1} &= n_{\mathrm{active\_safe}}^2 \\
t_{2} &= k_{\mathrm{stat}} \cdot \sigma_{\mathrm{obs}}^2 + \left(n_{\mathrm{zero\_var}} - n_{\mathrm{obs}}\right) \cdot n_{\mathrm{active\_safe}} \\
t_{3} &= \max\!\left(t_{2}^2 - 4 \cdot t_{1} \cdot -\left(k_{\mathrm{stat}} \cdot \sigma_{\mathrm{obs}}^2 \cdot \beta_0\right), 0\right) \\
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{1}{2} \cdot \left(-t_{2} + \sqrt{t_{3}}\right)}{t_{1}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{3} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 7 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_profile_chisq_gamma_lite`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_profile_chisq_normal_mult_lite`

$$
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) = \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{\left(n_{\mathrm{obs}} - n_{\mathrm{zero\_var}}\right) \cdot n_{\mathrm{active\_safe}}}{\sigma_{\mathrm{obs}}^2} + k_{\mathrm{stat}} \cdot \beta_0}{k_{\mathrm{stat}} + \frac{n_{\mathrm{active\_safe}}^2}{\sigma_{\mathrm{obs}}^2}}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 7 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_profile_chisq_normal_mult_lite`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_profile_chisq_normal_mult_full`

$$
\begin{aligned}
t_{1} &= \sum \left(\begin{cases} 0, & \mathrm{betamask} \\ \frac{\mathrm{norm}_{\mathrm{profile}}^2}{k_{\mathrm{stat}}}, & \text{otherwise} \end{cases}\right) \\
f(\mathrm{norm}_{\mathrm{profile}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \beta_0 + \frac{\left(\frac{n_{\mathrm{obs}} - \frac{\frac{n_{\mathrm{obs}}}{\sigma_{\mathrm{obs}}^2} \cdot t_{1} + \sum \left(\mathrm{norm}_{\mathrm{profile}} \cdot \beta_0\right)}{1 + \frac{t_{1}}{\sigma_{\mathrm{obs}}^2}}}{\sigma_{\mathrm{obs}}^2}\right) \cdot \mathrm{norm}_{\mathrm{profile}}}{k_{\mathrm{stat}}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 6 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_profile_chisq_normal_mult_full`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_profile_chisq_normal_add_lite`

$$
f({n_{\mathrm{exp}}}_{\mathrm{profile}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) = \frac{\mathrm{sbeta} \cdot \left(n_{\mathrm{obs}} - {n_{\mathrm{exp}}}_{\mathrm{profile}}\right) + \sigma_{\mathrm{obs}}^2 \cdot \beta_0}{\sigma_{\mathrm{obs}}^2 + \mathrm{varbeta}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 6 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_profile_chisq_normal_add_lite`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_profile_chisq_normal_add_full`

$$
\begin{aligned}
t_{1} &= \frac{\sum \left(\mathrm{varbeta}\right)}{\sigma_{\mathrm{obs}}^2} \\
f({n_{\mathrm{exp}}}_{\mathrm{profile}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) &= \beta_0 - \mathrm{sbeta} \cdot \left(\frac{{n_{\mathrm{exp}}}_{\mathrm{profile}} + \frac{\sum \left(\mathrm{sbeta} \cdot \beta_0\right) + t_{1} \cdot \left(n_{\mathrm{obs}} - {n_{\mathrm{exp}}}_{\mathrm{profile}}\right)}{1 + t_{1}} - n_{\mathrm{obs}}}{\sigma_{\mathrm{obs}}^2}\right)
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 6 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_profile_chisq_normal_add_full`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_lbeta_gamma_reduced`

$$
f(\beta, \beta_0, lb0, k_{\mathrm{stat}}) = \sum \left(k_{\mathrm{stat}} \cdot \left(\beta - \beta_0\right) - k_{\mathrm{stat}} \cdot \beta_0 \cdot \left(\ln\!\left(\beta\right) - lb0\right)\right)
$$

- **Edge-case / AD guards:** when $\beta_0 = 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 4 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_lbeta_gamma_reduced`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_lbeta_normal_mult`

$$
f(\beta, \beta_0, k_{\mathrm{stat}}, \mathrm{betamask}) = \sum \left(\begin{cases} 0, & \mathrm{betamask} \\ \frac{1}{2} \cdot \left(\beta - \beta_0\right)^2 \cdot k_{\mathrm{stat}}, & \text{otherwise} \end{cases}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 4 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_lbeta_normal_mult`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_lbeta_normal_add_reduced`

$$
f(\beta, \beta_0) = \sum \left(\frac{1}{2} \cdot \left(\beta - \beta_0\right)^2\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_lbeta_normal_add_reduced`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_kstat_from_moments`
*.*

$$
f(\mathrm{sumw}, sumw2, \mathrm{betamask}) = \begin{cases} 1, & \mathrm{betamask} \\ \frac{\mathrm{sumw}^2}{\begin{cases} sumw2, & \mathrm{betamask} = 0 \\ 1, & \text{otherwise} \end{cases}}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_kstat_from_moments`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_dynamic_variance`
*.*

$$
f(\mathrm{norm}_{\mathrm{p}}, \mathrm{sumw}, sumw2) = \sum \left(sumw2 \cdot \left(\frac{\mathrm{norm}_{\mathrm{p}}}{\mathrm{sumw}}\right)^2\right)
$$

- **Edge-case / AD guards:** when $\mathrm{sumw} = 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_dynamic_variance`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_dynamic_scale_factor`
*.*

$$
\begin{aligned}
t_{1} &= \left(\left(\mathrm{var}_{\mathrm{dyn}} > 0 \land n_{\mathrm{active}} > 0\right) \land \mathrm{betamask} = 0\right) \\
t_{2} &= k_{\mathrm{stat}} \cdot \begin{cases} \mathrm{var}_{\mathrm{dyn}}, & t_{1} \\ 1, & \text{otherwise} \end{cases} \\
f(k_{\mathrm{stat}}, \mathrm{var}_{\mathrm{dyn}}, n_{\mathrm{active}}, \mathrm{betamask}) &= \begin{cases} \frac{\sqrt{t_{2}}}{n_{\mathrm{active}}}, & t_{1} \\ 1, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{2} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_dynamic_scale_factor`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_dynamic_reparam_beta`
*`1 + s_dyn * (beta - 1)`.*

$$
f(\beta, s_{\mathrm{dyn}}) = 1 + s_{\mathrm{dyn}} \cdot \left(\beta - 1\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_dynamic_reparam_beta`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_gamma_full_poisson_den`
*.*

$$
f(x_{\mathrm{val}}, n_{\mathrm{obs}}, \mathrm{norm}_{\mathrm{profile}}, k_{\mathrm{stat}}) = \left(1 - \frac{n_{\mathrm{obs}}}{x_{\mathrm{val}}}\right) \cdot \mathrm{norm}_{\mathrm{profile}} + k_{\mathrm{stat}}
$$

- **Edge-case / AD guards:** when $x_{\mathrm{val}} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 4 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_gamma_full_poisson_den`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_gamma_full_chisq_den`
*.*

$$
f(x_{\mathrm{val}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, \mathrm{norm}_{\mathrm{profile}}, k_{\mathrm{stat}}) = k_{\mathrm{stat}} + \left(\frac{x_{\mathrm{val}} - n_{\mathrm{obs}}}{\sigma_{\mathrm{obs}}^2}\right) \cdot \mathrm{norm}_{\mathrm{profile}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 5 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_gamma_full_chisq_den`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_gamma_full_newton_step`
*`clip(g / max(h, 1e-8), -1, 1)`.*

$$
f(g_{\mathrm{val}}, h_{\mathrm{val}}) = \operatorname{clip}\!\left(\frac{g_{\mathrm{val}}}{\max\!\left(h_{\mathrm{val}}, 1e-08\right)}, -1, 1\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_gamma_full_newton_step`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_gamma_full_newton_edm`
*`0.5 * g^2 / max(h, 1e-8)`.*

$$
f(g_{\mathrm{val}}, h_{\mathrm{val}}) = \frac{\frac{1}{2} \cdot g_{\mathrm{val}}^2}{\max\!\left(h_{\mathrm{val}}, 1e-08\right)}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_gamma_full_newton_edm`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_residuals_beta0_var_gamma`
*.*

$$
f(\beta_0, k_{\mathrm{stat}}, \mathrm{betamask}) = \begin{cases} 0, & \mathrm{betamask} \\ \frac{\beta_0}{\begin{cases} k_{\mathrm{stat}}, & \mathrm{betamask} = 0 \\ 1, & \text{otherwise} \end{cases}}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_residuals_beta0_var_gamma`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_residuals_beta0_var_normal_mult`
*.*

$$
f(k_{\mathrm{stat}}, \mathrm{betamask}) = \begin{cases} 0, & \mathrm{betamask} \\ \frac{1}{\begin{cases} k_{\mathrm{stat}}, & \mathrm{betamask} = 0 \\ 1, & \text{otherwise} \end{cases}}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_residuals_beta0_var_normal_mult`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_constraint_width_gamma`
*.*

$$
\begin{aligned}
t_{1} &= \frac{\max\!\left(\beta_0, 0\right)}{\begin{cases} k_{\mathrm{stat}}, & \mathrm{betamask} = 0 \\ 1, & \text{otherwise} \end{cases}} \\
f(\beta_0, k_{\mathrm{stat}}, \mathrm{betamask}) &= \begin{cases} 0, & \mathrm{betamask} \\ \sqrt{t_{1}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_constraint_width_gamma`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_constraint_width_normal_mult`
*.*

$$
\begin{aligned}
t_{1} &= \frac{1}{\begin{cases} k_{\mathrm{stat}}, & \mathrm{betamask} = 0 \\ 1, & \text{otherwise} \end{cases}} \\
f(k_{\mathrm{stat}}, \mathrm{betamask}) &= \begin{cases} 0, & \mathrm{betamask} \\ \sqrt{t_{1}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_constraint_width_normal_mult`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_gamma_full_log_param_x`
*`threshold + exp(clip(u))`.*

$$
f(\mathrm{threshold}, u_{\mathrm{val}}) = \mathrm{threshold} + \exp\!\left(\operatorname{clip}\!\left(u_{\mathrm{val}}, -500, 500\right)\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_gamma_full_log_param_x`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_gamma_full_implicit_jvp`
*implicit JVP `-df_dz / max(df_du, 1e-8)`.*

$$
f(df_{\mathrm{dz}}, df_{\mathrm{du}}) = -\frac{df_{\mathrm{dz}}}{\max\!\left(df_{\mathrm{du}}, 1e-08\right)}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_gamma_full_implicit_jvp`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_gamma_full_chisq_threshold`
*`nobs - varnobs * min_f`.*

$$
f(n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, \mathrm{min}_{\mathrm{f}}) = n_{\mathrm{obs}} - \sigma_{\mathrm{obs}}^2 \cdot \mathrm{min}_{\mathrm{f}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_gamma_full_chisq_threshold`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_gamma_full_poisson_threshold`
*.*

$$
\begin{aligned}
t_{1} &= \left(\mathrm{has}_{\mathrm{min}} \neq 0 \land \mathrm{min}_{\mathrm{1pr}} \neq 0\right) \\
f(n_{\mathrm{obs}}, \mathrm{min}_{\mathrm{1pr}}, \mathrm{has}_{\mathrm{min}}) &= \begin{cases} \frac{n_{\mathrm{obs}}}{\mathrm{min}_{\mathrm{1pr}}}, & t_{1} \\ 0, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_gamma_full_poisson_threshold`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_gamma_full_thresh_beta`
*.*

$$
\begin{aligned}
t_{1} &= k_{\mathrm{stat}} - \mathrm{norm}_{\mathrm{val}} \cdot r_{\mathrm{min}} \\
f(k_{\mathrm{stat}}, \beta_0, \mathrm{norm}_{\mathrm{val}}, r_{\mathrm{min}}, \mathrm{free}_{\mathrm{mask}}) &= \begin{cases} \frac{k_{\mathrm{stat}} \cdot \beta_0}{\begin{cases} t_{1}, & \left(\mathrm{free}_{\mathrm{mask}} \neq 0 \land t_{1} > 0\right) \\ 1, & \text{otherwise} \end{cases}}, & \mathrm{free}_{\mathrm{mask}} \neq 0 \\ \beta_0, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 5 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_gamma_full_thresh_beta`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_gamma_full_thresh_beta_min`
*.*

$$
\begin{aligned}
t_{1} &= \left(on_{\mathrm{thresh}} \neq 0 \land \mathrm{norm}_{\mathrm{min}} \neq 0\right) \\
f(\mathrm{threshold}, \nu_{\mathrm{rest}}, \mathrm{norm}_{\mathrm{min}}, on_{\mathrm{thresh}}) &= \begin{cases} \frac{\mathrm{threshold} - \nu_{\mathrm{rest}}}{\mathrm{norm}_{\mathrm{min}}}, & t_{1} \\ 0, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_gamma_full_thresh_beta_min`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_subtract_betavar_variance`
*.*

$$
f(sumw2, \mathrm{var}_{\mathrm{sq\_sum}}, \mathrm{tol}_{\mathrm{rel}}) = \max\!\left(\begin{cases} 0, & \left|sumw2 - \mathrm{var}_{\mathrm{sq\_sum}}\right| \le \mathrm{tol}_{\mathrm{rel}} \cdot \left|sumw2\right| \\ sumw2 - \mathrm{var}_{\mathrm{sq\_sum}}, & \text{otherwise} \end{cases}, 0\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_subtract_betavar_variance`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_per_bin_chisq_nll`
*per-bin `0.5 * (nexp - nobs)^2 / varnobs`.*

$$
f(n_{\mathrm{exp}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2) = \frac{1}{2} \cdot \frac{\left(n_{\mathrm{exp}} - n_{\mathrm{obs}}\right)^2}{\sigma_{\mathrm{obs}}^2}
$$

- **Edge-case / AD guards:** when $\sigma_{\mathrm{obs}}^2 \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_per_bin_chisq_nll`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_per_bin_poisson_nll`
*per-bin cancellation-free Baker-Cousins NLL / 2.*

$$
\begin{aligned}
t_{1} &= \max\!\left(n_{\mathrm{exp}}, 1e-300\right) \\
t_{2} &= \frac{t_{1} - n_{\mathrm{obs}}}{n_{\mathrm{obs}}} \\
f(n_{\mathrm{exp}}, n_{\mathrm{obs}}) &= \begin{cases} n_{\mathrm{obs}} \cdot \begin{cases} t_{2}^2 \cdot \left(\frac{1}{2} - t_{2} \cdot \left(\frac{1}{3} - t_{2} \cdot \left(\frac{1}{4} - t_{2} \cdot \left(\frac{1}{5} - t_{2} \cdot \frac{1}{6}\right)\right)\right)\right), & \left|t_{2}\right| < 0.0001 \\ t_{2} - \ln\!\left(1 + t_{2}\right), & \text{otherwise} \end{cases}, & n_{\mathrm{obs}} > 0 \\ t_{1}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $n_{\mathrm{obs}} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_per_bin_poisson_nll`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_per_bin_lbeta_gamma`
*per-bin reduced Gamma constraint NLL.*

$$
f(\beta, \beta_0, lb0, k_{\mathrm{stat}}) = \sum \left(k_{\mathrm{stat}} \cdot \left(\beta - \beta_0\right) - k_{\mathrm{stat}} \cdot \beta_0 \cdot \left(\ln\!\left(\begin{cases} \beta, & \left(\beta_0 \neq 0 \land \beta > 0\right) \\ 1, & \text{otherwise} \end{cases}\right) - lb0\right)\right)
$$

- **Edge-case / AD guards:** when $\beta_0 = 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_per_bin_lbeta_gamma`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_lbeta_normal_add_full`
*full normal-additive constraint NLL.*

$$
f(\beta, \beta_0, k_{\mathrm{stat}}) = \sum \left(\frac{1}{2} \cdot \left(\beta - \beta_0\right)^2 + 0.918939 - \frac{1}{2} \cdot \ln\!\left(k_{\mathrm{stat}}\right)\right)
$$

- **Edge-case / AD guards:** when $k_{\mathrm{stat}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_lbeta_normal_add_full`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_dynamic_split_zero_var`
*`n_zero_var + n_active * (1 - s_dyn)`.*

$$
f(n_{\mathrm{zero\_var}}, n_{\mathrm{active}}, s_{\mathrm{dyn}}) = n_{\mathrm{zero\_var}} + n_{\mathrm{active}} \cdot \left(1 - s_{\mathrm{dyn}}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_dynamic_split_zero_var`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_cov_normal_mult_lite_system_a`
*.*

$$
f(n_{\mathrm{active}}, \mathrm{data}_{\mathrm{cov\_inv}}, k_{\mathrm{stat}}) = n_{\mathrm{active}} \cdot \mathrm{data}_{\mathrm{cov\_inv}} \cdot n_{\mathrm{active}} + \mathrm{diag}\!\left(k_{\mathrm{stat}}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_cov_normal_mult_lite_system_a`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_cov_normal_mult_lite_rhs`
*.*

$$
f(n_{\mathrm{active}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, \mathrm{data}_{\mathrm{cov\_inv}}, k_{\mathrm{stat}}, \beta_0) = n_{\mathrm{active}} \cdot \mathrm{data}_{\mathrm{cov\_inv}} \, n_{\mathrm{obs}} - n_{\mathrm{zero\_var}} + k_{\mathrm{stat}} \cdot \beta_0
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 6 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_cov_normal_mult_lite_rhs`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_cov_normal_add_lite_system_a`
*.*

$$
f(\mathrm{sbeta}, \mathrm{data}_{\mathrm{cov\_inv}}) = \mathrm{sbeta} \cdot \mathrm{data}_{\mathrm{cov\_inv}} \cdot \mathrm{sbeta} + \mathrm{diag}\!\left(1\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_cov_normal_add_lite_system_a`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_cov_normal_add_lite_rhs`
*.*

$$
f(\mathrm{sbeta}, n_{\mathrm{exp}}, n_{\mathrm{obs}}, \mathrm{data}_{\mathrm{cov\_inv}}, \beta_0) = \mathrm{sbeta} \cdot \mathrm{data}_{\mathrm{cov\_inv}} \, n_{\mathrm{obs}} - n_{\mathrm{exp}} + \beta_0
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 5 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_cov_normal_add_lite_rhs`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_cov_normal_full_system_a`
*.*

$$
f(\mathrm{diag}_{\mathrm{weights}}, \mathrm{data}_{\mathrm{cov\_inv}}) = \mathrm{diag}_{\mathrm{weights}} \cdot \mathrm{data}_{\mathrm{cov\_inv}} + \mathrm{diag}\!\left(1\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_cov_normal_full_system_a`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_cov_normal_full_rhs`
*.*

$$
f(\mathrm{diag}_{\mathrm{weights}}, {n_{\mathrm{exp}}}_{\mathrm{shift}}, n_{\mathrm{obs}}, \mathrm{data}_{\mathrm{cov\_inv}}, {\beta_0}_{\mathrm{sum}}) = \mathrm{diag}_{\mathrm{weights}} \cdot \mathrm{data}_{\mathrm{cov\_inv}} \, n_{\mathrm{obs}} - {n_{\mathrm{exp}}}_{\mathrm{shift}} + {\beta_0}_{\mathrm{sum}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 5 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_cov_normal_full_rhs`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_betavar_dbeta`
*.*

$$
f(\beta, k_{\mathrm{stat}}, \mathrm{betamask}) = \begin{cases} 0, & \mathrm{betamask} \neq 0 \\ \sqrt{k_{\mathrm{stat}}} \cdot \left(\beta - 1\right), & \text{otherwise} \end{cases}
$$

- **Edge-case / AD guards:** when $k_{\mathrm{stat}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_betavar_dbeta`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_betavar_apply_norm`
*.*

$$
f(\mathrm{norm}_{\mathrm{val}}, n0, \mathrm{var}_{\mathrm{val}}) = \begin{cases} \mathrm{norm}_{\mathrm{val}} \cdot \left(1 + \frac{\mathrm{var}_{\mathrm{val}}}{n0}\right), & n0 > 0 \\ \mathrm{norm}_{\mathrm{val}}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_betavar_apply_norm`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_normal_add_redistribute`
*.*

$$
f(\mathrm{norm}_{\mathrm{val}}, \mathrm{active}_{\mathrm{norm}}, n_{\mathrm{active\_bin}}, \mathrm{sbeta}, \beta) = \mathrm{norm}_{\mathrm{val}} + \frac{\mathrm{sbeta} \cdot \beta \cdot \mathrm{active}_{\mathrm{norm}}}{n_{\mathrm{active\_bin}}}
$$

- **Edge-case / AD guards:** when $n_{\mathrm{active\_bin}} = 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 5 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_normal_add_redistribute`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `bb_sumw2_from_kstat`
*legacy `sumw^2 / kstat` where `kstat != 0`, else `sumw`.*

$$
f(\mathrm{sumw}, k_{\mathrm{stat}}) = \begin{cases} \frac{\mathrm{sumw}^2}{k_{\mathrm{stat}}}, & k_{\mathrm{stat}} \neq 0 \\ \mathrm{sumw}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_bb_sumw2_from_kstat`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`
