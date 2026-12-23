[← Back to Verification Summary](../README.md)

# Barlow–Beeston Bin-by-Bin Uncertainties — `Rabbit (Profile Likelihood Fits)`

> **15 Verus-emitted formulas** (`_verified_kernels.py`). Verus proves structural IR well-formedness and byte-checked code generation; physics correctness and gradients are verified numerically by `hepqual`.
> **Recorded parity note:** KKT optimality proved; matches TF2 lite/full fits across 18k bins (topic-level snapshot, commit `6da9753`)

**Symbols:** $k_{\mathrm{stat}}$: MC effective-event scale factor · $\beta_0$: Nominal bin-by-bin MC stat scale · $n_{\mathrm{obs}}$: Observed bin count · $\sigma_{\mathrm{obs}}^2$: Observed bin variance · $\beta$: Bin-by-bin MC stat scale factor

## `solve_quad_eq`

$$
\begin{aligned}
t_{1} &= \max\!\left(b^2 - 4 \cdot a \cdot c, 0\right) \\
f(a, b, c) &= \frac{\frac{1}{2} \cdot \left(-b + \sqrt{t_{1}}\right)}{a}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, guarded term returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_solve_quad_eq`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `gamma_full_beta`

$$
f(k_{\mathrm{stat}}, \beta_0, \mathrm{den}) = \frac{k_{\mathrm{stat}} \cdot \beta_0}{\mathrm{den}}
$$

- **Edge-case / AD guards:** when $\beta_0 = 0$, guarded term returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_gamma_full_beta`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_profile_poisson_gamma_lite`

$$
\begin{aligned}
t_{1} &= n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{active\_safe}} + k_{\mathrm{stat}}\right) \\
t_{2} &= n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{zero\_var}} - n_{\mathrm{obs}} - \beta_0 \cdot k_{\mathrm{stat}}\right) + k_{\mathrm{stat}} \cdot n_{\mathrm{zero\_var}} \\
t_{3} &= \max\!\left(t_{2}^2 - 4 \cdot t_{1} \cdot -\left(\beta_0 \cdot k_{\mathrm{stat}} \cdot n_{\mathrm{zero\_var}}\right), 0\right) \\
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{1}{2} \cdot \left(-t_{2} + \sqrt{t_{3}}\right)}{t_{1}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{3} \le 0$, guarded term returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 6 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_profile_poisson_gamma_lite`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_profile_poisson_normal_mult_lite`

$$
\begin{aligned}
t_{1} &= n_{\mathrm{active\_safe}}^2 - k_{\mathrm{stat}} \cdot \beta_0 \cdot n_{\mathrm{active\_safe}} + k_{\mathrm{stat}} \cdot n_{\mathrm{zero\_var}} \\
t_{2} &= \max\!\left(t_{1}^2 - 4 \cdot k_{\mathrm{stat}} \cdot n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{zero\_var}} - n_{\mathrm{obs}}\right) - k_{\mathrm{stat}} \cdot \beta_0 \cdot n_{\mathrm{zero\_var}}\right), 0\right) \\
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{1}{2} \cdot \left(-t_{1} + \sqrt{t_{2}}\right)}{k_{\mathrm{stat}} \cdot n_{\mathrm{active\_safe}}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{2} \le 0$, guarded term returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 6 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_profile_poisson_normal_mult_lite`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_profile_poisson_normal_mult_full`

$$
\begin{aligned}
t_{1} &= \begin{cases} 0, & \mathrm{betamask} \\ \frac{\mathrm{norm}_{\mathrm{profile}}^2}{k_{\mathrm{stat}}}, & \text{otherwise} \end{cases} \\
t_{2} &= \sum \left(t_{1} - \beta_0 \cdot \mathrm{norm}_{\mathrm{profile}}\right) \\
t_{3} &= \max\!\left(t_{2}^2 - 4 \cdot -n_{\mathrm{obs}} \cdot \sum \left(t_{1}\right), 0\right) \\
t_{4} &= \frac{\frac{1}{2} \cdot \left(-t_{2} + \sqrt{t_{3}}\right)}{1} \\
f(\mathrm{norm}_{\mathrm{profile}}, n_{\mathrm{obs}}, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \beta_0 + \frac{\left(\frac{n_{\mathrm{obs}}}{t_{4}} - 1\right) \cdot \mathrm{norm}_{\mathrm{profile}}}{k_{\mathrm{stat}}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{4} \le 0$, guarded term returns $0$ (AD-safe); when $n_{\mathrm{obs}} \le 0$, guarded term returns $0$ (AD-safe); when $t_{3} \le 0$, guarded term returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 5 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_profile_poisson_normal_mult_full`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_profile_poisson_normal_add_lite`

$$
\begin{aligned}
t_{1} &= \mathrm{varbeta} + {n_{\mathrm{exp}}}_{\mathrm{profile}} - \mathrm{sbeta} \cdot \beta_0 \\
t_{2} &= \max\!\left(t_{1}^2 - 4 \cdot \mathrm{sbeta} \cdot \left(\mathrm{sbeta} \cdot \left({n_{\mathrm{exp}}}_{\mathrm{profile}} - n_{\mathrm{obs}}\right) - {n_{\mathrm{exp}}}_{\mathrm{profile}} \cdot \beta_0\right), 0\right) \\
f({n_{\mathrm{exp}}}_{\mathrm{profile}}, n_{\mathrm{obs}}, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) &= \begin{cases} \beta_0, & \mathrm{varbeta} = 0 \\ \frac{\frac{1}{2} \cdot \left(-t_{1} + \sqrt{t_{2}}\right)}{\mathrm{sbeta}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{2} \le 0$, guarded term returns $0$ (AD-safe); when $\mathrm{varbeta} = 0$, guarded term returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 5 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_profile_poisson_normal_add_lite`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_profile_poisson_normal_add_full`

$$
\begin{aligned}
t_{1} &= \sum \left(\mathrm{varbeta} - \mathrm{sbeta} \cdot \beta_0 - \mathrm{norm}_{\mathrm{profile}}\right) \\
t_{2} &= \max\!\left(t_{1}^2 - 4 \cdot -n_{\mathrm{obs}} \cdot \sum \left(\mathrm{varbeta}\right), 0\right) \\
t_{3} &= \frac{\frac{1}{2} \cdot \left(-t_{1} + \sqrt{t_{2}}\right)}{1} \\
f(\mathrm{norm}_{\mathrm{profile}}, n_{\mathrm{obs}}, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) &= \beta_0 + \left(\frac{n_{\mathrm{obs}}}{t_{3}} - 1\right) \cdot \mathrm{sbeta}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{3} \le 0$, guarded term returns $0$ (AD-safe); when $n_{\mathrm{obs}} \le 0$, guarded term returns $0$ (AD-safe); when $t_{2} \le 0$, guarded term returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 5 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_profile_poisson_normal_add_full`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_profile_chisq_gamma_lite`

$$
\begin{aligned}
t_{1} &= n_{\mathrm{active\_safe}}^2 \\
t_{2} &= k_{\mathrm{stat}} \cdot \sigma_{\mathrm{obs}}^2 + \left(n_{\mathrm{zero\_var}} - n_{\mathrm{obs}}\right) \cdot n_{\mathrm{active\_safe}} \\
t_{3} &= \max\!\left(t_{2}^2 - 4 \cdot t_{1} \cdot -\left(k_{\mathrm{stat}} \cdot \sigma_{\mathrm{obs}}^2 \cdot \beta_0\right), 0\right) \\
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{1}{2} \cdot \left(-t_{2} + \sqrt{t_{3}}\right)}{t_{1}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{3} \le 0$, guarded term returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 7 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_profile_chisq_gamma_lite`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_profile_chisq_normal_mult_lite`

$$
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) = \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{\left(n_{\mathrm{obs}} - n_{\mathrm{zero\_var}}\right) \cdot n_{\mathrm{active\_safe}}}{\sigma_{\mathrm{obs}}^2} + k_{\mathrm{stat}} \cdot \beta_0}{k_{\mathrm{stat}} + \frac{n_{\mathrm{active\_safe}}^2}{\sigma_{\mathrm{obs}}^2}}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 7 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_profile_chisq_normal_mult_lite`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_profile_chisq_normal_mult_full`

$$
\begin{aligned}
t_{1} &= \sum \left(\begin{cases} 0, & \mathrm{betamask} \\ \frac{\mathrm{norm}_{\mathrm{profile}}^2}{k_{\mathrm{stat}}}, & \text{otherwise} \end{cases}\right) \\
f(\mathrm{norm}_{\mathrm{profile}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \beta_0 + \frac{\left(\frac{n_{\mathrm{obs}} - \frac{\frac{n_{\mathrm{obs}}}{\sigma_{\mathrm{obs}}^2} \cdot t_{1} + \sum \left(\mathrm{norm}_{\mathrm{profile}} \cdot \beta_0\right)}{1 + \frac{t_{1}}{\sigma_{\mathrm{obs}}^2}}}{\sigma_{\mathrm{obs}}^2}\right) \cdot \mathrm{norm}_{\mathrm{profile}}}{k_{\mathrm{stat}}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 6 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_profile_chisq_normal_mult_full`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_profile_chisq_normal_add_lite`

$$
f({n_{\mathrm{exp}}}_{\mathrm{profile}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) = \frac{\mathrm{sbeta} \cdot \left(n_{\mathrm{obs}} - {n_{\mathrm{exp}}}_{\mathrm{profile}}\right) + \sigma_{\mathrm{obs}}^2 \cdot \beta_0}{\sigma_{\mathrm{obs}}^2 + \mathrm{varbeta}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 6 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_profile_chisq_normal_add_lite`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_profile_chisq_normal_add_full`

$$
\begin{aligned}
t_{1} &= \frac{\sum \left(\mathrm{varbeta}\right)}{\sigma_{\mathrm{obs}}^2} \\
f({n_{\mathrm{exp}}}_{\mathrm{profile}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) &= \beta_0 - \mathrm{sbeta} \cdot \left(\frac{{n_{\mathrm{exp}}}_{\mathrm{profile}} + \frac{\sum \left(\mathrm{sbeta} \cdot \beta_0\right) + t_{1} \cdot \left(n_{\mathrm{obs}} - {n_{\mathrm{exp}}}_{\mathrm{profile}}\right)}{1 + t_{1}} - n_{\mathrm{obs}}}{\sigma_{\mathrm{obs}}^2}\right)
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 6 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_profile_chisq_normal_add_full`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_lbeta_gamma_reduced`

$$
f(\beta, \beta_0, lb0, k_{\mathrm{stat}}) = \sum \left(k_{\mathrm{stat}} \cdot \left(\beta - \beta_0\right) - k_{\mathrm{stat}} \cdot \beta_0 \cdot \left(\ln\!\left(\beta\right) - lb0\right)\right)
$$

- **Edge-case / AD guards:** when $\beta_0 = 0$, guarded term returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_lbeta_gamma_reduced`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_lbeta_normal_mult`

$$
f(\beta, \beta_0, k_{\mathrm{stat}}, \mathrm{betamask}) = \sum \left(\begin{cases} 0, & \mathrm{betamask} \\ \frac{1}{2} \cdot \left(\beta - \beta_0\right)^2 \cdot k_{\mathrm{stat}}, & \text{otherwise} \end{cases}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_lbeta_normal_mult`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `bb_lbeta_normal_add_reduced`

$$
f(\beta, \beta_0) = \sum \left(\frac{1}{2} \cdot \left(\beta - \beta_0\right)^2\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_bb_lbeta_normal_add_reduced`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`
