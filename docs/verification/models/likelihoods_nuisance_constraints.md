[← Back to Verification Summary](../README.md)

# Likelihoods & Nuisance Constraints — `Rabbit (Profile Likelihood Fits)`

> **12 Verus-emitted formulas** (`_verified_kernels.py`). Verus proves structural IR well-formedness and byte-checked code generation; physics correctness and gradients are verified numerically by `hepqual`.
> **Recorded parity note:** Baker-Cousins saturated NLL matches TF2 to 1e-12; delta m_W = 1.4e-5 MeV (topic-level snapshot, commit `6da9753`)

**Symbols:** $n_{\mathrm{exp}}$: Expected bin yield · $n_{\mathrm{obs}}$: Observed bin count · $\sigma_{\mathrm{obs}}^2$: Observed bin variance · $x_{\mathrm{phys}}$: Constrained physical nuisance parameter · $x_0$: Nominal (prior mean) nuisance value · $w_c$: Constraint weight (inverse prior variance) · $\mu$: Renormalization / factorization scale

## `poisson_saturated_nll`
*Cancellation-free Baker-Cousins NLL / 2.*

$$
\begin{aligned}
t_{1} &= \max\!\left(n_{\mathrm{exp}}, 1e-300\right) \\
t_{2} &= t_{1} - n_{\mathrm{obs}} \\
t_{3} &= \frac{t_{2}}{n_{\mathrm{obs}}} \\
t_{4} &= \neg\left(\left|t_{3}\right| < 0.0001\right) \\
f(n_{\mathrm{exp}}, n_{\mathrm{obs}}) &= \sum \left(\begin{cases} \begin{cases} n_{\mathrm{obs}} \cdot t_{3}^2 \cdot \left(\frac{1}{2} - t_{3} \cdot \left(\frac{1}{3} - t_{3} \cdot \left(\frac{1}{4} - t_{3} \cdot \left(\frac{1}{5} - t_{3} \cdot \frac{1}{6}\right)\right)\right)\right), & \left|t_{3}\right| < 0.0001 \\ t_{2} - n_{\mathrm{obs}} \cdot \left(\ln\!\left(\begin{cases} t_{1}, & t_{4} \\ 1, & \text{otherwise} \end{cases}\right) - \ln\!\left(\begin{cases} n_{\mathrm{obs}}, & t_{4} \\ 1, & \text{otherwise} \end{cases}\right)\right), & \text{otherwise} \end{cases}, & n_{\mathrm{obs}} > 0 \\ n_{\mathrm{exp}}, & \text{otherwise} \end{cases}\right)
\end{aligned}
$$

- **Edge-case / AD guards:** when $n_{\mathrm{obs}} \le 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_poisson_saturated_nll`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `chisq_nll`

$$
f(n_{\mathrm{exp}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2) = \frac{1}{2} \cdot \sum \left(\frac{\left(n_{\mathrm{exp}} - n_{\mathrm{obs}}\right)^2}{\sigma_{\mathrm{obs}}^2}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_chisq_nll`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `covariance_nll`

$$
f(n_{\mathrm{exp}}, n_{\mathrm{obs}}, \mathrm{data}_{\mathrm{cov\_inv}}) = \frac{1}{2} \cdot \mathrm{einsum}\!\left(i,ij,j->, n_{\mathrm{exp}} - n_{\mathrm{obs}}, \mathrm{data}_{\mathrm{cov\_inv}}, n_{\mathrm{exp}} - n_{\mathrm{obs}}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_covariance_nll`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `gaussian_constraint_nll`

$$
f(x_{\mathrm{phys}}, x_0, w_c) = \frac{1}{2} \cdot \sum \left(w_c \cdot \left(x_{\mathrm{phys}} - x_0\right)^2\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_gaussian_constraint_nll`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `gaussian_constraint_full_offset`

$$
f(w_c) = \sum \left(\frac{1}{2} \cdot \left(1.83788 - \ln\!\left(w_c\right)\right)\right)
$$

- **Edge-case / AD guards:** when $w_c \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_gaussian_constraint_full_offset`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `poisson_nll_d1`
*exact `dL/dnexp` of saturated Poisson NLL.*

$$
f(n_{\mathrm{exp}}, n_{\mathrm{obs}}) = \begin{cases} 1 - \frac{n_{\mathrm{obs}}}{\max\!\left(n_{\mathrm{exp}}, 1e-300\right)}, & n_{\mathrm{exp}} > 1e-300 \\ 0, & \text{otherwise} \end{cases}
$$

- **Edge-case / AD guards:** when $n_{\mathrm{obs}} \le 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_poisson_nll_d1`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `poisson_nll_d2`
*exact `d^2L/dnexp^2` of saturated Poisson NLL.*

$$
f(n_{\mathrm{exp}}, n_{\mathrm{obs}}) = \begin{cases} \frac{n_{\mathrm{obs}}}{\left(\max\!\left(n_{\mathrm{exp}}, 1e-300\right)\right)^2}, & \left(n_{\mathrm{exp}} > 1e-300 \land n_{\mathrm{obs}} > 0\right) \\ 0, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_poisson_nll_d2`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `chisq_nll_d1`
*`(nexp - nobs) / varnobs`.*

$$
f(n_{\mathrm{exp}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2) = \frac{n_{\mathrm{exp}} - n_{\mathrm{obs}}}{\sigma_{\mathrm{obs}}^2}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_chisq_nll_d1`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `chisq_nll_d2`
*`1 / varnobs`.*

$$
f(\sigma_{\mathrm{obs}}^2) = \frac{1}{\sigma_{\mathrm{obs}}^2}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_chisq_nll_d2`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `gaussian_profile_qmu`
*.*

$$
\begin{aligned}
t_{1} &= \mathrm{xobs}_{\mathrm{err}}^2 \\
f(\mu, mu0, \mathrm{xobs}, \mathrm{xobs}_{\mathrm{err}}) &= \begin{cases} \frac{\left(\mu - mu0\right) \cdot \left(\mu - mu0 + 2 \cdot \left(mu0 - \mathrm{xobs}\right)\right)}{t_{1}}, & \mathrm{xobs} < mu0 \\ \frac{\left(\max\!\left(\mu - \mathrm{xobs}, 0\right)\right)^2}{t_{1}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $\mathrm{xobs}_{\mathrm{err}} = 0$, returns $1$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 4 inputs
- **Navigate:** [`verus/src/kernels.rs::build_gaussian_profile_qmu`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `gaussian_asimov_q`
*`((mu - mu0) / xerr)^2`.*

$$
f(\mu, mu0, \mathrm{xerr}) = \left(\frac{\mu - mu0}{\mathrm{xerr}}\right)^2
$$

- **Edge-case / AD guards:** when $\mathrm{xerr} = 0$, returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Navigate:** [`verus/src/kernels.rs::build_gaussian_asimov_q`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## `gaussian_lognorm_from_logdet`
*`0.5 * (k * log(2*pi) - logdet)`.*

$$
f(k_{\mathrm{dim}}, \mathrm{logdet}) = \frac{1}{2} \cdot \left(k_{\mathrm{dim}} \cdot 1.83788 - \mathrm{logdet}\right)
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 2 inputs
- **Navigate:** [`verus/src/kernels.rs::build_gaussian_lognorm_from_logdet`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`
