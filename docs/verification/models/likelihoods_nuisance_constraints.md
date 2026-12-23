[← Back to Verification Summary](../README.md)

# Likelihoods & Nuisance Constraints — `Rabbit (Profile Likelihood Fits)`

> **5 Verus-emitted formulas** (`_verified_kernels.py`). Verus proves structural IR well-formedness and byte-checked code generation; physics correctness and gradients are verified numerically by `hepqual`.
> **Recorded parity note:** Baker-Cousins saturated NLL matches TF2 to 1e-12; delta m_W = 1.4e-5 MeV (topic-level snapshot, commit `6da9753`)

**Symbols:** $n_{\mathrm{exp}}$: Expected bin yield · $n_{\mathrm{obs}}$: Observed bin count · $\sigma_{\mathrm{obs}}^2$: Observed bin variance · $x_{\mathrm{phys}}$: Constrained physical nuisance parameter · $x_0$: Nominal (prior mean) nuisance value · $w_c$: Constraint weight (inverse prior variance)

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

- **Edge-case / AD guards:** when $n_{\mathrm{obs}} \le 0$, guarded term returns $1$ (AD-safe)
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

- **Edge-case / AD guards:** when $w_c \le 0$, guarded term returns $0$ (AD-safe)
- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 1 inputs
- **Navigate:** [`verus/src/kernels.rs::build_gaussian_constraint_full_offset`](../../../verus/src/kernels.rs) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`
