[← Back to Verification Summary](README.md)

# Verified Physics Equations: `Rabbit (Profile Likelihood Fits)`

> **28 formulas** emitted from Verus-verified Rust (`_verified_kernels.py`) and checked byte-for-byte in CI.
> **Measured parity vs. original:** 18k-bin CMS W-mass fit delta m_W = 1.4e-5 MeV vs TensorFlow 2 (8.5 vs 30.8+ GiB VRAM) (commit `6da9753`)

## Topics

| Physics Topic | Formulas | Measured Parity |
| :--- | :---: | :--- |
| [Barlow–Beeston Bin-by-Bin Uncertainties](#barlowbeeston-bin-by-bin-uncertainties) | 15 | KKT optimality proved; matches TF2 lite/full fits across 18k bins |
| [Systematic Morphing & Expected Yields](#systematic-morphing--expected-yields) | 5 | Sparse/dense systematic packing matches dense TF2 table bit-for-bit |
| [Likelihoods & Nuisance Constraints](#likelihoods--nuisance-constraints) | 6 | Baker-Cousins saturated NLL matches TF2 to 1e-12; delta m_W = 1.4e-5 MeV |
| [Parameter Impacts](#parameter-impacts) | 2 | Global & nuisance impacts match TF2 on CMS W-mass fits |

## Barlow–Beeston Bin-by-Bin Uncertainties

> **Measured parity:** KKT optimality proved; matches TF2 lite/full fits across 18k bins (commit `6da9753`)

**Symbols:** $k_{\mathrm{stat}}$: MC effective-event scale factor · $\beta_0$: Nominal bin-by-bin MC stat scale · $n_{\mathrm{obs}}$: Observed bin count · $\sigma_{\mathrm{obs}}^2$: Observed bin variance · $\beta$: Bin-by-bin MC stat scale factor

### `solve_quad_eq`

$$
\begin{aligned}
t_{1} &= \max\!\left(b^2 - 4 \cdot a \cdot c, 0\right) \\
f(a, b, c) &= \frac{\frac{1}{2} \cdot \left(-b + \sqrt{t_{1}}\right)}{a}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, guarded term returns $0$ (AD-safe)
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Source:** [`verus/src/kernels.rs:L451`](../../verus/src/kernels.rs#L451) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `gamma_full_beta`

$$
f(k_{\mathrm{stat}}, \beta_0, \mathrm{den}) = \frac{k_{\mathrm{stat}} \cdot \beta_0}{\mathrm{den}}
$$

- **Edge-case / AD guards:** when $\beta_0 = 0$, guarded term returns $1$ (AD-safe)
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar or array output; 3 inputs
- **Source:** [`verus/src/kernels.rs:L472`](../../verus/src/kernels.rs#L472) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_profile_poisson_gamma_lite`

$$
\begin{aligned}
t_{1} &= n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{active\_safe}} + k_{\mathrm{stat}}\right) \\
t_{2} &= n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{zero\_var}} - n_{\mathrm{obs}} - \beta_0 \cdot k_{\mathrm{stat}}\right) + k_{\mathrm{stat}} \cdot n_{\mathrm{zero\_var}} \\
t_{3} &= \max\!\left(t_{2}^2 - 4 \cdot t_{1} \cdot -\left(\beta_0 \cdot k_{\mathrm{stat}} \cdot n_{\mathrm{zero\_var}}\right), 0\right) \\
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{1}{2} \cdot \left(-t_{2} + \sqrt{t_{3}}\right)}{t_{1}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{3} \le 0$, guarded term returns $0$ (AD-safe)
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 6 inputs
- **Source:** [`verus/src/kernels.rs:L492`](../../verus/src/kernels.rs#L492) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_profile_poisson_normal_mult_lite`

$$
\begin{aligned}
t_{1} &= n_{\mathrm{active\_safe}}^2 - k_{\mathrm{stat}} \cdot \beta_0 \cdot n_{\mathrm{active\_safe}} + k_{\mathrm{stat}} \cdot n_{\mathrm{zero\_var}} \\
t_{2} &= \max\!\left(t_{1}^2 - 4 \cdot k_{\mathrm{stat}} \cdot n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{zero\_var}} - n_{\mathrm{obs}}\right) - k_{\mathrm{stat}} \cdot \beta_0 \cdot n_{\mathrm{zero\_var}}\right), 0\right) \\
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{1}{2} \cdot \left(-t_{1} + \sqrt{t_{2}}\right)}{k_{\mathrm{stat}} \cdot n_{\mathrm{active\_safe}}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{2} \le 0$, guarded term returns $0$ (AD-safe)
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 6 inputs
- **Source:** [`verus/src/kernels.rs:L531`](../../verus/src/kernels.rs#L531) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_profile_poisson_normal_mult_full`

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
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 5 inputs
- **Source:** [`verus/src/kernels.rs:L571`](../../verus/src/kernels.rs#L571) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_profile_poisson_normal_add_lite`

$$
\begin{aligned}
t_{1} &= \mathrm{varbeta} + {n_{\mathrm{exp}}}_{\mathrm{profile}} - \mathrm{sbeta} \cdot \beta_0 \\
t_{2} &= \max\!\left(t_{1}^2 - 4 \cdot \mathrm{sbeta} \cdot \left(\mathrm{sbeta} \cdot \left({n_{\mathrm{exp}}}_{\mathrm{profile}} - n_{\mathrm{obs}}\right) - {n_{\mathrm{exp}}}_{\mathrm{profile}} \cdot \beta_0\right), 0\right) \\
f({n_{\mathrm{exp}}}_{\mathrm{profile}}, n_{\mathrm{obs}}, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) &= \begin{cases} \beta_0, & \mathrm{varbeta} = 0 \\ \frac{\frac{1}{2} \cdot \left(-t_{1} + \sqrt{t_{2}}\right)}{\mathrm{sbeta}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{2} \le 0$, guarded term returns $0$ (AD-safe); when $\mathrm{varbeta} = 0$, guarded term returns $1$ (AD-safe)
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 5 inputs
- **Source:** [`verus/src/kernels.rs:L617`](../../verus/src/kernels.rs#L617) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_profile_poisson_normal_add_full`

$$
\begin{aligned}
t_{1} &= \sum \left(\mathrm{varbeta} - \mathrm{sbeta} \cdot \beta_0 - \mathrm{norm}_{\mathrm{profile}}\right) \\
t_{2} &= \max\!\left(t_{1}^2 - 4 \cdot -n_{\mathrm{obs}} \cdot \sum \left(\mathrm{varbeta}\right), 0\right) \\
t_{3} &= \frac{\frac{1}{2} \cdot \left(-t_{1} + \sqrt{t_{2}}\right)}{1} \\
f(\mathrm{norm}_{\mathrm{profile}}, n_{\mathrm{obs}}, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) &= \beta_0 + \left(\frac{n_{\mathrm{obs}}}{t_{3}} - 1\right) \cdot \mathrm{sbeta}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{3} \le 0$, guarded term returns $0$ (AD-safe); when $n_{\mathrm{obs}} \le 0$, guarded term returns $0$ (AD-safe); when $t_{2} \le 0$, guarded term returns $0$ (AD-safe)
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 5 inputs
- **Source:** [`verus/src/kernels.rs:L656`](../../verus/src/kernels.rs#L656) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_profile_chisq_gamma_lite`

$$
\begin{aligned}
t_{1} &= n_{\mathrm{active\_safe}}^2 \\
t_{2} &= k_{\mathrm{stat}} \cdot \sigma_{\mathrm{obs}}^2 + \left(n_{\mathrm{zero\_var}} - n_{\mathrm{obs}}\right) \cdot n_{\mathrm{active\_safe}} \\
t_{3} &= \max\!\left(t_{2}^2 - 4 \cdot t_{1} \cdot -\left(k_{\mathrm{stat}} \cdot \sigma_{\mathrm{obs}}^2 \cdot \beta_0\right), 0\right) \\
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{1}{2} \cdot \left(-t_{2} + \sqrt{t_{3}}\right)}{t_{1}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{3} \le 0$, guarded term returns $0$ (AD-safe)
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 7 inputs
- **Source:** [`verus/src/kernels.rs:L697`](../../verus/src/kernels.rs#L697) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_profile_chisq_normal_mult_lite`

$$
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) = \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{\left(n_{\mathrm{obs}} - n_{\mathrm{zero\_var}}\right) \cdot n_{\mathrm{active\_safe}}}{\sigma_{\mathrm{obs}}^2} + k_{\mathrm{stat}} \cdot \beta_0}{k_{\mathrm{stat}} + \frac{n_{\mathrm{active\_safe}}^2}{\sigma_{\mathrm{obs}}^2}}, & \text{otherwise} \end{cases}
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 7 inputs
- **Source:** [`verus/src/kernels.rs:L737`](../../verus/src/kernels.rs#L737) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_profile_chisq_normal_mult_full`

$$
\begin{aligned}
t_{1} &= \sum \left(\begin{cases} 0, & \mathrm{betamask} \\ \frac{\mathrm{norm}_{\mathrm{profile}}^2}{k_{\mathrm{stat}}}, & \text{otherwise} \end{cases}\right) \\
f(\mathrm{norm}_{\mathrm{profile}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, k_{\mathrm{stat}}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \beta_0 + \frac{\left(\frac{n_{\mathrm{obs}} - \frac{\frac{n_{\mathrm{obs}}}{\sigma_{\mathrm{obs}}^2} \cdot t_{1} + \sum \left(\mathrm{norm}_{\mathrm{profile}} \cdot \beta_0\right)}{1 + \frac{t_{1}}{\sigma_{\mathrm{obs}}^2}}}{\sigma_{\mathrm{obs}}^2}\right) \cdot \mathrm{norm}_{\mathrm{profile}}}{k_{\mathrm{stat}}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 6 inputs
- **Source:** [`verus/src/kernels.rs:L778`](../../verus/src/kernels.rs#L778) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_profile_chisq_normal_add_lite`

$$
f({n_{\mathrm{exp}}}_{\mathrm{profile}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) = \frac{\mathrm{sbeta} \cdot \left(n_{\mathrm{obs}} - {n_{\mathrm{exp}}}_{\mathrm{profile}}\right) + \sigma_{\mathrm{obs}}^2 \cdot \beta_0}{\sigma_{\mathrm{obs}}^2 + \mathrm{varbeta}}
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 6 inputs
- **Source:** [`verus/src/kernels.rs:L825`](../../verus/src/kernels.rs#L825) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_profile_chisq_normal_add_full`

$$
\begin{aligned}
t_{1} &= \frac{\sum \left(\mathrm{varbeta}\right)}{\sigma_{\mathrm{obs}}^2} \\
f({n_{\mathrm{exp}}}_{\mathrm{profile}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) &= \beta_0 - \mathrm{sbeta} \cdot \left(\frac{{n_{\mathrm{exp}}}_{\mathrm{profile}} + \frac{\sum \left(\mathrm{sbeta} \cdot \beta_0\right) + t_{1} \cdot \left(n_{\mathrm{obs}} - {n_{\mathrm{exp}}}_{\mathrm{profile}}\right)}{1 + t_{1}} - n_{\mathrm{obs}}}{\sigma_{\mathrm{obs}}^2}\right)
\end{aligned}
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 6 inputs
- **Source:** [`verus/src/kernels.rs:L858`](../../verus/src/kernels.rs#L858) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_lbeta_gamma_reduced`

$$
f(\beta, \beta_0, lb0, k_{\mathrm{stat}}) = \sum \left(k_{\mathrm{stat}} \cdot \left(\beta - \beta_0\right) - k_{\mathrm{stat}} \cdot \beta_0 \cdot \left(\ln\!\left(\beta\right) - lb0\right)\right)
$$

- **Edge-case / AD guards:** when $\beta_0 = 0$, guarded term returns $1$ (AD-safe)
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 4 inputs
- **Source:** [`verus/src/kernels.rs:L900`](../../verus/src/kernels.rs#L900) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_lbeta_normal_mult`

$$
f(\beta, \beta_0, k_{\mathrm{stat}}, \mathrm{betamask}) = \sum \left(\begin{cases} 0, & \mathrm{betamask} \\ \frac{1}{2} \cdot \left(\beta - \beta_0\right)^2 \cdot k_{\mathrm{stat}}, & \text{otherwise} \end{cases}\right)
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 4 inputs
- **Source:** [`verus/src/kernels.rs:L931`](../../verus/src/kernels.rs#L931) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `bb_lbeta_normal_add_reduced`

$$
f(\beta, \beta_0) = \sum \left(\frac{1}{2} \cdot \left(\beta - \beta_0\right)^2\right)
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 2 inputs
- **Source:** [`verus/src/kernels.rs:L963`](../../verus/src/kernels.rs#L963) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## Systematic Morphing & Expected Yields

> **Measured parity:** Sparse/dense systematic packing matches dense TF2 table bit-for-bit (commit `6da9753`)

**Symbols:** $\theta$: Nuisance parameter vector · $m_{\theta\alpha}$: Asymmetric morphing nuisance vector · $r_{\mathrm{norm}}$: Nominal process normalization scaling

### `rabbit_half_mthetaalpha`
*C^2 asymmetric RabbitHalf hinge.*

$$
\begin{aligned}
t_{1} &= \left(2 \cdot \theta\right)^2 \\
f(\theta) &= \mathrm{concatenate}\!\left(\left[\theta,\; \theta \cdot \operatorname{clip}\!\left(\frac{1}{8} \cdot 2 \cdot \theta \cdot \left(t_{1} \cdot \left(3 \cdot t_{1} - 10\right) + 15\right), -1, 1\right)\right]\right)
\end{aligned}
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 1 inputs
- **Source:** [`verus/src/kernels.rs:L121`](../../verus/src/kernels.rs#L121) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `expected_norm_dense_log_normal`

$$
f(\mathrm{norm}_{\mathrm{dense}}, \mathrm{logk}_{\mathrm{2d}}, m_{\theta\alpha}, r_{\mathrm{norm}}, nb, \mathrm{nproc}) = \mathrm{norm}_{\mathrm{dense}}\left[0:nb\right] \cdot \exp\!\left(\operatorname{clip}\!\left(\operatorname{reshape}\!\left(\mathrm{logk}_{\mathrm{2d}} \, m_{\theta\alpha},\; \left[nb,\; \mathrm{nproc}\right]\right), -500, 500\right)\right) \cdot r_{\mathrm{norm}}
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 6 inputs
- **Source:** [`verus/src/kernels.rs:L160`](../../verus/src/kernels.rs#L160) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `expected_norm_dense_normal`

$$
f(\mathrm{norm}_{\mathrm{dense}}, \mathrm{logk}_{\mathrm{2d}}, m_{\theta\alpha}, r_{\mathrm{norm}}, nb, \mathrm{nproc}) = \left(\mathrm{norm}_{\mathrm{dense}}\left[0:nb\right] + \operatorname{reshape}\!\left(\mathrm{logk}_{\mathrm{2d}} \, m_{\theta\alpha},\; \left[nb,\; \mathrm{nproc}\right]\right)\right) \cdot r_{\mathrm{norm}}
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 6 inputs
- **Source:** [`verus/src/kernels.rs:L189`](../../verus/src/kernels.rs#L189) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `expected_norm_sparse_log_normal`

$$
f(\mathrm{norm}_{\mathrm{vals}}, \mathrm{norm}_{\mathrm{rows}}, \mathrm{norm}_{\mathrm{cols}}, lk_{\mathrm{vals}}, lk_{\mathrm{rows}}, lk_{\mathrm{cols}}, m_{\theta\alpha}, r_{\mathrm{norm}}, \mathrm{nnz}_{\mathrm{norm}}, \mathrm{nbinsfull}, \mathrm{nproc}, nb) = \operatorname{scatter\_add}\!\left(\mathrm{norm}_{\mathrm{vals}} \cdot \exp\!\left(\operatorname{clip}\!\left(\operatorname{scatter\_add}\!\left(lk_{\mathrm{vals}} \cdot m_{\theta\alpha}\left[lk_{\mathrm{cols}}\right] \to [lk_{\mathrm{rows}}]\right), -500, 500\right)\right) \to [\mathrm{norm}_{\mathrm{rows}}, \mathrm{norm}_{\mathrm{cols}}]\right)\left[0:nb\right] \cdot r_{\mathrm{norm}}
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 12 inputs
- **Source:** [`verus/src/kernels.rs:L217`](../../verus/src/kernels.rs#L217) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `expected_norm_sparse_normal`

$$
f(\mathrm{norm}_{\mathrm{vals}}, \mathrm{norm}_{\mathrm{rows}}, \mathrm{norm}_{\mathrm{cols}}, lk_{\mathrm{vals}}, lk_{\mathrm{rows}}, lk_{\mathrm{cols}}, m_{\theta\alpha}, r_{\mathrm{norm}}, \mathrm{nnz}_{\mathrm{norm}}, \mathrm{nbinsfull}, \mathrm{nproc}, nb) = \operatorname{scatter\_add}\!\left(\mathrm{norm}_{\mathrm{vals}} + \operatorname{scatter\_add}\!\left(lk_{\mathrm{vals}} \cdot m_{\theta\alpha}\left[lk_{\mathrm{cols}}\right] \to [lk_{\mathrm{rows}}]\right) \to [\mathrm{norm}_{\mathrm{rows}}, \mathrm{norm}_{\mathrm{cols}}]\right)\left[0:nb\right] \cdot r_{\mathrm{norm}}
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 12 inputs
- **Source:** [`verus/src/kernels.rs:L259`](../../verus/src/kernels.rs#L259) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## Likelihoods & Nuisance Constraints

> **Measured parity:** Baker-Cousins saturated NLL matches TF2 to 1e-12; delta m_W = 1.4e-5 MeV (commit `6da9753`)

**Symbols:** $n_{\mathrm{exp}}$: Expected bin yield · $n_{\mathrm{obs}}$: Observed bin count · $\sigma_{\mathrm{obs}}^2$: Observed bin variance · $x_{\mathrm{phys}}$: Constrained physical nuisance parameter · $x_0$: Nominal (prior mean) nuisance value · $w_c$: Constraint weight (inverse prior variance) · $\nu$: Degrees of freedom ($\nu > 0$)

### `poisson_saturated_nll`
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
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 2 inputs
- **Source:** [`verus/src/kernels.rs:L304`](../../verus/src/kernels.rs#L304) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `chisq_nll`

$$
f(n_{\mathrm{exp}}, n_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2) = \frac{1}{2} \cdot \sum \left(\frac{\left(n_{\mathrm{exp}} - n_{\mathrm{obs}}\right)^2}{\sigma_{\mathrm{obs}}^2}\right)
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 3 inputs
- **Source:** [`verus/src/kernels.rs:L348`](../../verus/src/kernels.rs#L348) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `covariance_nll`

$$
f(n_{\mathrm{exp}}, n_{\mathrm{obs}}, \mathrm{data}_{\mathrm{cov\_inv}}) = \frac{1}{2} \cdot \mathrm{einsum}\!\left(i,ij,j->, n_{\mathrm{exp}} - n_{\mathrm{obs}}, \mathrm{data}_{\mathrm{cov\_inv}}, n_{\mathrm{exp}} - n_{\mathrm{obs}}\right)
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 3 inputs
- **Source:** [`verus/src/kernels.rs:L373`](../../verus/src/kernels.rs#L373) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `gaussian_constraint_nll`

$$
f(x_{\mathrm{phys}}, x_0, w_c) = \frac{1}{2} \cdot \sum \left(w_c \cdot \left(x_{\mathrm{phys}} - x_0\right)^2\right)
$$

- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 3 inputs
- **Source:** [`verus/src/kernels.rs:L396`](../../verus/src/kernels.rs#L396) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `gaussian_constraint_full_offset`

$$
f(w_c) = \sum \left(\frac{1}{2} \cdot \left(1.83788 - \ln\!\left(w_c\right)\right)\right)
$$

- **Edge-case / AD guards:** when $w_c \le 0$, guarded term returns $0$ (AD-safe)
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 1 inputs
- **Source:** [`verus/src/kernels.rs:L424`](../../verus/src/kernels.rs#L424) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `student_t_constraint_nll`
*heavy-tailed Student-t nuisance constraint penalty.*

$$
f(x_{\mathrm{phys}}, x_0, w_c, \nu) = \frac{1}{2} \cdot \sum \left(w_c \cdot \left(\nu + 1\right) \cdot \ln\!\left(1 + \frac{\left(x_{\mathrm{phys}} - x_0\right)^2}{\nu}\right)\right)
$$

- **Edge-case / AD guards:** when $\nu \le 0$, guarded term returns $0$ (AD-safe)
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; scalar output; 4 inputs
- **Source:** [`verus/src/kernels.rs:L1041`](../../verus/src/kernels.rs#L1041) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

## Parameter Impacts

> **Measured parity:** Global & nuisance impacts match TF2 on CMS W-mass fits (commit `6da9753`)

**Symbols:** $w_{c,s}$: Subset constraint weights · $w_c$: Constraint weight (inverse prior variance)

### `global_impacts_x0`

$$
\begin{aligned}
t_{1} &= \max\!\left(w_{c,s}, 0\right) \\
f(\mathrm{cov}_{\mathrm{t\_systs}}, w_{c,s}) &= \mathrm{cov}_{\mathrm{t\_systs}} \cdot \sqrt{t_{1}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, guarded term returns $0$ (AD-safe)
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 2 inputs
- **Source:** [`verus/src/kernels.rs:L990`](../../verus/src/kernels.rs#L990) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`

### `global_impacts_data_stat_rem`

$$
\begin{aligned}
t_{1} &= \max\!\left(\sigma_{\mathrm{tot}}^2 - \sum \left(\mathrm{cov}_{\mathrm{t}}^2 \cdot w_c\right) - \sigma_{\mathrm{BB}}^2, 0\right) \\
f(\sigma_{\mathrm{tot}}^2, \mathrm{cov}_{\mathrm{t}}, w_c, \sigma_{\mathrm{BB}}^2) &= \sqrt{t_{1}}
\end{aligned}
$$

- **Edge-case / AD guards:** when $t_{1} \le 0$, guarded term returns $0$ (AD-safe)
- **Proved:** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 4 inputs
- **Source:** [`verus/src/kernels.rs:L1009`](../../verus/src/kernels.rs#L1009) · tests: `tests/fuzz_rabbit_adversarial.py::test_adversarial_matrix_cov_modes_debias_and_impacts`, `tests/fuzz_rabbit_adversarial.py::test_global_impacts_hard_error_zero_silent_fallback`
