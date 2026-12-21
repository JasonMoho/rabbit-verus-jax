[← Back to Verification Summary](../README.md) · [All Equation Topics](README.md)

# Barlow–Beeston Bin-by-Bin Uncertainties

> **15 verified formulas** rendered directly from `_verified_kernels.py`.
> **Build byte-check:** PASS (`emit_rabbit_jax --check` matched `_verified_kernels.py` byte-for-byte)
> **Measured parity vs. original:** KKT optimality proved; matches TF2 lite/full fits across 18k bins (commit `6da9753`)

## Symbols Used on This Page

| Symbol | Meaning | Units |
| :---: | :--- | :---: |
| $\mathrm{nobs}$ | Observed bin count | events |
| $\beta_0$ | 1-loop QCD $\beta$-function coefficient (or $2 e^{-\gamma_E}$) | — |
| $\mathrm{varnobs}$ | Observed bin variance | events$^2$ |

## Formulas on This Page

| Formula | Summary |
| :--- | :--- |
| [`solve_quad_eq`](#solve_quad_eq) | — |
| [`gamma_full_beta`](#gamma_full_beta) | — |
| [`bb_profile_poisson_gamma_lite`](#bb_profile_poisson_gamma_lite) | — |
| [`bb_profile_poisson_normal_mult_lite`](#bb_profile_poisson_normal_mult_lite) | — |
| [`bb_profile_poisson_normal_mult_full`](#bb_profile_poisson_normal_mult_full) | — |
| [`bb_profile_poisson_normal_add_lite`](#bb_profile_poisson_normal_add_lite) | — |
| [`bb_profile_poisson_normal_add_full`](#bb_profile_poisson_normal_add_full) | — |
| [`bb_profile_chisq_gamma_lite`](#bb_profile_chisq_gamma_lite) | — |
| [`bb_profile_chisq_normal_mult_lite`](#bb_profile_chisq_normal_mult_lite) | — |
| [`bb_profile_chisq_normal_mult_full`](#bb_profile_chisq_normal_mult_full) | — |
| [`bb_profile_chisq_normal_add_lite`](#bb_profile_chisq_normal_add_lite) | — |
| [`bb_profile_chisq_normal_add_full`](#bb_profile_chisq_normal_add_full) | — |
| [`bb_lbeta_gamma_reduced`](#bb_lbeta_gamma_reduced) | — |
| [`bb_lbeta_normal_mult`](#bb_lbeta_normal_mult) | — |
| [`bb_lbeta_normal_add_reduced`](#bb_lbeta_normal_add_reduced) | — |

### `solve_quad_eq`

$$
\begin{aligned}
t_{1} &= \max\!\left(\mathrm{square}\!\left(b\right) - 4 \cdot a \cdot c, 0\right) \\
f(a, b, c) &= \frac{\frac{1}{2} \cdot \left(-b + \begin{cases} \sqrt{t_{1}}, & t_{1} > 0 \\ 0, & \text{otherwise} \end{cases}\right)}{a}
\end{aligned}
$$

### `gamma_full_beta`

$$
f(\mathrm{kstat}, beta0, \mathrm{den}) = \frac{\mathrm{kstat} \cdot beta0}{\begin{cases} \mathrm{den}, & beta0 \neq 0 \\ 1, & \text{otherwise} \end{cases}}
$$

### `bb_profile_poisson_gamma_lite`

$$
\begin{aligned}
t_{1} &= n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{active\_safe}} + \mathrm{kstat}\right) \\
t_{2} &= n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{zero\_var}} - \mathrm{nobs} - \beta_0 \cdot \mathrm{kstat}\right) + \mathrm{kstat} \cdot n_{\mathrm{zero\_var}} \\
t_{3} &= \max\!\left(\mathrm{square}\!\left(t_{2}\right) - 4 \cdot t_{1} \cdot -\left(\beta_0 \cdot \mathrm{kstat} \cdot n_{\mathrm{zero\_var}}\right), 0\right) \\
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, \mathrm{nobs}, \mathrm{kstat}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{1}{2} \cdot \left(-t_{2} + \begin{cases} \sqrt{t_{3}}, & t_{3} > 0 \\ 0, & \text{otherwise} \end{cases}\right)}{t_{1}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

### `bb_profile_poisson_normal_mult_lite`

$$
\begin{aligned}
t_{1} &= \mathrm{square}\!\left(n_{\mathrm{active\_safe}}\right) - \mathrm{kstat} \cdot \beta_0 \cdot n_{\mathrm{active\_safe}} + \mathrm{kstat} \cdot n_{\mathrm{zero\_var}} \\
t_{2} &= \max\!\left(\mathrm{square}\!\left(t_{1}\right) - 4 \cdot \mathrm{kstat} \cdot n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{active\_safe}} \cdot \left(n_{\mathrm{zero\_var}} - \mathrm{nobs}\right) - \mathrm{kstat} \cdot \beta_0 \cdot n_{\mathrm{zero\_var}}\right), 0\right) \\
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, \mathrm{nobs}, \mathrm{kstat}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{1}{2} \cdot \left(-t_{1} + \begin{cases} \sqrt{t_{2}}, & t_{2} > 0 \\ 0, & \text{otherwise} \end{cases}\right)}{\mathrm{kstat} \cdot n_{\mathrm{active\_safe}}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

### `bb_profile_poisson_normal_mult_full`

$$
\begin{aligned}
t_{1} &= \begin{cases} 0, & \mathrm{betamask} \\ \frac{\mathrm{square}\!\left(\mathrm{norm}_{\mathrm{profile}}\right)}{\mathrm{kstat}}, & \text{otherwise} \end{cases} \\
t_{2} &= \sum \left(t_{1} - \beta_0 \cdot \mathrm{norm}_{\mathrm{profile}}\right) \\
t_{3} &= \max\!\left(\mathrm{square}\!\left(t_{2}\right) - 4 \cdot -\mathrm{nobs} \cdot \sum \left(t_{1}\right), 0\right) \\
t_{4} &= \frac{\frac{1}{2} \cdot \left(-t_{2} + \begin{cases} \sqrt{t_{3}}, & t_{3} > 0 \\ 0, & \text{otherwise} \end{cases}\right)}{1} \\
f(\mathrm{norm}_{\mathrm{profile}}, \mathrm{nobs}, \mathrm{kstat}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \beta_0 + \frac{\left(\begin{cases} \begin{cases} \frac{\mathrm{nobs}}{t_{4}}, & t_{4} > 0 \\ 0, & \text{otherwise} \end{cases}, & \mathrm{nobs} > 0 \\ 0, & \text{otherwise} \end{cases} - 1\right)\left[Ellipsis, None\right] \cdot \mathrm{norm}_{\mathrm{profile}}}{\mathrm{kstat}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

### `bb_profile_poisson_normal_add_lite`

$$
\begin{aligned}
t_{1} &= \mathrm{varbeta} + \mathrm{nexp}_{\mathrm{profile}} - \mathrm{sbeta} \cdot \beta_0 \\
t_{2} &= \max\!\left(\mathrm{square}\!\left(t_{1}\right) - 4 \cdot \begin{cases} 1, & \mathrm{varbeta} = 0 \\ \mathrm{sbeta}, & \text{otherwise} \end{cases} \cdot \left(\mathrm{sbeta} \cdot \left(\mathrm{nexp}_{\mathrm{profile}} - \mathrm{nobs}\right) - \mathrm{nexp}_{\mathrm{profile}} \cdot \beta_0\right), 0\right) \\
f(\mathrm{nexp}_{\mathrm{profile}}, \mathrm{nobs}, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) &= \begin{cases} \beta_0, & \mathrm{varbeta} = 0 \\ \frac{\frac{1}{2} \cdot \left(-t_{1} + \begin{cases} \sqrt{t_{2}}, & t_{2} > 0 \\ 0, & \text{otherwise} \end{cases}\right)}{\mathrm{sbeta}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

### `bb_profile_poisson_normal_add_full`

$$
\begin{aligned}
t_{1} &= \sum \left(\mathrm{varbeta} - \mathrm{sbeta} \cdot \beta_0 - \mathrm{norm}_{\mathrm{profile}}\right) \\
t_{2} &= \max\!\left(\mathrm{square}\!\left(t_{1}\right) - 4 \cdot -\mathrm{nobs} \cdot \sum \left(\mathrm{varbeta}\right), 0\right) \\
t_{3} &= \frac{\frac{1}{2} \cdot \left(-t_{1} + \begin{cases} \sqrt{t_{2}}, & t_{2} > 0 \\ 0, & \text{otherwise} \end{cases}\right)}{1} \\
f(\mathrm{norm}_{\mathrm{profile}}, \mathrm{nobs}, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) &= \beta_0 + \left(\begin{cases} \begin{cases} \frac{\mathrm{nobs}}{t_{3}}, & t_{3} > 0 \\ 0, & \text{otherwise} \end{cases}, & \mathrm{nobs} > 0 \\ 0, & \text{otherwise} \end{cases} - 1\right)\left[Ellipsis, None\right] \cdot \mathrm{sbeta}
\end{aligned}
$$

### `bb_profile_chisq_gamma_lite`

$$
\begin{aligned}
t_{1} &= \mathrm{square}\!\left(n_{\mathrm{active\_safe}}\right) \\
t_{2} &= \mathrm{kstat} \cdot \mathrm{varnobs} + \left(n_{\mathrm{zero\_var}} - \mathrm{nobs}\right) \cdot n_{\mathrm{active\_safe}} \\
t_{3} &= \max\!\left(\mathrm{square}\!\left(t_{2}\right) - 4 \cdot t_{1} \cdot -\left(\mathrm{kstat} \cdot \mathrm{varnobs} \cdot \beta_0\right), 0\right) \\
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, \mathrm{nobs}, \mathrm{varnobs}, \mathrm{kstat}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{1}{2} \cdot \left(-t_{2} + \begin{cases} \sqrt{t_{3}}, & t_{3} > 0 \\ 0, & \text{otherwise} \end{cases}\right)}{t_{1}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

### `bb_profile_chisq_normal_mult_lite`

$$
f(n_{\mathrm{active\_safe}}, n_{\mathrm{zero\_var}}, \mathrm{nobs}, \mathrm{varnobs}, \mathrm{kstat}, \beta_0, \mathrm{betamask}) = \begin{cases} \beta_0, & \mathrm{betamask} \\ \frac{\frac{\left(\mathrm{nobs} - n_{\mathrm{zero\_var}}\right) \cdot n_{\mathrm{active\_safe}}}{\mathrm{varnobs}} + \mathrm{kstat} \cdot \beta_0}{\mathrm{kstat} + \frac{\mathrm{square}\!\left(n_{\mathrm{active\_safe}}\right)}{\mathrm{varnobs}}}, & \text{otherwise} \end{cases}
$$

### `bb_profile_chisq_normal_mult_full`

$$
\begin{aligned}
t_{1} &= \sum \left(\begin{cases} 0, & \mathrm{betamask} \\ \frac{\mathrm{square}\!\left(\mathrm{norm}_{\mathrm{profile}}\right)}{\mathrm{kstat}}, & \text{otherwise} \end{cases}\right) \\
f(\mathrm{norm}_{\mathrm{profile}}, \mathrm{nobs}, \mathrm{varnobs}, \mathrm{kstat}, \beta_0, \mathrm{betamask}) &= \begin{cases} \beta_0, & \mathrm{betamask} \\ \beta_0 + \frac{\left(\frac{\mathrm{nobs} - \frac{\frac{\mathrm{nobs}}{\mathrm{varnobs}} \cdot t_{1} + \sum \left(\mathrm{norm}_{\mathrm{profile}} \cdot \beta_0\right)}{1 + \frac{t_{1}}{\mathrm{varnobs}}}}{\mathrm{varnobs}}\right)\left[Ellipsis, None\right] \cdot \mathrm{norm}_{\mathrm{profile}}}{\mathrm{kstat}}, & \text{otherwise} \end{cases}
\end{aligned}
$$

### `bb_profile_chisq_normal_add_lite`

$$
f(\mathrm{nexp}_{\mathrm{profile}}, \mathrm{nobs}, \mathrm{varnobs}, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) = \frac{\mathrm{sbeta} \cdot \left(\mathrm{nobs} - \mathrm{nexp}_{\mathrm{profile}}\right) + \mathrm{varnobs} \cdot \beta_0}{\mathrm{varnobs} + \mathrm{varbeta}}
$$

### `bb_profile_chisq_normal_add_full`

$$
\begin{aligned}
t_{1} &= \frac{\sum \left(\mathrm{varbeta}\right)}{\mathrm{varnobs}} \\
f(\mathrm{nexp}_{\mathrm{profile}}, \mathrm{nobs}, \mathrm{varnobs}, \mathrm{sbeta}, \mathrm{varbeta}, \beta_0) &= \beta_0 - \mathrm{sbeta} \cdot \left(\frac{\mathrm{nexp}_{\mathrm{profile}} + \frac{\sum \left(\mathrm{sbeta} \cdot \beta_0\right) + t_{1} \cdot \left(\mathrm{nobs} - \mathrm{nexp}_{\mathrm{profile}}\right)}{1 + t_{1}} - \mathrm{nobs}}{\mathrm{varnobs}}\right)\left[Ellipsis, None\right]
\end{aligned}
$$

### `bb_lbeta_gamma_reduced`

$$
f(\beta, \beta_0, lb0, \mathrm{kstat}) = \sum \left(\mathrm{kstat} \cdot \left(\beta - \beta_0\right) - \mathrm{kstat} \cdot \beta_0 \cdot \left(\ln\!\left(\begin{cases} \beta, & \beta_0 \neq 0 \\ 1, & \text{otherwise} \end{cases}\right) - lb0\right)\right)
$$

### `bb_lbeta_normal_mult`

$$
f(\beta, \beta_0, \mathrm{kstat}, \mathrm{betamask}) = \sum \left(\begin{cases} 0, & \mathrm{betamask} \\ \frac{1}{2} \cdot \mathrm{square}\!\left(\beta - \beta_0\right) \cdot \mathrm{kstat}, & \text{otherwise} \end{cases}\right)
$$

### `bb_lbeta_normal_add_reduced`

$$
f(\beta, \beta_0) = \sum \left(\frac{1}{2} \cdot \mathrm{square}\!\left(\beta - \beta_0\right)\right)
$$
