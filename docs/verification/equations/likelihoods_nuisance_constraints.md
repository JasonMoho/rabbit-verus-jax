[← Back to Verification Summary](../README.md) · [All Equation Topics](README.md)

# Likelihoods & Nuisance Constraints

> **5 verified formulas** rendered directly from `_verified_kernels.py`.
> **Build byte-check:** PASS (`emit_rabbit_jax --check` matched `_verified_kernels.py` byte-for-byte)
> **Measured parity vs. original:** Baker-Cousins saturated NLL matches TF2 to 1e-12; delta m_W = 1.4e-5 MeV (commit `6da9753`)

## Symbols Used on This Page

| Symbol | Meaning | Units |
| :---: | :--- | :---: |
| $\mathrm{nexp}$ | Expected bin yield | events |
| $\mathrm{nobs}$ | Observed bin count | events |
| $\mathrm{varnobs}$ | Observed bin variance | events$^2$ |

## Formulas on This Page

| Formula | Summary |
| :--- | :--- |
| [`poisson_saturated_nll`](#poisson_saturated_nll) | — |
| [`chisq_nll`](#chisq_nll) | — |
| [`covariance_nll`](#covariance_nll) | — |
| [`gaussian_constraint_nll`](#gaussian_constraint_nll) | — |
| [`gaussian_constraint_full_offset`](#gaussian_constraint_full_offset) | — |

### `poisson_saturated_nll`

$$
\begin{aligned}
t_{1} &= \begin{cases} \max\!\left(\mathrm{nexp}, 1e-300\right), & \mathrm{nobs} > 0 \\ 1, & \text{otherwise} \end{cases} \\
t_{2} &= t_{1} - \begin{cases} \mathrm{nobs}, & \mathrm{nobs} > 0 \\ 1, & \text{otherwise} \end{cases} \\
t_{3} &= \frac{t_{2}}{\begin{cases} \mathrm{nobs}, & \mathrm{nobs} > 0 \\ 1, & \text{otherwise} \end{cases}} \\
t_{4} &= \neg\left(\left|t_{3}\right| < 0.0001\right) \\
f(\mathrm{nexp}, \mathrm{nobs}) &= \sum \left(\begin{cases} \begin{cases} \mathrm{nobs} \cdot t_{3}^2 \cdot \left(\frac{1}{2} - t_{3} \cdot \left(\frac{1}{3} - t_{3} \cdot \left(\frac{1}{4} - t_{3} \cdot \left(\frac{1}{5} - t_{3} \cdot \frac{1}{6}\right)\right)\right)\right), & \left|t_{3}\right| < 0.0001 \\ t_{2} - \mathrm{nobs} \cdot \left(\ln\!\left(\begin{cases} t_{1}, & t_{4} \\ 1, & \text{otherwise} \end{cases}\right) - \ln\!\left(\begin{cases} \mathrm{nobs}, & t_{4} \\ 1, & \text{otherwise} \end{cases}\right)\right), & \text{otherwise} \end{cases}, & \mathrm{nobs} > 0 \\ \mathrm{nexp}, & \text{otherwise} \end{cases}\right)
\end{aligned}
$$

### `chisq_nll`

$$
f(\mathrm{nexp}, \mathrm{nobs}, \mathrm{varnobs}) = \frac{1}{2} \cdot \sum \left(\frac{\mathrm{square}\!\left(\mathrm{nexp} - \mathrm{nobs}\right)}{\mathrm{varnobs}}\right)
$$

### `covariance_nll`

$$
f(\mathrm{nexp}, \mathrm{nobs}, \mathrm{data}_{\mathrm{cov\_inv}}) = \frac{1}{2} \cdot \mathrm{einsum}\!\left(i,ij,j->, \mathrm{nexp} - \mathrm{nobs}, \mathrm{data}_{\mathrm{cov\_inv}}, \mathrm{nexp} - \mathrm{nobs}\right)
$$

### `gaussian_constraint_nll`

$$
f(x_{\mathrm{phys}}, x0, cw) = \frac{1}{2} \cdot \sum \left(cw \cdot \mathrm{square}\!\left(x_{\mathrm{phys}} - x0\right)\right)
$$

### `gaussian_constraint_full_offset`

$$
f(cw) = \sum \left(\begin{cases} \frac{1}{2} \cdot \left(1.83788 - \ln\!\left(cw\right)\right), & cw > 0 \\ 0, & \text{otherwise} \end{cases}\right)
$$
