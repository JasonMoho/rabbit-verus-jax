[← Back to Verification Summary](../README.md) · [All Equation Topics](README.md)

# Parameter Impacts

> **2 verified formulas** rendered directly from `_verified_kernels.py`.
> **Build byte-check:** PASS (`emit_rabbit_jax --check` matched `_verified_kernels.py` byte-for-byte)
> **Measured parity vs. original:** Global & nuisance impacts match TF2 on CMS W-mass fits (commit `6da9753`)

## Formulas on This Page

| Formula | Summary |
| :--- | :--- |
| [`global_impacts_x0`](#global_impacts_x0) | — |
| [`global_impacts_data_stat_rem`](#global_impacts_data_stat_rem) | — |

### `global_impacts_x0`

$$
\begin{aligned}
t_{1} &= \max\!\left(cw_{\mathrm{s}}, 0\right) \\
f(\mathrm{cov}_{\mathrm{t\_systs}}, cw_{\mathrm{s}}) &= \mathrm{cov}_{\mathrm{t\_systs}} \cdot \begin{cases} \sqrt{t_{1}}, & t_{1} > 0 \\ 0, & \text{otherwise} \end{cases}
\end{aligned}
$$

### `global_impacts_data_stat_rem`

$$
\begin{aligned}
t_{1} &= \max\!\left(\mathrm{var}_{\mathrm{tot}} - \sum \left(\mathrm{square}\!\left(\mathrm{cov}_{\mathrm{t}}\right) \cdot cw\right) - \mathrm{var}_{\mathrm{bb}}, 0\right) \\
f(\mathrm{var}_{\mathrm{tot}}, \mathrm{cov}_{\mathrm{t}}, cw, \mathrm{var}_{\mathrm{bb}}) &= \begin{cases} \sqrt{t_{1}}, & t_{1} > 0 \\ 0, & \text{otherwise} \end{cases}
\end{aligned}
$$
