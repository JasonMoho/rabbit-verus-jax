[← Back to Verification Summary](../README.md) · [All Equation Topics](README.md)

# Other Verified Formulas

> **1 verified formulas** rendered directly from `_verified_kernels.py`.
> **Build byte-check:** PASS (`emit_rabbit_jax --check` matched `_verified_kernels.py` byte-for-byte)

## Formulas on This Page

| Formula | Summary |
| :--- | :--- |
| [`student_t_constraint_nll`](#student_t_constraint_nll) | — |

### `student_t_constraint_nll`

$$
f(x_{\mathrm{phys}}, x0, cw, nu) = \frac{1}{2} \cdot \sum \left(cw \cdot \left(nu + 1\right) \cdot \ln\!\left(1 + \begin{cases} \frac{\mathrm{square}\!\left(x_{\mathrm{phys}} - x0\right)}{nu}, & nu > 0 \\ 0, & \text{otherwise} \end{cases}\right)\right)
$$
