[← Back to Verification Summary](../README.md)

# Systematic Morphing & Expected Yields — `Rabbit (Profile Likelihood Fits)`

> **7 Verus-emitted formulas** (`_verified_kernels.py`). Verus proves structural IR well-formedness and byte-checked code generation; physics correctness and gradients are verified numerically by `hepqual`.
> **Recorded parity note:** Sparse/dense systematic packing matches dense TF2 table bit-for-bit (topic-level snapshot, commit `6da9753`)

**Symbols:** $\theta$: Nuisance parameter vector · $m_{\theta\alpha}$: Asymmetric morphing nuisance vector · $r_{\mathrm{norm}}$: Nominal process normalization scaling

## `rabbit_half_mthetaalpha`
*C^2 asymmetric RabbitHalf hinge.*

$$
\begin{aligned}
t_{1} &= \left(2 \cdot \theta\right)^2 \\
f(\theta) &= \mathrm{concatenate}\!\left(\left[\theta,\; \theta \cdot \operatorname{clip}\!\left(\frac{1}{8} \cdot 2 \cdot \theta \cdot \left(t_{1} \cdot \left(3 \cdot t_{1} - 10\right) + 15\right), -1, 1\right)\right]\right)
\end{aligned}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 1 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_rabbit_half_mthetaalpha`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `expected_norm_dense_log_normal`

$$
f(\mathrm{norm}_{\mathrm{dense}}, \mathrm{logk}_{\mathrm{2d}}, m_{\theta\alpha}, r_{\mathrm{norm}}, nb, \mathrm{nproc}) = \mathrm{norm}_{\mathrm{dense}}\left[0:nb\right] \cdot \exp\!\left(\operatorname{clip}\!\left(\operatorname{reshape}\!\left(\mathrm{logk}_{\mathrm{2d}} \, m_{\theta\alpha},\; \left[nb,\; \mathrm{nproc}\right]\right), -500, 500\right)\right) \cdot r_{\mathrm{norm}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 6 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_expected_norm_dense_log_normal`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `expected_norm_dense_normal`

$$
f(\mathrm{norm}_{\mathrm{dense}}, \mathrm{logk}_{\mathrm{2d}}, m_{\theta\alpha}, r_{\mathrm{norm}}, nb, \mathrm{nproc}) = \left(\mathrm{norm}_{\mathrm{dense}}\left[0:nb\right] + \operatorname{reshape}\!\left(\mathrm{logk}_{\mathrm{2d}} \, m_{\theta\alpha},\; \left[nb,\; \mathrm{nproc}\right]\right)\right) \cdot r_{\mathrm{norm}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 6 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_expected_norm_dense_normal`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `expected_norm_sparse_log_normal`

$$
f(\mathrm{norm}_{\mathrm{vals}}, \mathrm{norm}_{\mathrm{rows}}, \mathrm{norm}_{\mathrm{cols}}, lk_{\mathrm{vals}}, lk_{\mathrm{rows}}, lk_{\mathrm{cols}}, m_{\theta\alpha}, r_{\mathrm{norm}}, \mathrm{nnz}_{\mathrm{norm}}, \mathrm{nbinsfull}, \mathrm{nproc}, nb) = \operatorname{scatter\_add}\!\left(\mathrm{norm}_{\mathrm{vals}} \cdot \exp\!\left(\operatorname{clip}\!\left(\operatorname{scatter\_add}\!\left(lk_{\mathrm{vals}} \cdot m_{\theta\alpha}\left[lk_{\mathrm{cols}}\right] \to [lk_{\mathrm{rows}}]\right), -500, 500\right)\right) \to [\mathrm{norm}_{\mathrm{rows}}, \mathrm{norm}_{\mathrm{cols}}]\right)\left[0:nb\right] \cdot r_{\mathrm{norm}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 12 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_expected_norm_sparse_log_normal`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `expected_norm_sparse_normal`

$$
f(\mathrm{norm}_{\mathrm{vals}}, \mathrm{norm}_{\mathrm{rows}}, \mathrm{norm}_{\mathrm{cols}}, lk_{\mathrm{vals}}, lk_{\mathrm{rows}}, lk_{\mathrm{cols}}, m_{\theta\alpha}, r_{\mathrm{norm}}, \mathrm{nnz}_{\mathrm{norm}}, \mathrm{nbinsfull}, \mathrm{nproc}, nb) = \operatorname{scatter\_add}\!\left(\mathrm{norm}_{\mathrm{vals}} + \operatorname{scatter\_add}\!\left(lk_{\mathrm{vals}} \cdot m_{\theta\alpha}\left[lk_{\mathrm{cols}}\right] \to [lk_{\mathrm{rows}}]\right) \to [\mathrm{norm}_{\mathrm{rows}}, \mathrm{norm}_{\mathrm{cols}}]\right)\left[0:nb\right] \cdot r_{\mathrm{norm}}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; mat2d array output; 12 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_expected_norm_sparse_normal`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `rabbit_half_hinge_d1`
*exact C^1 derivative `f'(theta)` of `RabbitHalf` hinge.*

$$
f(\theta) = \begin{cases} \theta \cdot \left(\frac{15}{2} + \theta^2 \cdot \left(-40 + 72 \cdot \theta^2\right)\right), & \left|\theta\right| < \frac{1}{2} \\ \begin{cases} 1, & \theta \ge 0 \\ -1, & \text{otherwise} \end{cases}, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 1 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_rabbit_half_hinge_d1`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`

## `rabbit_half_hinge_d2`
*exact C^2 2nd derivative `f''(theta)` of `RabbitHalf` hinge.*

$$
f(\theta) = \begin{cases} \frac{15}{2} + \theta^2 \cdot \left(-120 + 360 \cdot \theta^2\right), & \left|\theta\right| < \frac{1}{2} \\ 0, & \text{otherwise} \end{cases}
$$

- **Structurally proved (Verus):** AD-safe (finite value and reverse-mode gradient on all inputs); well-scoped IR and valid op arity; vec1d array output; 1 inputs
- **Navigate:** [`verus_jax/src/kernels.rs::build_rabbit_half_hinge_d2`](../../../../engine/fit/verus_jax/src/kernels.rs) · tests: `tests/test_direct_hessian_and_sat_reuse.py::test_seed_fit_hess_from_exact_parity_and_fail_closed_refusals`, `tests/test_wremnants_bridge_and_packaging.py::test_certify_cli_exits_nonzero_on_parity_failure`
