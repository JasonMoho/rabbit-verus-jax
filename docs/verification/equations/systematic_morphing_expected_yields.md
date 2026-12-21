[← Back to Verification Summary](../README.md) · [All Equation Topics](README.md)

# Systematic Morphing & Expected Yields

> **5 verified formulas** rendered directly from `_verified_kernels.py`.
> **Build byte-check:** PASS (`emit_rabbit_jax --check` matched `_verified_kernels.py` byte-for-byte)
> **Measured parity vs. original:** Sparse/dense systematic packing matches dense TF2 table bit-for-bit (commit `6da9753`)

## Symbols Used on This Page

| Symbol | Meaning | Units |
| :---: | :--- | :---: |
| $\theta$ | Nuisance parameter vector | — |
| $\mathrm{mta}$ | Asymmetric morphing nuisance vector | — |
| $\mathrm{rnorm}$ | Nominal process normalization scaling | — |

## Formulas on This Page

| Formula | Summary |
| :--- | :--- |
| [`rabbit_half_mthetaalpha`](#rabbit_half_mthetaalpha) | — |
| [`expected_norm_dense_log_normal`](#expected_norm_dense_log_normal) | — |
| [`expected_norm_dense_normal`](#expected_norm_dense_normal) | — |
| [`expected_norm_sparse_log_normal`](#expected_norm_sparse_log_normal) | — |
| [`expected_norm_sparse_normal`](#expected_norm_sparse_normal) | — |

### `rabbit_half_mthetaalpha`

$$
\begin{aligned}
t_{1} &= \left(2 \cdot \theta\right)^2 \\
f(\theta) &= \mathrm{concatenate}\!\left(\left[\theta,\; \theta \cdot \operatorname{clip}\!\left(\frac{1}{8} \cdot 2 \cdot \theta \cdot \left(t_{1} \cdot \left(3 \cdot t_{1} - 10\right) + 15\right), -1, 1\right)\right]\right)
\end{aligned}
$$

### `expected_norm_dense_log_normal`

$$
f(\mathrm{norm}_{\mathrm{dense}}, \mathrm{logk}_{\mathrm{2d}}, \mathrm{mta}, \mathrm{rnorm}, nb, \mathrm{nproc}) = \mathrm{norm}_{\mathrm{dense}}\left[0:nb\right] \cdot \exp\!\left(\operatorname{clip}\!\left(\operatorname{reshape}\!\left(\mathrm{logk}_{\mathrm{2d}} \, \mathrm{mta},\; \left[nb,\; \mathrm{nproc}\right]\right), -500, 500\right)\right) \cdot \mathrm{rnorm}
$$

### `expected_norm_dense_normal`

$$
f(\mathrm{norm}_{\mathrm{dense}}, \mathrm{logk}_{\mathrm{2d}}, \mathrm{mta}, \mathrm{rnorm}, nb, \mathrm{nproc}) = \left(\mathrm{norm}_{\mathrm{dense}}\left[0:nb\right] + \operatorname{reshape}\!\left(\mathrm{logk}_{\mathrm{2d}} \, \mathrm{mta},\; \left[nb,\; \mathrm{nproc}\right]\right)\right) \cdot \mathrm{rnorm}
$$

### `expected_norm_sparse_log_normal`

$$
f(\mathrm{norm}_{\mathrm{vals}}, \mathrm{norm}_{\mathrm{rows}}, \mathrm{norm}_{\mathrm{cols}}, lk_{\mathrm{vals}}, lk_{\mathrm{rows}}, lk_{\mathrm{cols}}, \mathrm{mta}, \mathrm{rnorm}, \mathrm{nnz}_{\mathrm{norm}}, \mathrm{nbinsfull}, \mathrm{nproc}, nb) = \operatorname{scatter\_add}\!\left(\mathrm{norm}_{\mathrm{vals}} \cdot \exp\!\left(\operatorname{clip}\!\left(\operatorname{scatter\_add}\!\left(lk_{\mathrm{vals}} \cdot \mathrm{mta}\left[lk_{\mathrm{cols}}\right] \to [lk_{\mathrm{rows}}]\right), -500, 500\right)\right) \to [\mathrm{norm}_{\mathrm{rows}}, \mathrm{norm}_{\mathrm{cols}}]\right)\left[0:nb\right] \cdot \mathrm{rnorm}
$$

### `expected_norm_sparse_normal`

$$
f(\mathrm{norm}_{\mathrm{vals}}, \mathrm{norm}_{\mathrm{rows}}, \mathrm{norm}_{\mathrm{cols}}, lk_{\mathrm{vals}}, lk_{\mathrm{rows}}, lk_{\mathrm{cols}}, \mathrm{mta}, \mathrm{rnorm}, \mathrm{nnz}_{\mathrm{norm}}, \mathrm{nbinsfull}, \mathrm{nproc}, nb) = \operatorname{scatter\_add}\!\left(\mathrm{norm}_{\mathrm{vals}} + \operatorname{scatter\_add}\!\left(lk_{\mathrm{vals}} \cdot \mathrm{mta}\left[lk_{\mathrm{cols}}\right] \to [lk_{\mathrm{rows}}]\right) \to [\mathrm{norm}_{\mathrm{rows}}, \mathrm{norm}_{\mathrm{cols}}]\right)\left[0:nb\right] \cdot \mathrm{rnorm}
$$
