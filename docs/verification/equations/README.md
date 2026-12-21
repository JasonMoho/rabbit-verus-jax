[← Back to Verification Summary](../README.md)

# Verified Physics Equations: `rabbit_jax`

> **28 verified formulas** across **5** topics, rendered automatically from `_verified_kernels.py`.
> **Build byte-check:** PASS (`emit_rabbit_jax --check` matched `_verified_kernels.py` byte-for-byte)
> **Measured parity vs. original:** 18k-bin CMS W-mass fit delta m_W = 1.4e-5 MeV vs TensorFlow 2 (8.5 vs 30.8+ GiB VRAM) (commit `6da9753`)

| Topic | Formulas | Measured Parity |
| :--- | :---: | :--- |
| [Barlow–Beeston Bin-by-Bin Uncertainties](barlow_beeston_bin_by_bin_uncertainties.md) | 15 | KKT optimality proved; matches TF2 lite/full fits across 18k bins |
| [Systematic Morphing & Expected Yields](systematic_morphing_expected_yields.md) | 5 | Sparse/dense systematic packing matches dense TF2 table bit-for-bit |
| [Likelihoods & Nuisance Constraints](likelihoods_nuisance_constraints.md) | 5 | Baker-Cousins saturated NLL matches TF2 to 1e-12; delta m_W = 1.4e-5 MeV |
| [Parameter Impacts](parameter_impacts.md) | 2 | Global & nuisance impacts match TF2 on CMS W-mass fits |
| [Other Verified Formulas](other_verified_formulas.md) | 1 | Covered by suite |
