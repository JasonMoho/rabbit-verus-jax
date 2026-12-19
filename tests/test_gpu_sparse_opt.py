"""Regression & exactness tests for GPU/sparse optimizations and new Verus dispatch/partition proofs."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("h5py")

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from rabbit_jax import _verified_dispatch as _vd
from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.hybrid_logk import (
    build_hybrid_logk_from_host,
    compute_chunk_sparse_caps,
    hybrid_logk_matvec,
    hybrid_logk_rmatvec,
    materialize_hybrid_bin_chunk,
)
from rabbit_jax.io_and_aux import JaxFitInputData
from rabbit_jax.param_models import Mu, Ones
from tests.test_production_fixes import _write_twofold_test_h5


def test_verus_sparse_partition_and_cholesky_dispatch() -> None:
    d_cols, s_cols, z_cnt = _vd.partition_columns([0, 50, 1000, 10, 0, 900, 250], 1000, 1, 4)
    assert d_cols == [2, 5]
    assert s_cols == [1, 3, 6]
    assert z_cnt == 2
    assert len(d_cols) + len(s_cols) + z_cnt == 7
    assert set(d_cols).isdisjoint(set(s_cols))
    assert d_cols == sorted(d_cols) and s_cols == sorted(s_cols)

    assert _vd.should_use_hybrid_logk(5_783_000_000, 799_000_000, 2_000_000, 3, 4)
    assert not _vd.should_use_hybrid_logk(1_000_000, 500_000, 2_000_000, 3, 4)
    assert not _vd.should_use_hybrid_logk(10_000_000, 8_000_000, 2_000_000, 3, 4)

    assert _vd.select_cov_inversion(True, True, True) == _vd.CovInversionMethod.CHOLESKY
    assert _vd.select_cov_inversion(True, False, True) == _vd.CovInversionMethod.LU_FALLBACK
    assert _vd.select_cov_inversion(True, False, False) == _vd.CovInversionMethod.PINV_FALLBACK


def test_hybrid_logk_exact_matvec_rmatvec_and_chunk_materialization() -> None:
    rng = np.random.default_rng(42)
    for n_folds in (1, 2):
        nbins, nproc, k_dim = 50, 5, 32
        shape = (n_folds, nbins, nproc, k_dim) if n_folds > 1 else (nbins, nproc, k_dim)
        arr = rng.normal(size=shape)
        arr[..., 8:24] *= rng.random(arr[..., 8:24].shape) < 0.12
        arr[..., 24:] = 0.0
        if n_folds > 1:
            arr[:, :, 0, :] = 0.0
        else:
            arr[:, 0, :] = 0.0

        res = build_hybrid_logk_from_host(
            arr, n_folds=n_folds, nbins=nbins, nproc=nproc, k_dim=k_dim, force=True
        )
        assert res is not None
        arrays, spec, indptr_h = res

        m = jnp.asarray(rng.normal(size=(k_dim,)))
        u = jnp.asarray(rng.normal(size=arr.shape[:-1]))
        flat = arr.reshape(-1, k_dim)

        got_mv = np.asarray(jax.jit(lambda a, v: hybrid_logk_matvec(a, spec, v))(arrays, m))
        ref_mv = (flat @ np.asarray(m)).reshape(arr.shape[:-1])
        assert np.allclose(got_mv, ref_mv, atol=1e-13, rtol=1e-13)

        got_rmv = np.asarray(jax.jit(lambda a, w: hybrid_logk_rmatvec(a, spec, w))(arrays, u))
        ref_rmv = flat.T @ np.asarray(u).ravel()
        assert np.allclose(got_rmv, ref_rmv, atol=1e-13, rtol=1e-13)

        # Bit-exact bin-chunk materialization including non-divisible tail chunk (50 % 16 == 2)
        cb = 16
        caps = compute_chunk_sparse_caps(indptr_h, spec, cb)
        mat_j = jax.jit(
            lambda a, r0, rc, p0, cnt: materialize_hybrid_bin_chunk(
                a, spec, r0, rc, p0, cnt, cb=cb, caps_per_proc=caps
            )
        )
        arr_4d = arr.reshape((n_folds, nbins, nproc, k_dim))
        for f in range(n_folds):
            for b0 in range(0, nbins, cb):
                b1 = min(nbins, b0 + cb)
                rc = b1 - b0
                r0 = f * nbins + b0
                p0 = np.array([indptr_h[p * spec.n_rows + r0] for p in range(nproc)], dtype=np.int32)
                cnt = np.array(
                    [indptr_h[p * spec.n_rows + r0 + rc] - p0[p] for p in range(nproc)], dtype=np.int32
                )
                got = np.asarray(mat_j(arrays, jnp.int32(r0), jnp.int32(rc), jnp.asarray(p0), jnp.asarray(cnt)))
                assert np.array_equal(got[:rc], arr_4d[f, b0:b1])
                if rc < cb:
                    assert np.all(got[rc:] == 0.0)


@pytest.mark.parametrize("bb_mode,bb_type", [("lite", "gamma"), ("full", "normal-multiplicative")])
@pytest.mark.parametrize("pm_cls", [Mu, Ones])
@pytest.mark.parametrize("fold_bound", [0.0, 0.5])
def test_linearized_and_bin_dgemm_exact_parity_vs_ad(
    bb_mode: str, bb_type: str, pm_cls: type, fold_bound: float
) -> None:
    with tempfile.TemporaryDirectory() as td:
        h5 = _write_twofold_test_h5(Path(td) / "m.hdf5", nbins=14, include_low_kstat=True, include_zero_var_fake=True)
        indata = JaxFitInputData(h5)
        opts = _default_options(
            binByBinStatMode=bb_mode,
            binByBinStatType=bb_type,
            mcStatDebias="kfold",
            mcStatDebiasCov="sandwich",
            mcStatFoldMinKstat=3.0,
            mcStatFoldMaxDeviation=0.1,
            mcStatFoldBound=fold_bound,
            forceHybridLogk=True,
            forceBinDgemm=True,
        )
        pm = pm_cls(indata, allowNegativeParam=True) if pm_cls is Mu else pm_cls(indata)
        f = JaxFitter(indata, pm, opts)
        rng = np.random.default_rng(123)
        x = f.x + rng.normal(0.0, 0.15, size=f.npar)
        p = rng.normal(size=f.npar)
        xv = jnp.asarray(x)
        pv = jnp.asarray(p)
        args = f._current_args()

        # Linearized HVP vs exact AD
        hv_lin = f.loss_hessp(p, x)
        hv_ref = np.asarray(f._jit_hessp_only(xv, pv, *args), dtype=np.float64)
        assert np.max(np.abs(hv_lin - hv_ref)) < 1e-10

        # Bin-DGEMM k-fold Hessian vs exact AD
        _, _, H_dg = f.loss_val_grad_hess(x)
        H_ref = f._assemble_hessian_chunked(f._jit_hessp_chunk, xv, args)
        assert np.max(np.abs(H_dg - H_ref)) < 1e-10

        # Bin-DGEMM ordinary meat vs exact AD
        M_dg = f.hess_ordinary_meat(x)
        M_ref = f._assemble_hessian_chunked(f._jit_hessp_meat_chunk, xv, args)
        assert np.max(np.abs(M_dg - M_ref)) < 1e-10

        # Bin-DGEMM Fisher (debiased & full) vs exact AD
        for deb in (True, False):
            F_dg = f.fisher_curvature(x, debiased=deb)
            cfn = f._jit_hessp_fisher_deb_chunk if deb else f._jit_hessp_fisher_full_chunk
            F_ref = f._assemble_hessian_chunked(cfn, xv, args)
            assert np.max(np.abs(F_dg - F_ref)) < 1e-10

        # Bin-DGEMM split-contrast meat vs exact AD
        SM_dg = f.mcstat_split_meat(x)
        SM_ref = f._assemble_hessian_chunked(f._build_split_meat_chunk_kernel(), xv, args)
        assert np.max(np.abs(SM_dg - SM_ref)) < 1e-10
