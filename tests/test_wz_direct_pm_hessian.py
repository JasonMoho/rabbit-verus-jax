"""Unit & exactness tests for general AxisExpPolyModel and analytical log-linear ParamModel DGEMM."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("h5py")

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from rabbit_jax.fitter import JaxFitter, _default_options
from rabbit_jax.io_and_aux import (
    JaxFitInputData,
    SimpleAxis,
    _dump_meta_to_h5,
    write_flat_in_chunks,
)
from rabbit_jax.param_models import (
    AxisExpModel,
    AxisExpPolyModel,
    CompositeParamModel,
    LogLinearJacobianTable,
    Mu,
    Ones,
    SmoothABCD,
    SmoothABCDIsoMT,
    SmoothExtendedABCD,
    SmoothExtendedABCDIsoMT,
    load_model,
    load_models,
)


def _write_wz_multichannel_h5(
    path: Path,
    *,
    include_folds: bool = True,
    include_logk_folds: bool = True,
    seed: int = 2026,
) -> Path:
    """Create a realistic multi-channel W/Z-like HDF5 tensor for SmoothExtendedABCDIsoMT + 3x AxisExpPolyModel."""
    rng = np.random.default_rng(seed)

    # Channel layouts mirroring David's W/Z fit (compact bin counts for fast CPU tests):
    # - ch4: SmoothExtendedABCDIsoMT(Fake, ch4) on (eta, pt, charge, relIso, mt)
    # - ss_failIso, ch1: AxisExpPolyModel(ss_failIso,ch1, Fake@failIso, pt,recoUT_quantile, eta, 1,2:2, none)
    # - ss_failHLT, ch2: AxisExpPolyModel(ss_failHLT,ch2, Fake@failHLT, pt,recoUT_quantile, eta, 3,4, eta:abs:0:1.2:2.4 ..., none)
    #   Note: ch2 has finer eta & pt binning AND permuted axis order to exercise _map_axis_to_ref, _map_axis_to_edges, perm, and polyval!
    # - ss_failID, ch3: AxisExpPolyModel(ss_failID,ch3, Fake@failID, pt, eta, 1, none)
    eta_4 = SimpleAxis.regular(4, -2.4, 2.4, name="eta")
    eta_8 = SimpleAxis.regular(8, -2.4, 2.4, name="eta")
    pt_4 = SimpleAxis.regular(4, 26.0, 56.0, name="pt")
    pt_6 = SimpleAxis.regular(6, 26.0, 56.0, name="pt")
    ut_5 = SimpleAxis.regular(5, 0.0, 1.0, name="recoUT_quantile")
    charge_2 = SimpleAxis.regular(2, -1.0, 1.0, name="charge")
    rel_iso_2 = SimpleAxis.integer(0, 2, name="relIso")
    mt_3 = SimpleAxis.integer(0, 3, name="mt")

    channels = {
        "ch4": [eta_4, pt_4, charge_2, rel_iso_2, mt_3],  # 4*4*2*2*3 = 192 bins
        "ss_failIso": [eta_4, pt_4, ut_5, charge_2],  # 4*4*5*2 = 160 bins
        "ch1": [eta_4, pt_4, ut_5, charge_2],  # 160 bins
        "ss_failHLT": [eta_4, pt_4, ut_5, charge_2],  # 160 bins
        "ch2": [pt_6, ut_5, eta_8, charge_2],  # 6*5*8*2 = 480 bins (finer eta+pt & permuted!)
        "ss_failID": [eta_4, pt_4, charge_2],  # 32 bins
        "ch3": [eta_4, pt_4, charge_2],  # 32 bins
    }
    nbins = sum(int(np.prod([a.size for a in axes])) for axes in channels.values())

    procs = ["Wmunu", "Top", "Fake"]
    nproc = len(procs)
    systs = [f"syst_{i}" for i in range(6)]
    nsyst = len(systs)

    norm = np.zeros((nbins, nproc), dtype=np.float64)
    norm[:, 0] = rng.uniform(35.0, 120.0, size=nbins)  # Wmunu (signal)
    norm[:, 1] = rng.uniform(15.0, 60.0, size=nbins)   # Top
    norm[:, 2] = rng.uniform(20.0, 80.0, size=nbins)   # Fake (data-driven)

    sumw = norm.copy()
    sumw2 = np.zeros_like(norm)
    sumw2[:, 0] = norm[:, 0] ** 2 / 300.0
    sumw2[:, 1] = norm[:, 1] ** 2 / 150.0
    sumw2[:, 2] = 0.0  # data-driven Fake has zero MC stat variance

    logk = rng.normal(0.0, 0.04, size=(nbins, nproc, nsyst))
    logk[:, 2, :] = 0.0  # Fake has no MC systematic morphing (or tiny)
    # Give Fake one systematic so cross-coupling is tested in both directions!
    logk[:, 2, 0] = rng.normal(0.0, 0.02, size=nbins)

    # Non-trivial observed data (different from nominal so g_full != 0 and inner_pm != 0!)
    true_th = rng.normal(0.0, 0.3, size=nsyst)
    n_true = norm * np.exp(np.einsum("bps,s->bp", logk, true_th))
    data_obs = np.maximum(np.sum(n_true, axis=-1) + rng.normal(0.0, 4.0, size=nbins), 1.0)

    channel_info = {
        ch: {"axes": axes, "masked": False, "flow": False}
        for ch, axes in channels.items()
    }
    meta = {
        "symmetric_tensor": True,
        "systematic_type": "log_normal",
        "channel_info": channel_info,
    }

    with h5py.File(str(path), "w") as hf:
        dt = h5py.special_dtype(vlen=bytes)
        for key, vals in (
            ("hprocs", procs),
            ("hsignals", ["Wmunu"]),
            ("hsysts", systs),
            ("hsystsnoconstraint", []),
            ("hsystgroups", ["g_all"]),
        ):
            ds = hf.create_dataset(key, (len(vals),), dtype=dt)
            ds[...] = [v.encode("utf-8") for v in vals]
        vlen_i = h5py.special_dtype(vlen=np.dtype("int32"))
        gds = hf.create_dataset("hsystgroupidxs", (1,), dtype=vlen_i)
        gds[0] = np.arange(nsyst, dtype=np.int32)
        hf.create_dataset("hnoiidxs", data=np.array([], dtype=np.int32))
        write_flat_in_chunks(data_obs, hf, "hdata_obs", compress=False)
        write_flat_in_chunks(np.ones(nsyst, dtype=np.float64), hf, "hconstraintweights", compress=False)
        write_flat_in_chunks(norm, hf, "hnorm", compress=False)
        write_flat_in_chunks(logk, hf, "hlogk", compress=False)
        write_flat_in_chunks(sumw, hf, "hsumw", compress=False)
        write_flat_in_chunks(sumw2, hf, "hsumw2", compress=False)

        if include_folds:
            delta_f = rng.normal(0.0, 0.025, size=(nbins, nproc)) * norm
            delta_f[:, 2] = 0.0
            norm_folds = np.maximum(
                np.stack([0.5 * norm + delta_f, 0.5 * norm - delta_f], axis=0), 1e-3
            )
            norm_folds[:, :, 2] = 0.5 * norm[:, 2][None, :]
            sumw2_folds = np.stack([0.5 * sumw2, 0.5 * sumw2], axis=0)
            write_flat_in_chunks(norm_folds, hf, "hnorm_folds", compress=False)
            write_flat_in_chunks(sumw2_folds, hf, "hsumw2_folds", compress=False)
            if include_logk_folds:
                lk_delta = rng.normal(0.0, 0.01, size=(nbins, nproc, nsyst))
                lk_delta[:, 2, 1:] = 0.0
                logk_folds = np.stack([logk + lk_delta, logk - lk_delta], axis=0)
                write_flat_in_chunks(logk_folds, hf, "hlogk_folds", compress=False)

        _dump_meta_to_h5(hf, "meta", meta)
    return path


def _dense_jac_from_table(tbl: LogLinearJacobianTable, nproc: int) -> np.ndarray:
    """Reconstruct dense ``[nbins, nproc, n_lin]`` Jacobian from a sparse LogLinearJacobianTable."""
    nbins = int(tbl.pidx.shape[0])
    n_lin = int(tbl.lin_param_idxs.size)
    out = np.zeros((nbins, nproc, n_lin), dtype=np.float64)
    for q, p_idx in enumerate(tbl.pm_procs):
        for r in range(tbl.pidx.shape[2]):
            np.add.at(out[:, int(p_idx), :], (np.arange(nbins), tbl.pidx[:, q, r]), tbl.coeff[:, q, r])
    return out


def _max_rel_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(1.0, float(np.max(np.abs(b))))
    return float(np.max(np.abs(a - b)) / denom)


# =============================================================================
# 1. AxisExpPolyModel general TF spec tests
# =============================================================================


def test_axis_exp_poly_general_wz_specs_and_backward_compat() -> None:
    with tempfile.TemporaryDirectory() as td:
        h5 = _write_wz_multichannel_h5(Path(td) / "wz.hdf5", include_folds=False)
        indata = JaxFitInputData(h5)

        # David's 3 exact W/Z AxisExpPolyModel CLI invocations:
        m_iso = load_model(
            "AxisExpPolyModel",
            indata,
            "ss_failIso,ch1",
            "Fake@failIso",
            "pt,recoUT_quantile",
            "eta",
            "1,2:2",
            "none",
        )
        # Terms for orders=(1,2) with max_total_order=2:
        # deg 1: (0,1), (1,0)
        # deg 2: (0,2), (1,1)  [total 4 terms, each 'none' -> 1 param each]
        # + 4 eta cells = 8 params total!
        assert m_iso.poly_terms == [(0, 1), (1, 0), (0, 2), (1, 1)]
        assert m_iso.npoi == 0 and m_iso.npou == 8
        assert m_iso.basis_max_overlap < 1e-13
        expected_iso_names = [
            b"lnAmpl_Fake_failIso_eta0",
            b"lnAmpl_Fake_failIso_eta1",
            b"lnAmpl_Fake_failIso_eta2",
            b"lnAmpl_Fake_failIso_eta3",
            b"poly0x1_Fake_failIso_global",
            b"poly1x0_Fake_failIso_global",
            b"poly0x2_Fake_failIso_global",
            b"poly1x1_Fake_failIso_global",
        ]
        assert list(m_iso.params) == expected_iso_names

        # Invocation #2: ss_failHLT,ch2 with orders 3,4 (4*5 - 1 = 19 terms),
        # first 5 terms grouped by eta:abs:0:1.2:2.4 (2 groups each), remaining 14 terms 'none' (1 each)
        # + 4 eta cells = 4 + 5*2 + 14*1 = 28 params!
        m_hlt = load_model(
            "AxisExpPolyModel",
            indata,
            "ss_failHLT,ch2",
            "Fake@failHLT",
            "pt,recoUT_quantile",
            "eta",
            "3,4",
            "eta:abs:0:1.2:2.4",
            "eta:abs:0:1.2:2.4",
            "eta:abs:0:1.2:2.4",
            "eta:abs:0:1.2:2.4",
            "eta:abs:0:1.2:2.4",
            "none",
        )
        assert m_hlt.n_terms == 19
        assert m_hlt.npoi == 0 and m_hlt.npou == 28
        assert m_hlt.basis_max_overlap < 1e-13
        assert m_hlt.params[0] == b"lnAmpl_Fake_failHLT_eta0"
        assert m_hlt.params[4] == b"poly0x1_Fake_failHLT_abseta0"
        assert m_hlt.params[5] == b"poly0x1_Fake_failHLT_abseta1"
        assert m_hlt.params[-1] == b"poly3x4_Fake_failHLT_global"

        # Verify symmetric |eta| grouping on ch2 (eta_8 has centers symmetric around 0)
        rng = np.random.default_rng(7)
        p_hlt = jnp.asarray(rng.normal(0.0, 0.05, size=m_hlt.npou), dtype=jnp.float64)
        # Zero out lnAmpl so only abs-eta terms act; then ch2 at +eta and -eta must match!
        p_hlt_only_poly = p_hlt.at[:4].set(0.0)
        r_hlt = np.asarray(m_hlt.compute(p_hlt_only_poly, full=False))
        ch2_info = indata.channel_info["ch2"]
        r_ch2 = r_hlt[ch2_info["start"] : ch2_info["stop"], 2].reshape(6, 5, 8, 2)
        # eta index i and (7 - i) have identical |eta|!
        for ei in range(4):
            assert np.allclose(r_ch2[:, :, ei, :], r_ch2[:, :, 7 - ei, :], rtol=1e-14, atol=1e-14)
        # Non-Fake processes must remain identically 1.0
        assert np.all(r_hlt[:, 0] == 1.0)
        assert np.all(r_hlt[:, 1] == 1.0)

        # Invocation #3: ss_failID,ch3 1D order 1
        m_id = load_model(
            "AxisExpPolyModel",
            indata,
            "ss_failID,ch3",
            "Fake@failID",
            "pt",
            "eta",
            "1",
            "none",
        )
        assert m_id.order == 1 and m_id.n_terms == 1
        assert list(m_id.params) == [
            b"lnAmpl_Fake_failID_eta0",
            b"lnAmpl_Fake_failID_eta1",
            b"lnAmpl_Fake_failID_eta2",
            b"lnAmpl_Fake_failID_eta3",
            b"poly1_Fake_failID_global",
        ]

        # Test charge,eta:abs:0:1.2:2.4 and eta:bins:-2.4:0:2.4 and cell_axes='none'
        m_grp = load_model(
            "AxisExpPolyModel",
            indata,
            "ss_failIso,ch1",
            "Fake@grp",
            "pt,recoUT_quantile",
            "charge,eta",
            "1,2:2",
            "charge,eta:abs:0:1.2:2.4",
            "eta:bins:-2.4:0:2.4",
            "none",
        )
        assert m_grp.n_cell == 4 * 2
        assert m_grp.n_order_groups == [2 * 2, 2, 1, 1]
        assert m_grp.npou == 8 + 4 + 2 + 1 + 1
        assert b"poly0x1_Fake_grp_abseta0_charge0" in m_grp.params
        assert b"poly1x0_Fake_grp_etabin1" in m_grp.params

        m_none_cell = load_model(
            "AxisExpPolyModel",
            indata,
            "ss_failID",
            "Fake",
            "pt",
            "none",
            "2",
            "none",
        )
        assert list(m_none_cell.params) == [
            b"lnAmpl_Fake_global",
            b"poly1_Fake_global",
            b"poly2_Fake_global",
        ]

        # Backward-compat single-channel int order spec
        m_compat = AxisExpPolyModel(indata, "ch1", "Fake", "pt", "eta", 2)
        assert m_compat.channel == "ch1"
        assert m_compat.order == 2
        assert m_compat.shape_axis == "pt"
        assert m_compat.npou == 4 + 4 + 4
        assert m_compat.params[0] == b"lnAmpl_Fake_eta0"
        assert m_compat.params[4] == b"poly1_Fake_eta0"
        assert m_compat.params[8] == b"poly2_Fake_eta0"


# =============================================================================
# 2. linear_log_jacobian_table exactness vs jax.jacfwd
# =============================================================================


def test_linear_log_jacobian_table_exact_vs_jacfwd() -> None:
    with tempfile.TemporaryDirectory() as td:
        h5 = _write_wz_multichannel_h5(Path(td) / "wz.hdf5", include_folds=False)
        indata = JaxFitInputData(h5)
        rng = np.random.default_rng(99)

        models_to_check: list[tuple[str, Any, bool]] = [
            ("Ones", Ones(indata), True),
            ("AxisExpModel", AxisExpModel(indata, "ch3", "Fake", "pt", "eta", slope_axes_csv="eta"), True),
            ("AxisExpPolyModel_1d", AxisExpPolyModel(indata, "ch3", "Fake", "pt", "eta", 2), True),
            (
                "AxisExpPolyModel_2d_multi",
                load_model(
                    "AxisExpPolyModel",
                    indata,
                    "ss_failHLT,ch2",
                    "Fake@failHLT",
                    "pt,recoUT_quantile",
                    "eta",
                    "1,2:2",
                    "eta:abs:0:1.2:2.4",
                    "none",
                ),
                True,
            ),
            ("SmoothABCDIsoMT", SmoothABCDIsoMT(indata, "Fake", "ch4", order=1, yield_correction=True), True),
            (
                "SmoothABCD_direct",
                SmoothABCD(
                    indata,
                    "pt",
                    "Fake",
                    {"ch4": {"relIso": 1, "mt": 1}},
                    {"ch4": {"relIso": 0, "mt": 1}},
                    {"ch4": {"relIso": 1, "mt": 2}},
                    {"ch4": {"relIso": 0, "mt": 2}},
                    order=2,
                    yield_correction=False,
                ),
                True,
            ),
            (
                "SmoothExtendedABCDIsoMT_yc",
                SmoothExtendedABCDIsoMT(indata, "Fake", "ch4", order=2, yield_correction=True),
                True,
            ),
            (
                "SmoothExtendedABCD_noyc",
                SmoothExtendedABCD(
                    indata,
                    "pt",
                    "Fake",
                    {"ch4": {"relIso": 1, "mt": 1}},
                    {"ch4": {"relIso": 0, "mt": 1}},
                    {"ch4": {"relIso": 1, "mt": 2}},
                    {"ch4": {"relIso": 0, "mt": 2}},
                    {"ch4": {"relIso": 1, "mt": 0}},
                    {"ch4": {"relIso": 0, "mt": 0}},
                    order=1,
                    yield_correction=False,
                ),
                True,
            ),
            (
                "Composite_WZ_full",
                load_models(
                    [
                        ["SmoothExtendedABCDIsoMT", "Fake", "ch4"],
                        ["AxisExpPolyModel", "ss_failIso,ch1", "Fake@failIso", "pt,recoUT_quantile", "eta", "1,2:2", "none"],
                        [
                            "AxisExpPolyModel",
                            "ss_failHLT,ch2",
                            "Fake@failHLT",
                            "pt,recoUT_quantile",
                            "eta",
                            "2,2:2",
                            "eta:abs:0:1.2:2.4",
                            "none",
                        ],
                        ["AxisExpPolyModel", "ss_failID,ch3", "Fake@failID", "pt", "eta", "1", "none"],
                    ],
                    indata,
                ),
                True,
            ),
            (
                "Composite_hybrid_Mu_plus_AEP",
                CompositeParamModel(
                    [
                        Mu(indata, allowNegativeParam=True),
                        AxisExpPolyModel(indata, "ss_failID,ch3", "Fake@failID", "pt", "eta", "1", ["none"]),
                        SmoothABCDIsoMT(indata, "Fake", "ch4", order=1),
                    ]
                ),
                False,
            ),
        ]

        for name, model, expect_all_covered in models_to_check:
            tbl = model.linear_log_jacobian_table(full=False)
            assert tbl is not None, f"{name}: expected non-None table"
            assert tbl.covered_mask.shape == (model.nparams,)
            if expect_all_covered:
                assert bool(np.all(tbl.covered_mask)), f"{name}: expected all params covered"
            else:
                assert not bool(tbl.covered_mask[0]), f"{name}: Mu POI must NOT be covered"
                assert bool(np.all(tbl.covered_mask[1:])), f"{name}: log-linear POUs must be covered"

            if model.nparams == 0:
                continue

            p0 = np.asarray(model.xparamdefault, dtype=np.float64) + rng.normal(0.0, 0.12, size=model.nparams)
            # Keep Mu positive for log()
            if not expect_all_covered:
                p0[0] = 1.15
            p0_j = jnp.asarray(p0, dtype=jnp.float64)
            jac_ad = np.asarray(
                jax.jacfwd(lambda z: jnp.log(model.compute(z, full=False)))(p0_j),
                dtype=np.float64,
            )
            jac_ref = jac_ad[:, :, tbl.lin_param_idxs]
            jac_tbl = _dense_jac_from_table(tbl, indata.nproc)
            max_err = float(np.max(np.abs(jac_tbl - jac_ref)))
            assert max_err < 1e-13, f"{name}: max_abs_err={max_err}"


# =============================================================================
# 3. Full JaxFitter Hessian & Fisher parity + ZERO HVP calls
# =============================================================================


def _build_wz_composite(indata: JaxFitInputData) -> CompositeParamModel:
    return load_models(
        [
            ["SmoothExtendedABCDIsoMT", "Fake", "ch4"],
            ["AxisExpPolyModel", "ss_failIso,ch1", "Fake@failIso", "pt,recoUT_quantile", "eta", "1,2:2", "none"],
            [
                "AxisExpPolyModel",
                "ss_failHLT,ch2",
                "Fake@failHLT",
                "pt,recoUT_quantile",
                "eta",
                "1,2:2",
                "eta:abs:0:1.2:2.4",
                "none",
            ],
            ["AxisExpPolyModel", "ss_failID,ch3", "Fake@failID", "pt", "eta", "1", "none"],
        ],
        indata,
    )


def _install_pm_hvp_spy(fitter: JaxFitter) -> list[np.ndarray]:
    calls: list[np.ndarray] = []
    orig = fitter._assemble_pm_rows_only

    def _spy(chunk_fn, cache, mt, h_np, *, extra_factor=1.0, pm_indices=None):
        if pm_indices is None:
            idx = np.where((~fitter.frozen_mask) & (np.arange(fitter.npar) < fitter.nparams))[0]
        else:
            idx = np.asarray(pm_indices, dtype=np.int64)
        calls.append(idx)
        return orig(chunk_fn, cache, mt, h_np, extra_factor=extra_factor, pm_indices=pm_indices)

    fitter._assemble_pm_rows_only = _spy  # type: ignore[method-assign]
    return calls


def test_wz_ordinary_hessian_meat_fisher_and_return_jax_zero_hvp() -> None:
    with tempfile.TemporaryDirectory() as td:
        h5 = _write_wz_multichannel_h5(Path(td) / "wz_ord.hdf5", include_folds=False)
        indata = JaxFitInputData(h5)
        pm = _build_wz_composite(indata)
        opts = _default_options(
            binByBinStatMode="lite",
            binByBinStatType="gamma",
            mcStatDebias="none",
            forceBinDgemm=True,
        )
        f = JaxFitter(indata, pm, opts)
        calls = _install_pm_hvp_spy(f)

        rng = np.random.default_rng(101)
        x = f.x + rng.normal(0.0, 0.08, size=f.npar)

        # 1. Ordinary Hessian via bin-DGEMM vs linearized HVP
        v1, g1, H_dg = f.loss_val_grad_hess(x)
        assert len(calls) == 0, f"Expected ZERO PM HVP calls, got {len(calls)}"
        assert len(f._jit_bin_dgemm_hess_kernels) == 1

        # Second call hits cached JIT kernel without growing cache
        v2, g2, H_dg_jax = f.loss_val_grad_hess(x, return_jax=True)
        assert isinstance(H_dg_jax, jax.Array)
        assert len(calls) == 0
        assert len(f._jit_bin_dgemm_hess_kernels) == 1
        assert abs(v1 - v2) == 0.0
        assert np.array_equal(g1, g2)
        assert float(np.max(np.abs(np.asarray(H_dg_jax) - H_dg))) < 1e-15

        # Reference via linearized HVP
        cache_ord = f._get_linearized_cache(x, use_kfold=True, meat=False)
        _, _, chunk_ord = f._get_linearized_hvp_kernels(use_kfold=True, meat=False)
        H_lin = f._assemble_hessian_linearized_chunked(chunk_ord, cache_ord, f._model_tensors())
        assert _max_rel_err(H_dg, H_lin) < 1e-12

        # 2. Ordinary meat Hessian
        M_dg = f.hess_ordinary_meat(x)
        assert len(calls) == 0
        cache_meat = f._get_linearized_cache(x, use_kfold=False, meat=True)
        _, _, chunk_meat = f._get_linearized_hvp_kernels(use_kfold=False, meat=True)
        M_lin = f._assemble_hessian_linearized_chunked(chunk_meat, cache_meat, f._model_tensors())
        assert _max_rel_err(M_dg, M_lin) < 1e-12

        # 3. Fisher curvature (debiased=True and False)
        for deb in (True, False):
            F_dg = f.fisher_curvature(x, debiased=deb)
            assert len(calls) == 0
            build_f, chunk_f = f._get_linearized_fisher_kernels(debiased=deb)
            cache_f = build_f(jnp.asarray(x, dtype=f.dtype), *f._current_args())
            F_lin = f._assemble_hessian_linearized_chunked(chunk_f, cache_f, f._model_tensors())
            assert _max_rel_err(F_dg, F_lin) < 1e-12

        # 4. Frozen parameter handling on GPU return_jax=True vs CPU return_jax=False
        f.freeze_params([f.parms[0], f.parms[f.nparams + 1]])
        _, _, H_frz_np = f.loss_val_grad_hess(x, return_jax=False)
        _, _, H_frz_jax = f.loss_val_grad_hess(x, return_jax=True)
        assert isinstance(H_frz_jax, jax.Array)
        assert len(calls) == 0
        assert np.all(H_frz_np[0, :] == 0.0) and np.all(H_frz_np[:, 0] == 0.0)
        assert np.all(H_frz_np[f.nparams + 1, :] == 0.0)
        assert float(np.max(np.abs(np.asarray(H_frz_jax) - H_frz_np))) < 1e-15


@pytest.mark.parametrize(
    "include_logk_folds,fold_bound",
    [
        (False, 0.0),  # 2-fold shared logk
        (True, 0.0),   # 2-fold split logk, no fold bound
        (True, 0.5),   # 2-fold split logk + mcStatFoldBound=0.5
    ],
)
def test_wz_kfold_hessian_and_fisher_zero_hvp(include_logk_folds: bool, fold_bound: float) -> None:
    with tempfile.TemporaryDirectory() as td:
        h5 = _write_wz_multichannel_h5(
            Path(td) / "wz_kf.hdf5",
            include_folds=True,
            include_logk_folds=include_logk_folds,
        )
        indata = JaxFitInputData(h5)
        pm = _build_wz_composite(indata)
        opts = _default_options(
            binByBinStatMode="lite",
            binByBinStatType="gamma",
            mcStatDebias="kfold",
            mcStatDebiasCov="sandwich",
            mcStatFoldBound=fold_bound,
            forceHybridLogk=True,
            forceBinDgemm=True,
        )
        f = JaxFitter(indata, pm, opts)
        calls = _install_pm_hvp_spy(f)

        rng = np.random.default_rng(202)
        x = f.x + rng.normal(0.0, 0.07, size=f.npar)

        # K-fold Hessian vs linearized HVP
        _, _, H_dg = f.loss_val_grad_hess(x)
        assert len(calls) == 0, f"Expected ZERO PM HVP calls, got {len(calls)}"
        cache_kf = f._get_linearized_cache(x, use_kfold=True, meat=False)
        _, _, chunk_kf = f._get_linearized_hvp_kernels(use_kfold=True, meat=False)
        H_lin = f._assemble_hessian_linearized_chunked(chunk_kf, cache_kf, f._model_tensors())
        assert _max_rel_err(H_dg, H_lin) < 1e-12

        # Also check return_jax=True bit-level parity
        _, _, H_dg_jax = f.loss_val_grad_hess(x, return_jax=True)
        assert isinstance(H_dg_jax, jax.Array)
        assert len(calls) == 0
        assert float(np.max(np.abs(np.asarray(H_dg_jax) - H_dg))) < 1e-15

        # Ordinary meat
        M_dg = f.hess_ordinary_meat(x)
        assert len(calls) == 0
        cache_m = f._get_linearized_cache(x, use_kfold=False, meat=True)
        _, _, chunk_m = f._get_linearized_hvp_kernels(use_kfold=False, meat=True)
        M_lin = f._assemble_hessian_linearized_chunked(chunk_m, cache_m, f._model_tensors())
        assert _max_rel_err(M_dg, M_lin) < 1e-12

        # Debiased & non-debiased Fisher (including has_marg when debiased=False if active)
        for deb in (True, False):
            F_dg = f.fisher_curvature(x, debiased=deb)
            assert len(calls) == 0
            build_f, chunk_f = f._get_linearized_fisher_kernels(debiased=deb)
            cache_f = build_f(jnp.asarray(x, dtype=f.dtype), *f._current_args())
            F_lin = f._assemble_hessian_linearized_chunked(chunk_f, cache_f, f._model_tensors())
            assert _max_rel_err(F_dg, F_lin) < 1e-12


def test_hybrid_composite_partial_coverage_and_fallback_only_for_mu() -> None:
    with tempfile.TemporaryDirectory() as td:
        h5 = _write_wz_multichannel_h5(
            Path(td) / "wz_hyb.hdf5", include_folds=True, include_logk_folds=True
        )
        indata = JaxFitInputData(h5)
        pm = CompositeParamModel(
            [
                Mu(indata, allowNegativeParam=True),
                AxisExpPolyModel(
                    indata,
                    "ss_failIso,ch1",
                    "Fake@failIso",
                    "pt,recoUT_quantile",
                    "eta",
                    "1,2:2",
                    ["none"],
                ),
                SmoothABCDIsoMT(indata, "Fake", "ch4", order=1),
            ]
        )
        opts = _default_options(
            binByBinStatMode="lite",
            binByBinStatType="gamma",
            mcStatDebias="kfold",
            mcStatFoldBound=0.5,
            forceBinDgemm=True,
        )
        f = JaxFitter(indata, pm, opts)
        calls = _install_pm_hvp_spy(f)

        rng = np.random.default_rng(303)
        x = f.x + rng.normal(0.0, 0.08, size=f.npar)

        _, _, H_dg = f.loss_val_grad_hess(x)
        # Fallback MUST run ONLY on Mu's single POI index [0], NOT the log-linear POUs!
        assert len(calls) == 1
        assert list(calls[0]) == [0]

        cache_kf = f._get_linearized_cache(x, use_kfold=True, meat=False)
        _, _, chunk_kf = f._get_linearized_hvp_kernels(use_kfold=True, meat=False)
        H_lin = f._assemble_hessian_linearized_chunked(chunk_kf, cache_kf, f._model_tensors())
        assert _max_rel_err(H_dg, H_lin) < 1e-12

        # Fisher curvature on hybrid composite
        F_dg = f.fisher_curvature(x, debiased=True)
        assert len(calls) == 2
        assert list(calls[1]) == [0]
        build_f, chunk_f = f._get_linearized_fisher_kernels(debiased=True)
        cache_f = build_f(jnp.asarray(x, dtype=f.dtype), *f._current_args())
        F_lin = f._assemble_hessian_linearized_chunked(chunk_f, cache_f, f._model_tensors())
        assert _max_rel_err(F_dg, F_lin) < 1e-12


def test_allow_negative_param_false_safety() -> None:
    with tempfile.TemporaryDirectory() as td:
        h5 = _write_wz_multichannel_h5(Path(td) / "wz_neg.hdf5", include_folds=False)
        indata = JaxFitInputData(h5)

        # Case 1: Composite with Mu(allowNegativeParam=False) + AxisExpPolyModel
        pm = CompositeParamModel(
            [
                Mu(indata, allowNegativeParam=False),
                AxisExpPolyModel(indata, "ss_failID,ch3", "Fake@failID", "pt", "eta", "1", ["none"]),
            ]
        )
        opts = _default_options(
            binByBinStatMode="lite",
            binByBinStatType="gamma",
            mcStatDebias="none",
            forceBinDgemm=True,
        )
        f = JaxFitter(indata, pm, opts)
        tbl = f._get_log_linear_pm_table()
        assert tbl is not None
        covered_mask = tbl[0]
        assert not bool(covered_mask[0]), "Squared POI must NEVER be marked log-linear"
        assert bool(np.all(covered_mask[1:])), "Unsquared POUs remain log-linear"

        # Case 2: AxisExpModel (which puts params in POIs) forced to allowNegativeParam=False
        pm_exp = AxisExpModel(indata, "ch3", "Fake", "pt", "eta")
        pm_exp.allowNegativeParam = False
        f_exp = JaxFitter(indata, pm_exp, opts)
        assert f_exp._get_log_linear_pm_table() is None

        # Verify exact AD Hessian & Fisher parity for allowNegativeParam=False
        rng = np.random.default_rng(404)
        x = f.x + rng.normal(0.0, 0.08, size=f.npar)
        x[0] = 1.07  # sqrt(mu)
        _, _, H_got = f.loss_val_grad_hess(x)
        xv = jnp.asarray(x, dtype=f.dtype)
        args = f._current_args()
        H_ad = f._assemble_hessian_chunked(f._jit_hessp_chunk, xv, args)
        assert _max_rel_err(H_got, H_ad) < 1e-12

        F_got = f.fisher_curvature(x, debiased=False)
        F_ad = f._assemble_hessian_chunked(f._jit_hessp_fisher_full_chunk, xv, args)
        assert _max_rel_err(F_got, F_ad) < 1e-12


def test_load_fitresult_snapshot_without_rabbit_or_wums() -> None:
    with tempfile.TemporaryDirectory() as td:
        h5 = _write_wz_multichannel_h5(Path(td) / "wz_snap.hdf5", include_folds=False)
        indata = JaxFitInputData(h5)
        pm = AxisExpPolyModel(indata, "ss_failID,ch3", "Fake@failID", "pt", "eta", "1", ["none"])
        f = JaxFitter(indata, pm, _default_options(binByBinStatMode="lite", mcStatDebias="none"))

        snap = Path(td) / "snapshot.hdf5"
        rng = np.random.default_rng(505)
        x_saved = rng.normal(0.0, 0.1, size=f.npar)
        cov_saved = np.eye(f.npar, dtype=np.float64) * 0.25
        with h5py.File(str(snap), "w") as hf:
            hf.create_dataset("x", data=x_saved)
            dt = h5py.special_dtype(vlen=bytes)
            ds = hf.create_dataset("parms", (f.npar,), dtype=dt)
            ds[...] = [str(p).encode("utf-8") for p in f.parms]
            hf.create_dataset("cov", data=cov_saved)

        f.load_fitresult(snap)
        assert np.allclose(f.x, x_saved)
        assert f.external_cov_loaded
        assert np.allclose(f.cov, cov_saved)


def test_multiproc_multichunk_and_fisher_has_marg_zero_hvp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise n_pm_procs=2 (off-diag M_pp), multi-chunk tail padding (nbins % cb != 0), and has_marg=True."""
    from rabbit_jax import _verified_dispatch as _vd

    with tempfile.TemporaryDirectory() as td:
        h5 = _write_wz_multichannel_h5(
            Path(td) / "wz_mc.hdf5", include_folds=True, include_logk_folds=True
        )
        indata = JaxFitInputData(h5)
        # Touch TWO processes (Top + Fake) so n_pm_procs == 2 and M_pp has nonzero off-diagonals!
        pm = CompositeParamModel(
            [
                AxisExpPolyModel(
                    indata,
                    "ss_failIso,ch1",
                    "Top,Fake@multi",
                    "pt,recoUT_quantile",
                    "eta",
                    "1,2:2",
                    ["none"],
                ),
                SmoothExtendedABCDIsoMT(indata, "Fake", "ch4", order=1),
            ]
        )
        opts = _default_options(
            binByBinStatMode="full",
            binByBinStatType="normal-multiplicative",
            mcStatDebias="kfold",
            mcStatFoldBound=0.5,
            forceHybridLogk=True,
            forceBinDgemm=True,
        )
        f = JaxFitter(indata, pm, opts)
        calls = _install_pm_hvp_spy(f)

        # Force small chunk size (cb=137 so 1216 % 137 == 120 != 0 -> 9 chunks with partial tail!)
        orig_choose = _vd.choose_fold_chunk_size_safe
        monkeypatch.setattr(
            _vd,
            "choose_fold_chunk_size_safe",
            lambda nbins, bpb, budget, max_cb: min(137, orig_choose(nbins, bpb, budget, max_cb)),
        )

        rng = np.random.default_rng(606)
        x = f.x + rng.normal(0.0, 0.06, size=f.npar)

        # 1. Ordinary Hessian with multi-chunk + 2 PM procs
        _, _, H_dg = f.loss_val_grad_hess(x)
        assert len(calls) == 0
        cache_h = f._get_linearized_cache(x, use_kfold=True, meat=False)
        _, _, chunk_h = f._get_linearized_hvp_kernels(use_kfold=True, meat=False)
        H_lin = f._assemble_hessian_linearized_chunked(chunk_h, cache_h, f._model_tensors())
        assert _max_rel_err(H_dg, H_lin) < 1e-12

        # 2. Fisher curvature with has_marg=True (continuousM activates bb compensator!)
        F_dg = f.fisher_curvature(x, debiased=False)
        assert len(calls) == 0
        build_f, chunk_f = f._get_linearized_fisher_kernels(debiased=False)
        cache_f = build_f(jnp.asarray(x, dtype=f.dtype), *f._current_args())
        assert cache_f[-1].ndim == 3, "Expected active W_marg (has_marg=True)"
        F_lin = f._assemble_hessian_linearized_chunked(chunk_f, cache_f, f._model_tensors())
        assert _max_rel_err(F_dg, F_lin) < 1e-12


def test_split_dense_sparse_k_half_triangle_and_split_meat_no_rejit() -> None:
    """Verify exact (<= 1e-13) parity of split dense/sparse K + half-triangle + cached split-meat."""
    rng = np.random.default_rng(707)
    nbins = 256
    nproc = 3
    k_dense = 20
    k_sparse = 100
    k_zero = 8
    nsyst = k_dense + k_sparse + k_zero  # 128

    axes = [
        SimpleAxis.regular(4, -2.4, 2.4, name="eta"),
        SimpleAxis.regular(4, 26.0, 56.0, name="pt"),
        SimpleAxis.regular(2, -1.0, 1.0, name="charge"),
        SimpleAxis.integer(0, 2, name="relIso"),
        SimpleAxis.integer(0, 4, name="mt"),
    ]  # 4*4*2*2*4 = 256 bins
    procs = ["Wmunu", "Top", "Fake"]
    systs = [f"s_{i}" for i in range(nsyst)]

    norm = rng.uniform(30.0, 110.0, size=(nbins, nproc)).astype(np.float64)
    sumw = norm.copy()
    sumw2 = (norm ** 2) / 200.0
    sumw2[:, 2] = 0.0

    logk = np.zeros((nbins, nproc, nsyst), dtype=np.float64)
    # Dense cols: dense on proc 0; sparse on proc 1 (exercises has_d_sparse=True!)
    logk[:, 0, :k_dense] = rng.normal(0.0, 0.025, size=(nbins, k_dense))
    logk[:16, 1, :k_dense] = rng.normal(0.0, 0.015, size=(16, k_dense))
    # Localized purely-sparse cols across 8 disjoint bin blocks (12.5% nonzero -> >87% sparse)
    for j in range(k_sparse):
        r = j % 8
        b0, b1 = r * 32, (r + 1) * 32
        logk[b0:b1, j % 2, k_dense + j] = rng.normal(0.0, 0.03, size=(32,))
    # Interleave dense, sparse, and all-zero columns
    perm = rng.permutation(nsyst)
    logk = logk[:, :, perm]

    data_obs = np.maximum(np.sum(norm, axis=-1) + rng.normal(0.0, 4.0, size=nbins), 1.0)
    delta_f = rng.normal(0.0, 0.02, size=(nbins, nproc)) * norm
    delta_f[:, 2] = 0.0
    norm_folds = np.maximum(np.stack([0.5 * norm + delta_f, 0.5 * norm - delta_f], axis=0), 1e-3)
    norm_folds[:, :, 2] = 0.5 * norm[:, 2][None, :]
    sumw2_folds = np.stack([0.5 * sumw2, 0.5 * sumw2], axis=0)
    lk_delta = np.where(logk != 0.0, rng.normal(0.0, 0.008, size=logk.shape), 0.0)
    logk_folds = np.stack([logk + lk_delta, logk - lk_delta], axis=0)

    with tempfile.TemporaryDirectory() as td:
        h5 = Path(td) / "split_k.hdf5"
        meta = {
            "symmetric_tensor": True,
            "systematic_type": "log_normal",
            "channel_info": {"ch0": {"axes": axes, "masked": False, "flow": False}},
        }
        with h5py.File(str(h5), "w") as hf:
            dt = h5py.special_dtype(vlen=bytes)
            for key, vals in (
                ("hprocs", procs),
                ("hsignals", ["Wmunu"]),
                ("hsysts", systs),
                ("hsystsnoconstraint", []),
                ("hsystgroups", ["g_all"]),
            ):
                ds = hf.create_dataset(key, (len(vals),), dtype=dt)
                ds[...] = [v.encode("utf-8") for v in vals]
            vlen_i = h5py.special_dtype(vlen=np.dtype("int32"))
            gds = hf.create_dataset("hsystgroupidxs", (1,), dtype=vlen_i)
            gds[0] = np.arange(nsyst, dtype=np.int32)
            hf.create_dataset("hnoiidxs", data=np.array([], dtype=np.int32))
            write_flat_in_chunks(data_obs, hf, "hdata_obs", compress=False)
            write_flat_in_chunks(np.ones(nsyst, dtype=np.float64), hf, "hconstraintweights", compress=False)
            write_flat_in_chunks(norm, hf, "hnorm", compress=False)
            write_flat_in_chunks(logk, hf, "hlogk", compress=False)
            write_flat_in_chunks(sumw, hf, "hsumw", compress=False)
            write_flat_in_chunks(sumw2, hf, "hsumw2", compress=False)
            write_flat_in_chunks(norm_folds, hf, "hnorm_folds", compress=False)
            write_flat_in_chunks(sumw2_folds, hf, "hsumw2_folds", compress=False)
            write_flat_in_chunks(logk_folds, hf, "hlogk_folds", compress=False)
            _dump_meta_to_h5(hf, "meta", meta)

        indata = JaxFitInputData(h5)
        pm = AxisExpPolyModel(indata, "ch0", "Fake", "pt", "eta", 1)
        opts_hyb = _default_options(
            binByBinStatMode="lite",
            binByBinStatType="gamma",
            mcStatDebias="kfold",
            mcStatDebiasCov="sandwich",
            mcStatFoldBound=0.5,
            forceHybridLogk=True,
            forceBinDgemm=True,
        )
        opts_ref = _default_options(
            binByBinStatMode="lite",
            binByBinStatType="gamma",
            mcStatDebias="kfold",
            mcStatDebiasCov="sandwich",
            mcStatFoldBound=0.5,
            disableHybridLogk=True,
            forceBinDgemm=True,
        )
        f_hyb = JaxFitter(indata, pm, opts_hyb)
        f_ref = JaxFitter(indata, pm, opts_ref)
        calls = _install_pm_hvp_spy(f_hyb)

        x = f_hyb.x + rng.normal(0.0, 0.06, size=f_hyb.npar)

        # 1. K-fold split_lk + fold_bound Hessian
        _, _, H_hyb = f_hyb.loss_val_grad_hess(x)
        _, _, H_ref = f_ref.loss_val_grad_hess(x)
        assert _max_rel_err(H_hyb, H_ref) <= 1e-13
        # Confirm split-K plan actually activated (cap_s < k_s)
        plan = next(iter(f_hyb._bin_dgemm_k_partition_cache.values()))
        assert plan is not None and plan.k_d == k_dense and plan.k_s == k_sparse
        assert plan.cap_s < k_sparse and plan.has_d_sparse_obs is True

        # 2. Ordinary meat Hessian (non-split_lk)
        M_hyb = f_hyb.hess_ordinary_meat(x)
        M_ref = f_ref.hess_ordinary_meat(x)
        assert _max_rel_err(M_hyb, M_ref) <= 1e-13

        # 3. Fisher curvature (debiased=True and False)
        for deb in (True, False):
            F_hyb = f_hyb.fisher_curvature(x, debiased=deb)
            F_ref = f_ref.fisher_curvature(x, debiased=deb)
            assert _max_rel_err(F_hyb, F_ref) <= 1e-13

        # 4. Split-meat: exact parity + ZERO PM HVP + ZERO Re-JIT across repeated calls
        SM_hyb_1 = f_hyb.mcstat_split_meat(x)
        SM_ref = f_ref.mcstat_split_meat(x)
        assert _max_rel_err(SM_hyb_1, SM_ref) <= 1e-13
        assert len(f_hyb._jit_bin_dgemm_split_meat_kernels) == 1
        SM_hyb_2 = f_hyb.mcstat_split_meat(x + 1e-3)
        assert len(f_hyb._jit_bin_dgemm_split_meat_kernels) == 1
        assert SM_hyb_2.shape == SM_hyb_1.shape
        assert len(calls) == 0, f"Expected ZERO PM HVP calls, got {len(calls)}"

        # 5. Symmetric half-triangle full-K unit check (N=600 >= 512)
        from rabbit_jax.bin_dgemm import _mirror_upper_tiles, _sym_upper_matmul_update, _sym_upper_tiles

        U_t = jnp.asarray(rng.standard_normal((40, 600)), dtype=jnp.float64)
        L_t = jnp.asarray(rng.standard_normal((40, 600)), dtype=jnp.float64)
        # Symmetrized Gram product A^T M A
        M_sym = rng.standard_normal((40, 40))
        M_sym = 0.5 * (M_sym + M_sym.T)
        U_sym = jnp.asarray(M_sym, dtype=jnp.float64) @ L_t
        tiles = _sym_upper_tiles(600)
        assert len(tiles) >= 2
        H_tri = _mirror_upper_tiles(
            _sym_upper_matmul_update(jnp.zeros((600, 600), dtype=jnp.float64), U_sym, L_t, tiles),
            tiles,
        )
        H_full = U_sym.T @ L_t
        assert _max_rel_err(np.asarray(H_tri), np.asarray(H_full)) <= 1e-14
        del U_t


