"""Comprehensive tests for David Walter's Priorities 3, 4, and 5:

- Priority 3: All 10 upstream mappings (`BaseMapping`, `Select`, `Project`, `Normalize`,
  `Ratio`, `Difference`, `Normratio`, `Asymmetry`, `AngularCoefficients`, `LamTung`)
  + `CompositeMapping` + dotted custom loading + prefit/postfit histograms, variances,
  covariances, per-process histograms, and systematic variations.
- Priority 4: Observable global impacts (`--computeHistImpacts`), parameter Gaussian
  global impacts (`--gaussianGlobalImpacts`), and observable Gaussian global impacts
  (`--computeHistGaussianImpacts`) via pure-FP64 JAX JVP/VJP without dense bin×syst tensors.
- Priority 5: Regularization (`-r/--regularization SVD ...`, `--regularizationStrength`,
  `--lCurveScan`, `--lCurveOptimize`), exact curvature math, and fail-closed validation.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
RABBIT_FIT = REPO_ROOT / "bin" / "rabbit_fit.py"

from tests.test_david_report_fixes import _build_upstream_make_tensor, _cli_env  # noqa: E402


@pytest.fixture(scope="module")
def make_tensor_h5(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("p345_tensor_60bin")
    return _build_upstream_make_tensor(d)


@pytest.fixture(scope="module")
def helicity_indata():
    """Synthetic 2-channel indata with a `helicity` axis (9 helicity states: UL + A0..A7) and a 3D channel."""
    from rabbit_jax.io_and_aux import JaxFitInputData, SimpleAxis

    ax_pt = SimpleAxis.variable([0.0, 10.0, 25.0, 50.0], name="ptV")
    ax_hel = SimpleAxis.integer(0, 9, name="helicity")  # 0=UL, 1..8=A0..A7
    ax_x3 = SimpleAxis.integer(0, 3, name="x3")
    ax_y3 = SimpleAxis.integer(0, 3, name="y3")
    ax_z3 = SimpleAxis.integer(0, 3, name="z3")

    nb_hel = 3 * 9
    nb_3d = 3 * 3 * 3
    nb_tot = nb_hel + nb_3d

    rng = np.random.default_rng(7)
    norm = np.zeros((nb_tot, 2), dtype=np.float64)
    # Positive UL (helicity=0) and varied sigma_i (helicity=1..8)
    ul = np.array([100.0, 80.0, 60.0])[:, None]
    ais_true = np.array([0.8, 0.2, 0.3, -0.1, 0.05, 0.02, -0.03, 0.01])[None, :]
    sig_hel = np.concatenate([ul, ul * ais_true], axis=1).reshape(-1)
    norm[:nb_hel, 0] = sig_hel
    norm[:nb_hel, 1] = 0.1 * np.abs(sig_hel) + 1.0
    norm[nb_hel:, 0] = rng.uniform(50.0, 150.0, size=nb_3d)
    norm[nb_hel:, 1] = rng.uniform(20.0, 60.0, size=nb_3d)

    data_obs = np.sum(norm, axis=1) + rng.normal(0.0, 1.0, size=nb_tot)
    data_obs = np.maximum(data_obs, 1.0)
    logk = np.zeros((nb_tot, 2, 1), dtype=np.float64)
    logk[:, 0, 0] = 0.05

    ch_info = {
        "ch_hel": {"axes": [ax_pt, ax_hel], "masked": False, "flow": False},
        "ch_3d": {"axes": [ax_x3, ax_y3, ax_z3], "masked": False, "flow": False},
    }
    return JaxFitInputData.from_arrays(
        norm=norm,
        data_obs=data_obs,
        logk=logk,
        procs=["sig", "bkg"],
        signals=["sig"],
        systs=["syst0"],
        channel_info=ch_info,
        sumw=norm,
        sumw2=0.05 * np.abs(norm),
    )


# ---------------------------------------------------------------------------
# Priority 3 & 4: David's Exact Reproduction Command
# ---------------------------------------------------------------------------


def test_david_reproduction_command_end_to_end(make_tensor_h5: Path, tmp_path: Path) -> None:
    """Run David Walter's exact CLI command and verify every histogram, error, cov, variation & impact."""
    from rabbit import io_tools
    from rabbit.mappings import helpers as mh
    from rabbit_jax import fitter as jfitter
    from rabbit_jax.io_and_aux import JaxFitInputData
    from rabbit_jax.param_models import load_model

    out_h5 = tmp_path / "david_repro.hdf5"
    cmd = [
        sys.executable,
        str(RABBIT_FIT),
        str(make_tensor_h5),
        "-t",
        "0",
        "--unblind",
        "--doImpacts",
        "--globalImpacts",
        "--gaussianGlobalImpacts",
        "--saveHists",
        "--saveHistsPerProcess",
        "--computeHistErrors",
        "--computeHistErrorsPerProcess",
        "--computeHistCov",
        "--computeHistImpacts",
        "--computeHistGaussianImpacts",
        "--computeVariations",
        "-m",
        "Project",
        "ch1",
        "a",
        "-m",
        "Select",
        "ch1",
        "-o",
        str(tmp_path),
        "--outname",
        out_h5.name,
    ]
    proc = subprocess.run(cmd, env=_cli_env(), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    res = io_tools.get_fitresult(out_h5)

    # 1) Parameter-level impacts: traditional, global, AND Gaussian global impacts
    for imp_type in ("traditional", "global", "gaussian_global"):
        imp_u, lbl_u = io_tools.read_impacts_poi(res, "sig", grouped=False, impact_type=imp_type, add_total=False)
        imp_g, lbl_g = io_tools.read_impacts_poi(res, "sig", grouped=True, impact_type=imp_type, add_total=False)
        assert np.all(np.isfinite(imp_u)) and imp_u.size > 0
        assert np.all(np.isfinite(imp_g)) and imp_g.size > 0
        assert "stat" in lbl_g.tolist() and "binByBinStat" in lbl_g.tolist()

    # Global impacts vs Gaussian global impacts on POI `sig` should agree closely on this near-Gaussian fit
    gi_sig, _ = io_tools.read_impacts_poi(res, "sig", grouped=True, impact_type="global", add_total=False)
    ggi_sig, _ = io_tools.read_impacts_poi(res, "sig", grouped=True, impact_type="gaussian_global", add_total=False)
    assert np.allclose(gi_sig, ggi_sig, rtol=5e-2, atol=5e-3), f"global={gi_sig} vs gaussian={ggi_sig}"

    # 2) Check `mappings` structure for both `Project ch1 a` and `Select`
    assert "mappings" in res
    assert "Project ch1 a" in res["mappings"]
    assert "Select" in res["mappings"]

    m_proj = res["mappings"]["Project ch1 a"]
    m_sel = res["mappings"]["Select"]

    # Check chi2/ndf persisted
    assert np.isfinite(float(m_proj["chi2"])) and int(m_proj["ndf"]) == 10
    assert np.isfinite(float(m_proj["chi2_prefit"])) and int(m_proj["ndf_prefit"]) == 10
    assert np.isfinite(float(m_sel["chi2"])) and int(m_sel["ndf"]) == 50

    # Check covariances via io_tools.get_postfit_hist_cov
    h_list, cov_proj, chs = io_tools.get_postfit_hist_cov(res, mapping="Project ch1 a", channels=["ch1"])
    assert chs == ["ch1"]
    assert cov_proj.shape == (10, 10)
    assert np.allclose(cov_proj, cov_proj.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(cov_proj)) >= -1e-9
    h_post_proj = h_list[0]
    assert h_post_proj.values().shape == (10,)
    assert np.all(h_post_proj.values() > 0.0)
    assert np.allclose(h_post_proj.variances(), np.diag(cov_proj), rtol=1e-12, atol=1e-12)

    ch1_proj = m_proj["channels"]["ch1"]
    for hkey in (
        "hist_data_obs",
        "hist_nobs",
        "hist_prefit_inclusive",
        "hist_postfit_inclusive",
        "hist_prefit",
        "hist_postfit",
        "hist_prefit_inclusive_variations",
        "hist_postfit_inclusive_variations",
        "hist_prefit_inclusive_global_impacts",
        "hist_prefit_inclusive_global_impacts_grouped",
        "hist_postfit_inclusive_global_impacts",
        "hist_postfit_inclusive_global_impacts_grouped",
        "hist_prefit_inclusive_gaussian_global_impacts",
        "hist_prefit_inclusive_gaussian_global_impacts_grouped",
        "hist_postfit_inclusive_gaussian_global_impacts",
        "hist_postfit_inclusive_gaussian_global_impacts_grouped",
    ):
        assert hkey in ch1_proj, f"Missing {hkey} in Project ch1 a / ch1"
        h_obj = ch1_proj[hkey].get()
        assert np.all(np.isfinite(h_obj.values())), f"Non-finite values in {hkey}"

    # Per-process sum equals inclusive yield exactly!
    h_proc = ch1_proj["hist_postfit"].get()
    assert h_proc.values().shape == (10, 3)  # 10 bins in `a`, 3 processes (`sig`, `bkg`, `bkg_2`)
    assert h_proc.variances() is not None and np.all(h_proc.variances() >= 0.0)
    assert np.allclose(np.sum(h_proc.values(), axis=-1), h_post_proj.values(), rtol=1e-12)

    # Variations: shape (10, npar, 2), symmetric around nominal
    h_vars = ch1_proj["hist_postfit_inclusive_variations"].get().values()
    npar = len(res["parms"].get().axes["parms"])
    assert h_vars.shape == (10, npar, 2)
    nom = h_post_proj.values()[:, None]
    assert np.allclose(h_vars[:, :, 1] - nom, nom - h_vars[:, :, 0], rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(h_vars[:, :, 1] - nom)) > 0.0

    # Select ch1 has 2D shape (10, 5) and covariance (50, 50)
    ch1_sel = m_sel["channels"]["ch1"]
    h_post_sel = ch1_sel["hist_postfit_inclusive"].get()
    assert h_post_sel.values().shape == (10, 5)
    assert np.allclose(np.sum(h_post_sel.values(), axis=1), h_post_proj.values(), rtol=1e-12)
    cov_sel = m_sel["hist_postfit_inclusive_cov"].get().values()
    assert cov_sel.shape == (50, 50)

    # Exact observable global impacts formula check:
    # 1) sum_j impacts_x0[bin, j]^2 + stat[bin]^2 + binByBinStat[bin]^2 == postfit_var[bin]
    # 2) impacts_x0 == (J @ cov) * sqrt(cw) to machine precision!
    imp_x0 = ch1_proj["hist_postfit_inclusive_global_impacts"].get().values()
    imp_grp = ch1_proj["hist_postfit_inclusive_global_impacts_grouped"].get().values()
    grp_axes = ch1_proj["hist_postfit_inclusive_global_impacts_grouped"].get().axes["impacts"]
    stat_i = grp_axes.index("stat")
    bbb_i = grp_axes.index("binByBinStat")
    var_decomp = np.sum(imp_x0 ** 2, axis=-1) + imp_grp[:, stat_i] ** 2 + imp_grp[:, bbb_i] ** 2
    assert np.allclose(var_decomp, h_post_proj.variances(), rtol=1e-10, atol=1e-10)

    # Cross-check against direct analytic Jacobian J @ cov * sqrt(cw)
    indata = JaxFitInputData(str(make_tensor_h5))
    pm = load_model("Mu", indata, allowNegativeParam=False)
    ft = jfitter.JaxFitter(indata, pm, jfitter._default_options(allowNegativeParam=False))
    ft.minimize(method="trust-exact")
    m_obj = mh.load_mapping("Project", indata, "ch1", "a")
    x_hat = jnp.asarray(ft.x, dtype=jnp.float64)
    J_ref = np.asarray(
        jax.jacrev(lambda xv: m_obj.compute_flat(xv, ft.expected_yield(xv, profile=True, full=True)))(x_hat),
        dtype=np.float64,
    )
    expected_imp_x0 = (J_ref @ ft.cov) * np.sqrt(np.maximum(ft.cw_np, 0.0))[None, :]
    assert np.allclose(imp_x0, expected_imp_x0, rtol=1e-10, atol=1e-10)

    # Prefit global impacts: no data stat contribution (stat^2 == 0 up to 1-ULP FP64 rounding of prefit_var)
    h_pre_proj = ch1_proj["hist_prefit_inclusive"].get()
    pre_imp_x0 = ch1_proj["hist_prefit_inclusive_global_impacts"].get().values()
    pre_imp_grp = ch1_proj["hist_prefit_inclusive_global_impacts_grouped"].get().values()
    assert np.allclose(pre_imp_grp[:, stat_i] ** 2, 0.0, atol=1e-10)
    assert np.allclose(pre_imp_grp[:, stat_i] / np.sqrt(h_pre_proj.variances()), 0.0, atol=1e-6)
    pre_decomp = np.sum(pre_imp_x0 ** 2, axis=-1) + pre_imp_grp[:, bbb_i] ** 2
    assert np.allclose(pre_decomp, h_pre_proj.variances(), rtol=1e-10, atol=1e-10)

    # Gaussian global impacts on observables match likelihood global impacts closely
    g_imp_grp = ch1_proj["hist_postfit_inclusive_gaussian_global_impacts_grouped"].get().values()
    assert g_imp_grp.shape == imp_grp.shape
    assert np.all(np.isfinite(g_imp_grp))
    assert np.allclose(g_imp_grp, imp_grp, rtol=0.15, atol=0.5)


def test_save_hists_defaults_to_base_mapping(make_tensor_h5: Path, tmp_path: Path) -> None:
    """Passing `--saveHists` without `-m/--mapping` defaults to `BaseMapping` (1:1 upstream)."""
    from rabbit import io_tools

    out_h5 = tmp_path / "default_base.hdf5"
    proc = subprocess.run(
        [
            sys.executable,
            str(RABBIT_FIT),
            str(make_tensor_h5),
            "-t",
            "-1",
            "--saveHists",
            "--computeHistErrors",
            "-o",
            str(tmp_path),
            "--outname",
            out_h5.name,
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    res = io_tools.get_fitresult(out_h5, result="asimov")
    assert "BaseMapping" in res["mappings"]
    chs = res["mappings"]["BaseMapping"]["channels"]
    assert set(chs.keys()) == {"ch0", "ch1", "ch0_masked"}
    assert chs["ch0"]["hist_postfit_inclusive"].get().values().shape == (10,)
    assert chs["ch1"]["hist_postfit_inclusive"].get().values().shape == (10, 5)
    assert chs["ch0_masked"]["hist_postfit_inclusive"].get().values().shape == (10,)


# ---------------------------------------------------------------------------
# Priority 3: All 10 Mappings + CompositeMapping + Finite-Difference Checks
# ---------------------------------------------------------------------------


def test_all_mappings_and_composite_derivative_parity(
    make_tensor_h5: Path, helicity_indata
) -> None:
    """Verify all 10 mapping classes + CompositeMapping values, shapes, output_indices, and exact FD covariance."""
    from rabbit.mappings import (
        AngularCoefficients,
        Asymmetry,
        BaseMapping,
        CompositeMapping,
        Difference,
        LamTung,
        Normalize,
        Normratio,
        Project,
        Ratio,
        Select,
        load_mapping,
    )
    from rabbit_jax import fitter as jfitter
    from rabbit_jax.io_and_aux import JaxFitInputData
    from rabbit_jax.param_models import load_model

    indata = JaxFitInputData(str(make_tensor_h5))
    pm = load_model("Mu", indata, allowNegativeParam=True)
    ft = jfitter.JaxFitter(indata, pm, jfitter._default_options(allowNegativeParam=True, noBinByBinStat=True))
    ft.minimize(method="trust-exact")

    obs_inc = np.asarray(ft.expected_yield(profile=False, full=True), dtype=np.float64)
    norm_proc = np.asarray(ft._expected_norm_jax(jnp.asarray(ft.x, dtype=jnp.float64), full=True), dtype=np.float64)

    # 1) BaseMapping
    m_base = load_mapping("BaseMapping", indata)
    assert isinstance(m_base, BaseMapping)
    assert np.allclose(m_base.compute_flat(ft.x, obs_inc), obs_inc)

    # 2) Select (channel, process filter, slice + rebin + sum)
    m_sel_proc = load_mapping("Select", indata, "ch0", "sig")
    assert isinstance(m_sel_proc, Select)
    assert m_sel_proc.need_processes is True
    assert m_sel_proc.has_data is False
    assert np.allclose(m_sel_proc.compute_flat(ft.x, norm_proc), norm_proc[:10, 0])

    m_sel_rebin = load_mapping("Select", indata, "ch0", "x:rebin(-5,-2,0,2,5)")
    out_rb = np.asarray(m_sel_rebin.compute_flat(ft.x, obs_inc))
    assert out_rb.shape == (4,)
    assert np.isclose(np.sum(out_rb), np.sum(obs_inc[:10]))
    idx_rb = m_sel_rebin.output_indices()["ch0"]
    for bi in range(4):
        assert np.isclose(out_rb[bi], np.sum(obs_inc[:10][idx_rb == bi]))

    # 3) Project (axis transpose & 0D total yield)
    m_proj_ba = load_mapping("Project", indata, "ch1", "b", "a")
    assert isinstance(m_proj_ba, Project)
    out_ba = np.asarray(m_proj_ba.compute_flat(ft.x, obs_inc)).reshape(5, 10)
    assert np.allclose(out_ba, obs_inc[10:60].reshape(10, 5).T)
    idx_ba = m_proj_ba.output_indices()["ch1"]
    for flat_i in range(50):
        assert np.isclose(out_ba.reshape(-1)[flat_i], np.sum(obs_inc[10:60][idx_ba == flat_i]))

    m_proj_0d = load_mapping("Project", indata, "ch0")
    assert np.isclose(float(m_proj_0d.compute_flat(ft.x, obs_inc)[0]), float(np.sum(obs_inc[:10])))

    # 4) Normalize
    m_norm = load_mapping("Normalize", indata, "ch1", "a")
    assert isinstance(m_norm, Normalize)
    assert m_norm.ndf_reduction == 1
    out_norm = np.asarray(m_norm.compute_flat(ft.x, obs_inc))
    assert out_norm.shape == (10,)
    assert np.isclose(np.sum(out_norm), 1.0, atol=1e-14)

    # 5) Ratio, Normratio, Asymmetry, Difference
    m_rat = load_mapping("Ratio", indata, "ch0", "ch1", "None:None", "b:sum")
    m_nrat = load_mapping("Normratio", indata, "ch0", "ch1", "None:None", "b:sum")
    m_asym = load_mapping("Asymmetry", indata, "ch0", "ch1", "None:None", "b:sum")
    m_diff = load_mapping("Difference", indata, "ch0", "ch1", "None:None", "b:sum")
    assert isinstance(m_rat, Ratio) and isinstance(m_nrat, Normratio)
    assert isinstance(m_asym, Asymmetry) and isinstance(m_diff, Difference)

    ch0_v = obs_inc[:10]
    ch1_a = obs_inc[10:60].reshape(10, 5).sum(axis=1)
    assert np.allclose(m_rat.compute_flat(ft.x, obs_inc), ch0_v / ch1_a)
    assert np.allclose(
        m_nrat.compute_flat(ft.x, obs_inc),
        (ch0_v / ch0_v.sum()) / (ch1_a / ch1_a.sum()),
    )
    assert np.allclose(m_asym.compute_flat(ft.x, obs_inc), (ch0_v - ch1_a) / (ch0_v + ch1_a))
    assert np.allclose(
        m_diff.compute_flat(ft.x, obs_inc),
        (ch0_v / ch0_v.sum()) - (ch1_a / ch1_a.sum()),
    )

    # 6) CompositeMapping combining inclusive + process-requiring mappings
    m_comp = CompositeMapping([m_norm, m_sel_proc, m_asym])
    assert m_comp.need_processes is True
    assert m_comp.skip_per_process is True
    out_comp = np.asarray(m_comp.compute_flat(ft.x, norm_proc))
    assert out_comp.shape == (30,)

    # Exact uncertainty propagation check vs central finite differences for nonlinear mappings
    for m_test in (m_norm, m_rat, m_nrat, m_asym, m_diff, m_comp):
        exp_v, aux = ft.expected_events(
            m_test,
            inclusive=True,
            compute_variance=True,
            compute_cov=True,
            profile=True,
        )
        cov_ad = aux[1]
        var_ad = aux[0]
        assert np.allclose(np.diag(cov_ad), var_ad, rtol=1e-12, atol=1e-12)

        # Central finite-difference Jacobian wrt x
        eps = 1e-6
        x0 = ft.x.copy()
        m_len = exp_v.size
        j_fd = np.zeros((m_len, ft.npar), dtype=np.float64)
        for k in range(ft.npar):
            xp = x0.copy()
            xm = x0.copy()
            xp[k] += eps
            xm[k] -= eps
            ft.x = xp
            ep, _ = ft.expected_events(m_test, inclusive=True, compute_variance=False, profile=True)
            ft.x = xm
            em, _ = ft.expected_events(m_test, inclusive=True, compute_variance=False, profile=True)
            j_fd[:, k] = (ep - em) / (2.0 * eps)
        ft.x = x0
        cov_fd = j_fd @ ft.cov @ j_fd.T
        assert np.allclose(cov_ad, cov_fd, rtol=1e-6, atol=1e-9), f"FD mismatch for {m_test.key}"

    # 7) AngularCoefficients & LamTung on helicity_indata
    m_ai = load_mapping("AngularCoefficients", helicity_indata, "ch_hel", "sig")
    m_lt = load_mapping("LamTung", helicity_indata, "ch_hel", "sig")
    assert isinstance(m_ai, AngularCoefficients) and isinstance(m_lt, LamTung)
    assert m_ai.has_data is False and m_lt.has_data is False
    norm_hel = np.asarray(helicity_indata.norm, dtype=np.float64)
    ais_out = np.asarray(m_ai.compute_flat(None, norm_hel)).reshape(3, 8)
    expected_ais = np.array([0.8, 0.2, 0.3, -0.1, 0.05, 0.02, -0.03, 0.01])
    assert np.allclose(ais_out, np.broadcast_to(expected_ais, (3, 8)), atol=1e-12)
    lt_out = np.asarray(m_lt.compute_flat(None, norm_hel))
    assert lt_out.shape == (3,)
    assert np.allclose(lt_out, 0.8 - 0.3, atol=1e-12)


def test_composite_mapping_cli(make_tensor_h5: Path, tmp_path: Path) -> None:
    """Verify `--compositeMapping` writes cross-mapping covariance matrix under `mappings/CompositeMapping`."""
    from rabbit import io_tools

    out_h5 = tmp_path / "composite_cli.hdf5"
    proc = subprocess.run(
        [
            sys.executable,
            str(RABBIT_FIT),
            str(make_tensor_h5),
            "-t",
            "0",
            "--unblind",
            "--saveHists",
            "--computeHistErrors",
            "--computeHistCov",
            "--compositeMapping",
            "-m",
            "Project",
            "ch1",
            "a",
            "-m",
            "Select",
            "ch0",
            "-o",
            str(tmp_path),
            "--outname",
            out_h5.name,
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    res = io_tools.get_fitresult(out_h5)
    assert "CompositeMapping" in res["mappings"]
    cm = res["mappings"]["CompositeMapping"]
    cov = cm["hist_postfit_inclusive_cov"].get().values()
    assert cov.shape == (20, 20)
    # Cross-block covariance between Project ch1 a (first 10 bins) and Select ch0 (last 10 bins) is non-zero
    assert np.max(np.abs(cov[:10, 10:])) > 0.0


# ---------------------------------------------------------------------------
# Priority 5: Regularization (`SVD`, `--regularizationStrength`, L-curve)
# ---------------------------------------------------------------------------


def test_svd_regularizer_1d_2d_3d_exact_and_fd(make_tensor_h5: Path, helicity_indata) -> None:
    """Verify SVD penalty in 1D, 2D, and 3D vanishes at initial expectations and matches FD gradients."""
    from rabbit.mappings import load_mapping
    from rabbit.regularization import SVD, load_regularizer
    from rabbit_jax.io_and_aux import JaxFitInputData

    indata = JaxFitInputData(str(make_tensor_h5))
    obs_60 = np.asarray(indata.sumw.sum(axis=-1), dtype=np.float64)

    # 1D SVD on ch0
    m1 = load_mapping("Select", indata, "ch0")
    reg1 = load_regularizer("SVD", m1, dtype=jnp.float64)
    assert isinstance(reg1, SVD) and reg1.ndims == 1
    reg1.set_expectations(jnp.zeros(1), jnp.asarray(obs_60))
    assert np.isclose(float(reg1.compute_nll_penalty(None, jnp.asarray(obs_60))), 0.0, atol=1e-15)

    # Perturb with alternating ripple -> positive curvature penalty, check gradient vs FD
    rng = np.random.default_rng(123)
    pert = obs_60 * (1.0 + 0.1 * rng.standard_normal(obs_60.shape))
    p1 = float(reg1.compute_nll_penalty(None, jnp.asarray(pert)))
    assert p1 > 0.0
    g_ad = np.asarray(jax.grad(lambda o: reg1.compute_nll_penalty(None, o))(jnp.asarray(pert)))
    eps = 1e-6
    for i in range(10):
        ep = pert.copy(); ep[i] += eps
        em = pert.copy(); em[i] -= eps
        fd_i = (float(reg1.compute_nll_penalty(None, jnp.asarray(ep))) - float(reg1.compute_nll_penalty(None, jnp.asarray(em)))) / (2 * eps)
        assert np.isclose(g_ad[i], fd_i, rtol=1e-6, atol=1e-8)

    # 2D SVD on ch1 (10 x 5)
    m2 = load_mapping("Select", indata, "ch1")
    reg2 = load_regularizer("SVD", m2, dtype=jnp.float64)
    assert reg2.ndims == 2
    reg2.set_expectations(jnp.zeros(1), jnp.asarray(obs_60))
    assert np.isclose(float(reg2.compute_nll_penalty(None, jnp.asarray(obs_60))), 0.0, atol=1e-15)
    assert float(reg2.compute_nll_penalty(None, jnp.asarray(pert))) > 0.0

    # 3D SVD on ch_3d (3 x 3 x 3)
    obs_hel = np.asarray(helicity_indata.sumw.sum(axis=-1), dtype=np.float64)
    m3 = load_mapping("Select", helicity_indata, "ch_3d")
    reg3 = load_regularizer("SVD", m3, dtype=jnp.float64)
    assert reg3.ndims == 3
    reg3.set_expectations(jnp.zeros(1), jnp.asarray(obs_hel))
    assert np.isclose(float(reg3.compute_nll_penalty(None, jnp.asarray(obs_hel))), 0.0, atol=1e-15)
    pert3 = obs_hel * (1.0 + 0.1 * rng.standard_normal(obs_hel.shape))
    assert float(reg3.compute_nll_penalty(None, jnp.asarray(pert3))) > 0.0


def test_svd_regularization_cli_strength_and_lcurve(make_tensor_h5: Path, tmp_path: Path) -> None:
    """Verify `-r SVD`, `--regularizationStrength`, `--lCurveScan`, and `--lCurveOptimize` end-to-end."""
    from rabbit import io_tools

    # 1) Compare unregularized vs weak tau (-4.0) vs strong tau (+3.0)
    out_unreg = tmp_path / "fit_unreg.hdf5"
    out_weak = tmp_path / "fit_svd_weak.hdf5"
    out_strong = tmp_path / "fit_svd_strong.hdf5"

    for out_p, extra in (
        (out_unreg, []),
        (out_weak, ["-r", "SVD", "Select", "ch0", "--regularizationStrength", "-4.0"]),
        (out_strong, ["-r", "SVD", "Select", "ch0", "--regularizationStrength", "3.0"]),
    ):
        p = subprocess.run(
            [
                sys.executable,
                str(RABBIT_FIT),
                str(make_tensor_h5),
                "-t",
                "0",
                "--unblind",
                *extra,
                "-o",
                str(tmp_path),
                "--outname",
                out_p.name,
            ],
            env=_cli_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p.returncode == 0, p.stderr

    r_unreg = io_tools.get_fitresult(out_unreg)
    r_weak = io_tools.get_fitresult(out_weak)
    r_strong = io_tools.get_fitresult(out_strong)

    lbls, p_unreg, _ = io_tools.get_pulls_and_constraints(r_unreg)
    _, p_weak, _ = io_tools.get_pulls_and_constraints(r_weak)
    _, p_strong, _ = io_tools.get_pulls_and_constraints(r_strong)
    _, p_pre, _ = io_tools.get_pulls_and_constraints(r_unreg, prefit=True)

    # Weak regularization (exp(-8) ~ 3.3e-4) stays very close to unregularized;
    # strong regularization (exp(+6) ~ 403) visibly shifts the solution smoothly toward the prior!
    dist_weak = float(np.linalg.norm(p_weak - p_unreg))
    dist_strong = float(np.linalg.norm(p_strong - p_unreg))
    assert dist_strong > dist_weak * 2.0 and dist_strong > 1e-3

    # Stronger regularization reduces the slope nuisances' deviation from prior (smoother ratio nexp/nexp0)
    slope_idxs = [i for i, nm in enumerate(lbls.tolist()) if "slope" in nm]
    assert np.linalg.norm(p_strong[slope_idxs] - p_pre[slope_idxs]) < np.linalg.norm(
        p_unreg[slope_idxs] - p_pre[slope_idxs]
    )

    # 2) Run --lCurveScan and --lCurveOptimize together and verify `lcurve` histograms in HDF5
    out_lc = tmp_path / "fit_lcurve.hdf5"
    p_lc = subprocess.run(
        [
            sys.executable,
            str(RABBIT_FIT),
            str(make_tensor_h5),
            "-t",
            "0",
            "--unblind",
            "-r",
            "SVD",
            "Select",
            "ch0",
            "--lCurveScan",
            "--lCurveOptimize",
            "-o",
            str(tmp_path),
            "--outname",
            out_lc.name,
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_lc.returncode == 0, p_lc.stderr

    r_lc = io_tools.get_fitresult(out_lc)
    assert "step_tau" in r_lc and "step_lcurve" in r_lc
    assert "best_tau" in r_lc and "best_lcurve" in r_lc

    step_tau = r_lc["step_tau"].get().values()
    step_lcurve = r_lc["step_lcurve"].get().values()
    best_tau = r_lc["best_tau"].get().values()
    best_lcurve = r_lc["best_lcurve"].get().values()

    assert step_tau.size >= 4 and step_lcurve.shape == step_tau.shape
    assert np.all(np.isfinite(step_tau)) and np.all(np.isfinite(step_lcurve))
    assert best_tau.size == 1 and best_lcurve.size == 1
    assert np.isfinite(float(best_tau[0])) and np.isfinite(float(best_lcurve[0]))
    # Optimized curvature is at least as high as every scanned curvature point
    assert float(best_lcurve[0]) >= float(np.max(step_lcurve)) - 1e-6


def test_lcurve_without_regularizer_fails_closed(make_tensor_h5: Path, tmp_path: Path) -> None:
    """`--lCurveScan` or `--lCurveOptimize` without `-r` must fail closed with non-zero rc."""
    for flag in ("--lCurveScan", "--lCurveOptimize"):
        p = subprocess.run(
            [
                sys.executable,
                str(RABBIT_FIT),
                str(make_tensor_h5),
                "-t",
                "0",
                "--unblind",
                flag,
                "-o",
                str(tmp_path),
                "--outname",
                "no_reg.hdf5",
            ],
            env=_cli_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p.returncode != 0
        assert not (tmp_path / "no_reg.hdf5").exists()
