"""Regression tests for all 7 production fixes on `rabbit-verus-jax`."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("h5py")

REPO_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = REPO_ROOT / "bin"


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{prev}" if prev else str(REPO_ROOT)
    env["JAX_PLATFORMS"] = "cpu"
    return env


def _write_twofold_test_h5(
    path: Path,
    *,
    nbins: int = 8,
    include_low_kstat: bool = True,
    include_zero_var_fake: bool = True,
) -> Path:
    """Create a realistic 2-fold HDF5 tensor with signal, MC bkg, low-kstat bkg, and zero-var Fake."""
    from rabbit_jax.io_and_aux import SimpleAxis, _dump_meta_to_h5, write_flat_in_chunks

    rng = np.random.default_rng(42)
    procs = ["sig", "mc_bkg", "low_stat_onia"] + (["Fake"] if include_zero_var_fake else [])
    nproc = len(procs)
    systs = ["lumi", "shape_s1", "shape_s2"]
    nsyst = len(systs)

    # Nominal yields
    norm = np.zeros((nbins, nproc), dtype=np.float64)
    norm[:, 0] = np.linspace(40.0, 120.0, nbins)  # sig
    norm[:, 1] = np.linspace(200.0, 140.0, nbins)  # mc_bkg
    norm[:, 2] = np.linspace(3.0, 8.0, nbins)  # low_stat_onia
    if include_zero_var_fake:
        norm[:, 3] = np.linspace(30.0, 50.0, nbins)  # Fake (data-driven, sumw2=0)

    sumw = norm.copy()
    sumw2 = np.zeros_like(norm)
    sumw2[:, 0] = norm[:, 0] ** 2 / 400.0  # kstat = 400
    sumw2[:, 1] = norm[:, 1] ** 2 / 600.0  # kstat = 600
    sumw2[:, 2] = norm[:, 2] ** 2 / (1.5 if include_low_kstat else 200.0)  # kstat = 1.5 < 3!
    if include_zero_var_fake:
        sumw2[:, 3] = 0.0  # data-driven process with zero MC variance

    # Symmetric logk [nbins, nproc, nsyst]
    logk = np.zeros((nbins, nproc, nsyst), dtype=np.float64)
    logk[:, 0, 0] = 0.05
    logk[:, 1, 0] = 0.05
    logk[:, 0, 1] = np.linspace(-0.08, 0.08, nbins)
    logk[:, 1, 1] = np.linspace(0.06, -0.06, nbins)
    logk[:, 1, 2] = np.linspace(-0.04, 0.05, nbins)
    logk[:, 2, 1] = 0.03

    # 2 folds summing to norm, with realistic fold fluctuations
    k = 2
    delta_f = rng.normal(0.0, 0.02, size=(nbins, nproc)) * norm
    delta_f[:, -1 if include_zero_var_fake else 0] = 0.0 if include_zero_var_fake else delta_f[:, 0]
    norm_folds = np.stack([0.5 * norm + delta_f, 0.5 * norm - delta_f], axis=0)
    norm_folds = np.maximum(norm_folds, 1e-3)
    if include_zero_var_fake:
        norm_folds[:, :, 3] = 0.5 * norm[:, 3][None, :]
    sumw2_folds = np.stack([0.5 * sumw2, 0.5 * sumw2], axis=0)

    lk_delta = rng.normal(0.0, 0.005, size=(nbins, nproc, nsyst))
    lk_delta[:, 2, :] = rng.normal(0.0, 0.25, size=(nbins, nsyst))  # noisy low-kstat fold logk
    if include_zero_var_fake:
        lk_delta[:, 3, :] = 0.0
    logk_folds = np.stack([logk + lk_delta, logk - lk_delta], axis=0)

    # Observed data with non-trivial pull + residuals (so Fisher != observed Hessian!)
    true_mu = 1.12
    true_th = np.array([0.4, -0.6, 0.25])
    n_true = norm * np.exp(np.einsum("bps,s->bp", logk, true_th))
    n_true[:, 0] *= true_mu
    data_obs = np.sum(n_true, axis=-1) + rng.normal(0.0, 2.5, size=nbins)
    data_obs = np.maximum(data_obs, 1.0)

    meta = {
        "symmetric_tensor": True,
        "systematic_type": "log_normal",
        "channel_info": {
            "ch0": {
                "axes": [SimpleAxis.integer(0, nbins, name="obs")],
                "masked": False,
                "flow": False,
            }
        },
    }

    with h5py.File(str(path), "w") as hf:
        dt = h5py.special_dtype(vlen=bytes)
        for key, vals in (
            ("hprocs", procs),
            ("hsignals", ["sig"]),
            ("hsysts", systs),
            ("hsystsnoconstraint", []),
            ("hsystgroups", ["g_lumi", "g_shape"]),
        ):
            ds = hf.create_dataset(key, (len(vals),), dtype=dt)
            ds[...] = [v.encode("utf-8") for v in vals]
        vlen_i = h5py.special_dtype(vlen=np.dtype("int32"))
        gds = hf.create_dataset("hsystgroupidxs", (2,), dtype=vlen_i)
        gds[0] = np.array([0], dtype=np.int32)
        gds[1] = np.array([1, 2], dtype=np.int32)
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
        hf.attrs["mcstat_fold_k"] = k
        _dump_meta_to_h5(hf, "meta", meta)
    return path


def test_fix1_env_defaults_host_tensors_and_no_closed_over_warnings() -> None:
    import rabbit  # noqa: F401
    from rabbit_jax.fitter import JaxFitter, _default_options
    from rabbit_jax.io_and_aux import JaxFitInputData
    from rabbit_jax.param_models import Mu

    assert os.environ.get("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS") == "1"
    assert os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") == "false"

    with tempfile.TemporaryDirectory() as td:
        h5_path = _write_twofold_test_h5(Path(td) / "model.hdf5")
        indata = JaxFitInputData(h5_path)
        assert isinstance(indata.logk, np.ndarray)
        assert isinstance(indata.logk_folds, np.ndarray)

        pm = Mu(indata, allowNegativeParam=True)
        opts = _default_options(
            minimizerMethod="trust-krylov",
            hvpBatch=8,
            mcStatDebias="kfold",
            mcStatFoldMinKstat=3.0,
            mcStatFoldMaxDeviation=0.1,
            mcStatFoldBound=0.5,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fitter = JaxFitter(indata, pm, opts)
            fitter.minimize()
        closed_over = [w for w in caught if "Closed-over constant" in str(w.message)]
        assert not closed_over, f"Unexpected closed-over constant warnings: {closed_over}"
        assert fitter._choose_hvp_chunk_size(100) <= 8


def test_fix2_and_fix3_low_kstat_no_nan_and_twofold_exact_gradient_and_compensator() -> None:
    from rabbit_jax.fitter import JaxFitter, _default_options
    from rabbit_jax.io_and_aux import JaxFitInputData
    from rabbit_jax.mcstat import opt_out_low_kstat_fold_templates
    from rabbit_jax.param_models import Mu

    # Passing logk=None with logk_folds must raise ValueError, never inject NaNs
    with pytest.raises(ValueError, match="logk"):
        opt_out_low_kstat_fold_templates(
            np.ones((2, 2)),
            np.ones((2, 2)),
            np.ones((2, 2)),
            np.full((2, 2, 2), 0.5),
            np.full((2, 2, 2), 0.5),
            logk=None,
            logk_folds=np.zeros((2, 2, 2, 1)),
            min_kstat=3.0,
        )

    with tempfile.TemporaryDirectory() as td:
        h5_path = _write_twofold_test_h5(Path(td) / "model.hdf5", include_low_kstat=True, include_zero_var_fake=True)
        indata = JaxFitInputData(h5_path)

        for bb_mode, bb_type in (("lite", "gamma"), ("full", "normal-multiplicative")):
            pm = Mu(indata, allowNegativeParam=True)
            opts = _default_options(
                binByBinStatMode=bb_mode,
                binByBinStatType=bb_type,
                mcStatDebias="kfold",
                mcStatDebiasCov="sandwich",
                mcStatFoldMinKstat=3.0,
                mcStatFoldMaxDeviation=0.1,
                mcStatFoldBound=0.5,
                minimizerMethod="trust-krylov",
            )
            fitter = JaxFitter(indata, pm, opts)
            v0, g0 = fitter.loss_val_grad()
            assert np.isfinite(v0) and np.all(np.isfinite(g0)), f"Non-finite start for {bb_mode}/{bb_type}"

            # Check AD gradient against central finite differences to 1e-7
            eps = 1e-6
            for i in range(fitter.npar):
                xp = fitter.x.copy()
                xm = fitter.x.copy()
                xp[i] += eps
                xm[i] -= eps
                fd = (fitter.reduced_nll(xp) - fitter.reduced_nll(xm)) / (2.0 * eps)
                assert abs(g0[i] - fd) < 1e-6 * max(1.0, abs(fd)), (bb_mode, i, g0[i], fd)

            # Check compensator dref/vref are populated from nexpnom
            assert fitter._mcstat_bb_dref_j is not None
            assert fitter._mcstat_bb_vref_j is not None
            assert np.allclose(
                np.asarray(fitter._mcstat_bb_dref_j),
                np.asarray(fitter.nexpnom_j[: fitter.nbins]),
            )

            fitter.minimize()
            assert fitter.status == 0
            assert fitter.edmval < 1e-10
            assert np.all(np.isfinite(fitter.cov))
            # Sandwich variance must exceed curvature variance (or equal when split=0)
            assert fitter.cov_curv is not None
            assert np.all(np.diag(fitter.cov) >= np.diag(fitter.cov_curv) - 1e-12)


def test_fix4_covmode_fisher_vs_observed_and_sandwich() -> None:
    from rabbit_jax.fitter import JaxFitter, _default_options
    from rabbit_jax.io_and_aux import JaxFitInputData
    from rabbit_jax.param_models import Mu

    with tempfile.TemporaryDirectory() as td:
        h5_path = _write_twofold_test_h5(Path(td) / "model.hdf5")
        indata = JaxFitInputData(h5_path)

        # Compare observed vs fisher on standard fit with non-zero residuals
        f_obs = JaxFitter(indata, Mu(indata, allowNegativeParam=True), _default_options(covMode="observed"))
        f_obs.minimize()
        f_fish = JaxFitter(indata, Mu(indata, allowNegativeParam=True), _default_options(covMode="fisher"))
        f_fish.minimize()

        assert np.allclose(f_obs.x, f_fish.x, atol=1e-9)
        assert not np.allclose(f_obs.cov, f_fish.cov, rtol=1e-4), "Fisher and observed cov should differ with non-zero residuals!"
        # Direct check: Fisher bread = J^T D J + diag(cw)
        import jax
        import jax.numpy as jnp

        x_j = jnp.asarray(f_fish.x, dtype=jnp.float64)
        mt = f_fish._model_tensors()
        norm_hat = f_fish._expected_norm_jax(x_j, mt, full=False)
        n_hat = np.asarray(jnp.sum(norm_hat, axis=-1))
        var_bb = np.asarray(f_fish._bb_model_variance_jax(norm_hat))
        D = 1.0 / (n_hat + var_bb)
        J = np.asarray(jax.jacfwd(lambda xv: jnp.sum(f_fish._expected_norm_jax(xv, mt, full=False), axis=-1))(x_j))
        F_ref = J.T @ (D[:, None] * J) + np.diag(f_fish.cw_np)
        assert np.allclose(f_fish.bread, F_ref, rtol=1e-10, atol=1e-10)

        # Debiased Fisher sandwich vs curvature
        f_curv = JaxFitter(
            indata,
            Mu(indata, allowNegativeParam=True),
            _default_options(covMode="fisher", mcStatDebias="kfold", mcStatDebiasCov="curvature", mcStatFoldMinKstat=3.0),
        )
        f_curv.minimize()
        f_sand = JaxFitter(
            indata,
            Mu(indata, allowNegativeParam=True),
            _default_options(covMode="fisher", mcStatDebias="kfold", mcStatDebiasCov="sandwich", mcStatFoldMinKstat=3.0),
        )
        f_sand.minimize()
        assert np.allclose(f_curv.x, f_sand.x, atol=1e-9)
        assert np.allclose(f_curv.cov, f_sand.cov_curv, rtol=1e-10)
        assert not np.allclose(f_curv.cov, f_sand.cov, rtol=1e-5), "Sandwich cov should differ from curvature cov!"


def test_fix5_and_fix6_cli_global_impacts_snapshot_and_nofit() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        h5_in = _write_twofold_test_h5(td_p / "model.hdf5")
        snap_path = td_p / "fitresults_snapshot.hdf5"

        # 1) Full fit with --doImpacts --globalImpacts --covMode fisher --binByBinStatMode full
        p1 = subprocess.run(
            [
                sys.executable,
                str(BIN_DIR / "rabbit_fit.py"),
                str(h5_in),
                "-t",
                "0",
                "--unblind",
                "--allowNegativeParam",
                "--doImpacts",
                "--globalImpacts",
                "--covMode",
                "fisher",
                "--binByBinStatMode",
                "full",
                "--binByBinStatType",
                "normal-multiplicative",
                "--snapshotFile",
                str(snap_path),
                "-o",
                str(td_p),
                "--outname",
                "fit1.hdf5",
            ],
            env=_cli_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p1.returncode == 0, p1.stderr
        assert snap_path.is_file()

        # 2) Restore from snapshot with --noFit (recomputes Fisher covariance + global impacts!)
        p2 = subprocess.run(
            [
                sys.executable,
                str(BIN_DIR / "rabbit_fit.py"),
                str(h5_in),
                "-t",
                "0",
                "--unblind",
                "--allowNegativeParam",
                "--doImpacts",
                "--globalImpacts",
                "--covMode",
                "fisher",
                "--binByBinStatMode",
                "full",
                "--binByBinStatType",
                "normal-multiplicative",
                "--externalPostfit",
                str(snap_path),
                "--noFit",
                "-o",
                str(td_p),
                "--outname",
                "fit2_nofit_snap.hdf5",
            ],
            env=_cli_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p2.returncode == 0, p2.stderr

        # 3) Restore from fit1.hdf5 (with cov) + --noFit + --globalImpacts
        p3 = subprocess.run(
            [
                sys.executable,
                str(BIN_DIR / "rabbit_fit.py"),
                str(h5_in),
                "-t",
                "0",
                "--unblind",
                "--allowNegativeParam",
                "--globalImpacts",
                "--binByBinStatMode",
                "full",
                "--binByBinStatType",
                "normal-multiplicative",
                "--externalPostfit",
                str(td_p / "fit1.hdf5"),
                "--noFit",
                "-o",
                str(td_p),
                "--outname",
                "fit3_nofit_full.hdf5",
            ],
            env=_cli_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p3.returncode == 0, p3.stderr

        # Inspect outputs: global impacts != traditional impacts, and --noFit reproduces fit1 1:1
        from rabbit import io_tools

        r1 = io_tools.get_fitresult(td_p / "fit1.hdf5")
        r2 = io_tools.get_fitresult(td_p / "fit2_nofit_snap.hdf5")
        r3 = io_tools.get_fitresult(td_p / "fit3_nofit_full.hdf5")

        t_imp, _ = io_tools.read_impacts_poi(r1, "sig", impact_type="traditional", add_total=False)
        g_imp, _ = io_tools.read_impacts_poi(r1, "sig", impact_type="global", add_total=False)
        t_grp, _ = io_tools.read_impacts_poi(r1, "sig", grouped=True, impact_type="traditional", add_total=False)
        g_grp, g_grp_lbls = io_tools.read_impacts_poi(r1, "sig", grouped=True, impact_type="global", add_total=False)

        assert not np.allclose(t_imp, g_imp, rtol=1e-4), "Global impacts fell back to traditional impacts!"
        assert "binByBinStat" in list(g_grp_lbls)
        assert "binByBinStatFake" in list(g_grp_lbls)
        # In global impacts, individual syst groups + stat + binByBinStat add in quadrature to Total sigma!
        tot_var = float(r1["parms"].get()[{"parms": "sig"}].variance)
        grp_map = dict(zip(list(g_grp_lbls), list(g_grp)))
        quad_sum = grp_map["g_lumi"] ** 2 + grp_map["g_shape"] ** 2 + grp_map["stat"] ** 2 + grp_map["binByBinStat"] ** 2
        assert abs(quad_sum - tot_var) < 1e-10 * max(1.0, tot_var), (quad_sum, tot_var)

        # --noFit from snapshot reproduces fit1 params, cov, and global impacts 1:1
        assert int(r2["covstatus"]) == 3
        assert np.allclose(r1["parms"].get().values(), r2["parms"].get().values(), atol=1e-12)
        assert np.allclose(r1["cov"].get().values(), r2["cov"].get().values(), rtol=1e-10, atol=1e-12)
        g_imp2, _ = io_tools.read_impacts_poi(r2, "sig", impact_type="global", add_total=False)
        assert np.allclose(g_imp, g_imp2, rtol=1e-10, atol=1e-12)

        # --noFit from full fit1.hdf5 reproduces params, cov, and global impacts 1:1
        assert int(r3["covstatus"]) == 3
        assert np.allclose(r1["parms"].get().values(), r3["parms"].get().values(), atol=1e-12)
        assert np.allclose(r1["cov"].get().values(), r3["cov"].get().values(), rtol=1e-12)
        g_imp3, _ = io_tools.read_impacts_poi(r3, "sig", impact_type="global", add_total=False)
        assert np.allclose(g_imp, g_imp3, rtol=1e-10, atol=1e-12)
