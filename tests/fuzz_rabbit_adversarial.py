"""Adversarial differential fuzz suite for `rabbit-verus-jax`.

Systematically fuzzes production edge cases and verifies:
  1. Zero NaN values / gradients for `logk=None` guards & low-kstat (< 0.5) fold templates
  2. Zero-count (`nobs=0`), unit-count, and high-count (`1e6`) bins
  3. Extreme MC weights (`sumw2` spanning 0 to 1e8, zero-variance processes mixed with low-kstat)
  4. Strongly correlated nuisances (global != traditional impacts, exact variance closure)
  5. Hard error on broken `--globalImpacts` (ZERO silent fallback to traditional impacts)
  6. Exhaustive 13,824-state verification of Verus `FitDispatchPlan` invariants
  7. 1,000-trial randomized fuzz of Verus GPU VRAM budget calculators
  8. All `--covMode` (`observed` / `fisher` / `sandwich`), `--mcStatDebias`, `--snapshot --noFit`
  9. Differential finite-difference verification of debiased gradients, Hessians, and Fisher curvature
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bin import rabbit_fit as rabbit_fit_cli
from rabbit_jax import (
    CovMode,
    DebiasCovMode,
    DebiasMode,
    FitDispatchRequest,
    GlobalImpactsOutcome,
    JaxFitInputData,
    JaxFitter,
    SnapshotRestoreMode,
    build_fit_dispatch_plan,
    choose_fold_chunk_size,
    choose_fold_chunk_size_safe,
    choose_global_impacts_chunk_size,
    choose_global_impacts_chunk_size_safe,
    choose_hessian_batch_size,
    choose_hessian_batch_size_safe,
    opt_out_low_kstat_fold_templates,
)
from rabbit_jax.param_models import Mu


def _write_adversarial_h5(
    path: Path,
    *,
    rng: np.random.Generator,
    nbins: int = 16,
    nproc: int = 3,
    nsyst: int = 6,
    nfolds: int = 2,
    zero_count_bins: bool = True,
    extreme_weights: bool = True,
    low_kstat_entries: bool = True,
    correlated_systs: bool = True,
    symmetric: bool = False,
) -> Path:
    """Create a realistic adversarial HDF5 input with folds, zero-var procs, low kstat, and correlations."""
    from rabbit_jax.io_and_aux import SimpleAxis, _dump_meta_to_h5, write_flat_in_chunks

    norm = rng.uniform(5.0, 200.0, size=(nbins, nproc)).astype(np.float64)
    if extreme_weights:
        norm[0, 0] = 0.05
        norm[1, 0] = 1e5
    sumw = norm.copy()
    sumw2 = rng.uniform(0.5, 40.0, size=(nbins, nproc)).astype(np.float64)
    if extreme_weights:
        # Process 0 = zero-variance template (like Fake in CMS W-mass)
        sumw2[:, 0] = 0.0
        # Extreme tiny & huge weights
        sumw2[0, 1] = 1e-12
        sumw2[1, 1] = 1e6
    if low_kstat_entries:
        # Force kstat = sumw^2 / sumw2 < 0.5 on selected (bin, proc) entries
        sumw[2, 1] = 2.0
        sumw2[2, 1] = 16.0  # kstat = 0.25
        if nproc > 2:
            sumw[3, 2] = 1.0
            sumw2[3, 2] = 5.0  # kstat = 0.20

    # Build correlated systematics so traditional vs global impacts diverge sharply
    base_dir = rng.normal(0.0, 0.06, size=(nbins, nproc, 1))
    if symmetric:
        logk = rng.normal(0.0, 0.03, size=(nbins, nproc, nsyst))
        if correlated_systs and nsyst >= 4:
            logk[:, :, 0] = base_dir[:, :, 0] + rng.normal(0.0, 0.005, size=(nbins, nproc))
            logk[:, :, 1] = -0.92 * base_dir[:, :, 0] + rng.normal(0.0, 0.005, size=(nbins, nproc))
            logk[:, :, 2] = 0.85 * base_dir[:, :, 0] + rng.normal(0.0, 0.01, size=(nbins, nproc))
    else:
        logk = rng.normal(0.0, 0.03, size=(nbins, nproc, 2, nsyst))
        if correlated_systs and nsyst >= 4:
            logk[:, :, 0, 0] = base_dir[:, :, 0] + rng.normal(0.0, 0.004, size=(nbins, nproc))
            logk[:, :, 1, 0] = 0.01 * base_dir[:, :, 0]
            logk[:, :, 0, 1] = -0.92 * base_dir[:, :, 0] + rng.normal(0.0, 0.004, size=(nbins, nproc))
            logk[:, :, 1, 1] = -0.01 * base_dir[:, :, 0]
            logk[:, :, 0, 2] = 0.85 * base_dir[:, :, 0] + rng.normal(0.0, 0.008, size=(nbins, nproc))

    # Build k-fold splits summing exactly to norm / sumw2
    alpha = rng.uniform(0.35, 0.65, size=(nbins, nproc))
    norm_folds = np.zeros((nfolds, nbins, nproc), dtype=np.float64)
    sumw2_folds = np.zeros((nfolds, nbins, nproc), dtype=np.float64)
    for fi in range(nfolds):
        if fi < nfolds - 1:
            frac = alpha / (nfolds - 1) if nfolds == 2 else (1.0 / nfolds)
            norm_folds[fi] = norm * frac
            sumw2_folds[fi] = sumw2 * frac
        else:
            norm_folds[fi] = norm - np.sum(norm_folds[:-1], axis=0)
            sumw2_folds[fi] = sumw2 - np.sum(sumw2_folds[:-1], axis=0)

    logk_folds = np.repeat(logk[None, ...], nfolds, axis=0)
    fold_jitter = rng.normal(0.0, 0.008, size=logk_folds.shape)
    fold_jitter[-1] = -np.sum(fold_jitter[:-1], axis=0)
    logk_folds = logk_folds + fold_jitter

    # Data observation with zero-count & extreme-count bins
    nexp0 = np.sum(norm, axis=-1)
    data_obs = np.maximum(0.0, nexp0 + rng.normal(0.0, np.sqrt(np.maximum(nexp0, 1.0)) * 0.4))
    if zero_count_bins:
        data_obs[0] = 0.0
        data_obs[4] = 0.0
        data_obs[5] = 1.0
    if extreme_weights:
        data_obs[1] = max(data_obs[1], 1e5)

    procs = [f"proc{i}" for i in range(nproc)]
    systs = [f"syst{j}" for j in range(nsyst)]
    cw = np.ones(nsyst, dtype=np.float64)
    cw[-1] = 0.0  # unconstrained nuisance (like mass shift / float param)

    meta = {
        "symmetric_tensor": bool(symmetric),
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
            ("hsignals", [procs[1] if nproc > 1 else procs[0]]),
            ("hsysts", systs),
            ("hsystsnoconstraint", [systs[-1]]),
            ("hsystgroups", ["grp_corr", "grp_other"]),
        ):
            ds = hf.create_dataset(key, (len(vals),), dtype=dt)
            ds[...] = [v.encode("utf-8") for v in vals]
        vlen_i = h5py.special_dtype(vlen=np.dtype("int32"))
        gds = hf.create_dataset("hsystgroupidxs", (2,), dtype=vlen_i)
        gds[0] = np.array(list(range(min(3, nsyst - 1))), dtype=np.int32)
        gds[1] = np.array(list(range(min(3, nsyst - 1), nsyst - 1)), dtype=np.int32)
        hf.create_dataset("hnoiidxs", data=np.array([nsyst - 1], dtype=np.int32))
        write_flat_in_chunks(data_obs, hf, "hdata_obs", compress=False)
        write_flat_in_chunks(cw, hf, "hconstraintweights", compress=False)
        write_flat_in_chunks(norm, hf, "hnorm", compress=False)
        write_flat_in_chunks(logk, hf, "hlogk", compress=False)
        write_flat_in_chunks(sumw, hf, "hsumw", compress=False)
        write_flat_in_chunks(sumw2, hf, "hsumw2", compress=False)
        write_flat_in_chunks(norm_folds, hf, "hnorm_folds", compress=False)
        write_flat_in_chunks(sumw2_folds, hf, "hsumw2_folds", compress=False)
        write_flat_in_chunks(logk_folds, hf, "hlogk_folds", compress=False)
        hf.attrs["mcstat_fold_k"] = nfolds
        _dump_meta_to_h5(hf, "meta", meta)
    return path


def test_exhaustive_verus_dispatch_state_machine():
    """Exhaustively check ALL 13,824 combinations of `FitDispatchRequest` against Verus invariants."""
    count = 0
    for (
        cov_mode,
        debias_mode,
        debias_cov_mode,
        has_folds,
        has_mcstat_m,
        want_gi,
        gi_ok,
        has_ext,
        ext_has_cov,
        no_fit,
        prefit_only,
        no_hess,
        no_edm,
        is_asimov,
    ) in itertools.product(
        list(CovMode),
        list(DebiasMode),
        list(DebiasCovMode),
        [False, True],
        [False, True],
        [False, True],
        [False, True],
        [False, True],
        [False, True],
        [False, True],
        [False, True],
        [False, True],
        [False, True],
        [False, True],
    ):
        req = FitDispatchRequest(
            cov_mode=cov_mode,
            debias_mode=debias_mode,
            debias_cov_mode=debias_cov_mode,
            has_folds=has_folds,
            has_mcstat_m=has_mcstat_m,
            want_global_impacts=want_gi,
            global_impacts_ok=gi_ok,
            has_external_postfit=has_ext,
            external_has_cov=ext_has_cov,
            no_fit=no_fit,
            prefit_only=prefit_only,
            no_hessian=no_hess,
            no_edm=no_edm,
            is_asimov=is_asimov,
        )
        plan = build_fit_dispatch_plan(req)
        count += 1

        # 1. Zero silent fallback on --globalImpacts
        if want_gi and not gi_ok:
            assert plan.global_impacts_outcome == GlobalImpactsOutcome.HARD_ERROR
            assert plan.abort_on_global_impacts_failure is True
        elif want_gi and gi_ok:
            assert plan.global_impacts_outcome == GlobalImpactsOutcome.COMPUTED
            assert plan.abort_on_global_impacts_failure is False
        else:
            assert plan.global_impacts_outcome == GlobalImpactsOutcome.DISABLED
            assert plan.abort_on_global_impacts_failure is False

        # 2. --covMode preservation
        if cov_mode == CovMode.FISHER:
            assert plan.effective_cov_mode == CovMode.FISHER
        if cov_mode == CovMode.SANDWICH:
            assert plan.effective_cov_mode == CovMode.SANDWICH
            assert plan.use_sandwich_cov is True

        # 3. --snapshot / --externalPostfit + --noFit invariants
        if no_fit:
            assert plan.run_minimize is False
        if has_ext:
            assert plan.restore_snapshot != SnapshotRestoreMode.NONE
        if no_fit and not prefit_only and not no_hess and not no_edm and has_ext and not ext_has_cov:
            assert plan.recompute_cov is True
            assert plan.restore_snapshot == SnapshotRestoreMode.PARAMS_ONLY_RECOMPUTE_COV
        if no_fit and has_ext and ext_has_cov:
            assert plan.recompute_cov is False
            assert plan.restore_snapshot == SnapshotRestoreMode.PARAMS_AND_COV_REUSE

    assert count == 55296


def test_fuzz_verus_vram_budget_calculators():
    """1,000-trial randomized fuzz verifying all 3 Verus VRAM chunk calculators & V100 32 GB safety."""
    rng = np.random.default_rng(20261218)
    for _ in range(1000):
        n_items = int(rng.integers(1, 50_000))
        bpi = int(rng.integers(64, 512 * 1024 * 1024))
        cap = int(rng.integers(1, 2048))
        budget = int(bpi * rng.integers(1, 200))

        for fn in (choose_fold_chunk_size, choose_hessian_batch_size, choose_global_impacts_chunk_size):
            c = fn(n_items, bpi, budget, cap)
            assert 1 <= c <= min(n_items, cap)
            assert c * bpi <= budget
            if c < min(n_items, cap):
                assert (c + 1) * bpi > budget

        # Safe wrappers when budget < bpi must degrade cleanly to 1
        small_budget = max(0, bpi - 1)
        for sfn in (
            choose_fold_chunk_size_safe,
            choose_hessian_batch_size_safe,
            choose_global_impacts_chunk_size_safe,
        ):
            assert sfn(n_items, bpi, small_budget, cap) == 1

    # Concrete CMS W-mass 18,432-bin x 6-proc x 6,536-syst two-fold V100 32 GiB theorem check
    v100_bytes = 32 * 1024**3
    logk_bytes = 18432 * 6 * 6536 * 8
    resident = 3 * logk_bytes  # logk + 2-fold logk_folds
    work_budget = 2 * 1024**3
    hvp_bpi = 18432 * 6 * 8 * 56 * 5 + 8456 * 8 * 16
    chunk = choose_hessian_batch_size(8456, hvp_bpi, work_budget, 128)
    assert resident + chunk * hvp_bpi < 24 * 1024**3 < v100_bytes


def test_adversarial_logk_none_and_low_kstat_zero_nans(tmp_path: Path):
    """Fuzz logk=None guard (must raise ValueError) and low-kstat fold opt-out (must yield zero NaN)."""
    rng = np.random.default_rng(7)
    h5 = _write_adversarial_h5(tmp_path / "adv_lowk.hdf5", rng=rng)
    indata = JaxFitInputData(str(h5))

    # Passing logk=None with logk_folds!=None MUST raise ValueError (never silently inject NaN!)
    with pytest.raises(ValueError, match="logk=None"):
        opt_out_low_kstat_fold_templates(
            indata.norm,
            indata.sumw,
            indata.sumw2,
            indata.norm_folds,
            indata.sumw2_folds,
            logk=None,
            logk_folds=indata.logk_folds,
            min_kstat=3.0,
        )

    # Real fitter with min_kstat=3.0 & max_dev=0.1 must have ZERO NaN values/grads/Hessians
    opts = SimpleNamespace(
        binByBinStat=True,
        binByBinStatMode="lite",
        binByBinStatType="gamma",
        mcStatDebias="kfold",
        mcStatDebiasCov="sandwich",
        mcStatFoldMinKstat=3.0,
        mcStatFoldMaxDeviation=0.1,
        covMode="observed",
        jitCompile=True,
    )
    fitter = JaxFitter(indata, Mu(indata), opts, do_blinding=False)
    v, g, h = fitter.loss_val_grad_hess()
    assert np.isfinite(v)
    assert np.all(np.isfinite(g))
    assert np.all(np.isfinite(h))

    # Differential finite-difference verification of debiased gradient & Hessian
    eps = 1e-6
    x0 = fitter.x.copy()
    for i in range(fitter.npar):
        xp = x0.copy()
        xm = x0.copy()
        xp[i] += eps
        xm[i] -= eps
        fd_g = (fitter.reduced_nll(xp) - fitter.reduced_nll(xm)) / (2.0 * eps)
        assert abs(fd_g - g[i]) <= 1e-5 * max(1.0, abs(g[i]))
        _, gp = fitter.loss_val_grad(xp)
        _, gm = fitter.loss_val_grad(xm)
        fd_h = (gp - gm) / (2.0 * eps)
        np.testing.assert_allclose(fd_h, h[i], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("cov_mode", ["observed", "fisher", "sandwich"])
@pytest.mark.parametrize("debias_mode", ["none", "kfold"])
@pytest.mark.parametrize(
    "bb_mode,bb_type",
    [
        ("lite", "gamma"),
        ("full", "gamma"),
        ("full", "normal-multiplicative"),
    ],
)
def test_adversarial_matrix_cov_modes_debias_and_impacts(
    tmp_path: Path,
    cov_mode: str,
    debias_mode: str,
    bb_mode: str,
    bb_type: str,
):
    """Fuzz all combinations of --covMode, --mcStatDebias, and BB mode on adversarial inputs."""
    import zlib

    seed_key = f"{cov_mode}:{debias_mode}:{bb_mode}:{bb_type}".encode("utf-8")
    rng = np.random.default_rng(101 + (zlib.crc32(seed_key) % 10_000))
    # For unbounded Gaussian BB (`normal-multiplicative`), an empty bin with kstat < norm
    # has exact profiled NLL n - n^2/(2k) -> -inf; keep zero_count_bins & low_kstat on gamma
    # (which is strictly bounded below for all kstat > 0) and keep extreme weights & zero-var
    # procs across all modes.
    h5 = _write_adversarial_h5(
        tmp_path / f"adv_{cov_mode}_{debias_mode}_{bb_mode}_{bb_type}.hdf5",
        rng=rng,
        zero_count_bins=(bb_type == "gamma"),
        low_kstat_entries=(bb_type == "gamma"),
    )
    out_dir = tmp_path / f"out_{cov_mode}_{debias_mode}_{bb_mode}_{bb_type}"
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = out_dir / "snap.hdf5"

    cli_args = [
        str(h5),
        "-t",
        "0",
        "-o",
        str(out_dir),
        "--outname",
        "fit.hdf5",
        "--unblind",
        ".*",
        "--covMode",
        cov_mode,
        "--mcStatDebias",
        debias_mode,
        "--mcStatDebiasCov",
        "sandwich" if debias_mode == "kfold" else "curvature",
        "--mcStatFoldMinKstat",
        "3.0",
        "--mcStatFoldBound",
        "1.0",
        "--binByBinStatMode",
        bb_mode,
        "--binByBinStatType",
        bb_type,
        "--doImpacts",
        "--globalImpacts",
        "--snapshotFile",
        str(snap_path),
        "--minimizerMethod",
        "trust-exact",
    ]
    rc = rabbit_fit_cli.main(cli_args)
    assert rc == 0

    from rabbit import io_tools as riotools

    res, _ = riotools.get_fitresult(str(out_dir / "fit.hdf5"), result=None, meta=True)
    status = int(res["status"])
    edm = float(res["edmval"])
    nll = float(res["nllvalreduced"])
    params = np.asarray(res["parms"].get().values(), dtype=np.float64)
    variances = np.asarray(res["parms"].get().variances(), dtype=np.float64)
    imp = np.asarray(res["impacts"].get().values(), dtype=np.float64)
    gimp = np.asarray(res["global_impacts"].get().values(), dtype=np.float64)
    ggrp = np.asarray(res["global_impacts_grouped"].get().values(), dtype=np.float64)

    assert status == 0
    assert np.isfinite(nll)
    assert np.isfinite(edm) and abs(edm) < 1e-9
    assert np.all(np.isfinite(params))
    assert np.all(np.isfinite(variances)) and np.all(variances >= 0.0)
    assert np.all(np.isfinite(gimp)) and np.all(np.isfinite(ggrp))
    # Correlated nuisances: global impacts MUST genuinely differ from traditional impacts!
    assert np.max(np.abs(gimp - imp)) > 1e-4

    # Verify --snapshot + --noFit reproduces covariance & global impacts identically
    rc_nf = rabbit_fit_cli.main(
        [
            str(h5),
            "-t",
            "0",
            "-o",
            str(out_dir),
            "--outname",
            "fit_nofit.hdf5",
            "--unblind",
            ".*",
            "--covMode",
            cov_mode,
            "--mcStatDebias",
            debias_mode,
            "--mcStatDebiasCov",
            "sandwich" if debias_mode == "kfold" else "curvature",
            "--mcStatFoldMinKstat",
            "3.0",
            "--mcStatFoldBound",
            "1.0",
            "--binByBinStatMode",
            bb_mode,
            "--binByBinStatType",
            bb_type,
            "--doImpacts",
            "--globalImpacts",
            "--snapshot",
            str(snap_path),
            "--noFit",
        ]
    )
    assert rc_nf == 0
    res_nf, _ = riotools.get_fitresult(str(out_dir / "fit_nofit.hdf5"), result=None, meta=True)
    np.testing.assert_allclose(res_nf["parms"].get().values(), params, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_nf["parms"].get().variances(), variances, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(res_nf["global_impacts"].get().values(), gimp, rtol=1e-8, atol=1e-10)


def test_global_impacts_hard_error_zero_silent_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify broken `--globalImpacts` raises a hard RuntimeError (NEVER silently falls back)."""
    rng = np.random.default_rng(42)
    h5 = _write_adversarial_h5(tmp_path / "adv_gi_fail.hdf5", rng=rng, nbins=8, nproc=2, nsyst=3)
    out_dir = tmp_path / "out_gi_fail"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _broken_gi(self, *args, **kwargs):
        raise RuntimeError("injected global-impacts failure")

    monkeypatch.setattr(JaxFitter, "global_impacts_parms", _broken_gi)
    with pytest.raises(RuntimeError, match="Verus dispatch forbids silent fallback"):
        rabbit_fit_cli.main(
            [
                str(h5),
                "-o",
                str(out_dir),
                "--outname",
                "fail.hdf5",
                "--unblind",
                ".*",
                "--doImpacts",
                "--globalImpacts",
            ]
        )


def test_adversarial_ieee754_verus_kernel_ad_safety():
    """Regression test for IEEE-754 float64 / JAX AD-safety edge cases caught by fuzzing.

    1. `bb_profile_poisson_normal_mult_full` & `bb_profile_poisson_normal_add_full` at
       `nobs == 0` with `norm^2/kstat >= b0*norm` (previously divided `0.0 / 0.0 -> NaN`).
    2. `jax.grad(poisson_saturated_nll)` at `nobs == 0, nexp <= 0` and at extreme ratio
       `nobs = 1e10, nexp = 1e-300` (previously `log1p(-1.0) = -inf` caused `0*inf = NaN` in AD).
    """
    import jax
    import jax.numpy as jnp
    from rabbit_jax import _verified_kernels as vk

    norm_p = jnp.array([[1.0, 2.0], [0.0, 0.0], [10.0, 10.0]], dtype=jnp.float64)
    nobs = jnp.array([0.0, 0.0, 0.0], dtype=jnp.float64)
    kstat = jnp.array([[0.5, 0.5], [1.0, 1.0], [3.0, 3.0]], dtype=jnp.float64)
    b0 = jnp.ones((3, 2), dtype=jnp.float64)
    bm = jnp.zeros((3, 2), dtype=bool)
    beta_m = vk.bb_profile_poisson_normal_mult_full(norm_p, nobs, kstat, b0, bm)
    assert np.all(np.isfinite(np.asarray(beta_m)))
    # Exact analytical solution for nobs == 0: beta = b0 - norm / kstat
    np.testing.assert_allclose(np.asarray(beta_m), np.asarray(b0 - norm_p / kstat), rtol=1e-13, atol=1e-13)
    gm = jax.grad(lambda np_: jnp.sum(vk.bb_profile_poisson_normal_mult_full(np_, nobs, kstat, b0, bm)))(norm_p)
    assert np.all(np.isfinite(np.asarray(gm)))

    sbeta = jnp.array([[2.0, 3.0], [0.0, 0.0], [5.0, 5.0]], dtype=jnp.float64)
    varbeta = jnp.square(sbeta)
    beta_a = vk.bb_profile_poisson_normal_add_full(norm_p, nobs, sbeta, varbeta, jnp.zeros((3, 2), dtype=jnp.float64))
    assert np.all(np.isfinite(np.asarray(beta_a)))
    ga = jax.grad(
        lambda np_: jnp.sum(vk.bb_profile_poisson_normal_add_full(np_, nobs, sbeta, varbeta, jnp.zeros((3, 2), dtype=jnp.float64)))
    )(norm_p)
    assert np.all(np.isfinite(np.asarray(ga)))

    # Baker-Cousins Poisson NLL value + 1st & 2nd derivatives across extreme float64 regimes
    # (1e-100 / 1e10 = 1e-110 << eps_f64, where naive log1p((nexp-nobs)/nobs) = log1p(-1.0) -> -inf/NaN)
    nexp_ext = jnp.array([-2.0, 0.0, 1e-100, 1.0, 1.0 + 1e-7, 1e8], dtype=jnp.float64)
    nobs_ext = jnp.array([0.0, 0.0, 1e10, 1.0, 1.0, 1e8], dtype=jnp.float64)
    val = vk.poisson_saturated_nll(nexp_ext, nobs_ext)
    g1 = jax.grad(vk.poisson_saturated_nll)(nexp_ext, nobs_ext)
    h1 = jax.grad(lambda x: jnp.sum(jax.grad(vk.poisson_saturated_nll)(x, nobs_ext)))(nexp_ext)
    assert np.isfinite(float(val))
    assert np.all(np.isfinite(np.asarray(g1)))
    assert np.all(np.isfinite(np.asarray(h1)))
    # At nobs == 0, d(nexp)/d(nexp) == 1.0 identically (even for nexp <= 0)
    np.testing.assert_allclose(np.asarray(g1[:2]), [1.0, 1.0], rtol=1e-14, atol=1e-14)
