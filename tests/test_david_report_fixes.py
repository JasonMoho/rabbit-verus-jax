"""Regression tests for David Walter's report priorities 1, 2A, 2B, and output metadata.

Covers:
1. Priority 1: Zero silently ignored CLI flags — every unimplemented option in
   `bin/rabbit_fit.py:UNIMPLEMENTED_OPTIONS` fails closed with exit code 2,
   including `-m no.such.Mapping ch1` and `--regularization bogus.Regularizer x`.
2. Priority 2A: Grouped traditional impacts on the exact 60-bin `make_tensor.py`
   tensor match upstream `WMass/rabbit` 1:1 (`stat` vs. `binByBinStat` split,
   NO extra `Total` column, `slope_signal` `stat ≈ 0.5211` and
   `binByBinStat ≈ 0.4189`, exact quadrature with `cov_stat`, constrained NOI
   gets 0.0 for stat/binByBinStat, and `--noBinByBinStat` omits `binByBinStat`).
3. Priority 2B: Asimov (`-t -1`) with `--setConstraintMinimum` and
   `--expectSignal` generates Asimov data at the shifted/expected values with
   blinding disarmed first, returning exact parameter recovery and
   `nllvalreduced ≈ 0.0 (< 1e-12)`, and failing clearly on unknown parameter names.
4. Output metadata: `meta_info` (command, timestamp, git_hash, version, args) and
   `meta_info_input` (input HDF5 metadata) are persisted in `fitresults.hdf5`,
   and the pure-h5py fallback logs a `WARNING` explaining `wums` compatibility.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = REPO_ROOT / "bin"
RABBIT_FIT = BIN_DIR / "rabbit_fit.py"


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing}" if existing else str(REPO_ROOT)
    return env


def _load_rabbit_fit_module():
    spec = importlib.util.spec_from_file_location("_rabbit_fit_cli_mod", str(RABBIT_FIT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_upstream_make_tensor(out_dir: Path) -> Path:
    """Build the exact 60-bin (10 + 10x5 + 10 masked) test tensor from upstream `tests/make_tensor.py`."""
    from rabbit_jax.io_and_aux import SimpleAxis, SimpleTensorWriter, _SimpleHist

    edges_x = np.linspace(-5.0, 5.0, 11)
    edges_a = np.linspace(0.0, 5.0, 11)
    edges_b = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 20.0])

    ax_x = SimpleAxis(edges=edges_x, name="x")
    ax_a = SimpleAxis(edges=edges_a, name="a")
    ax_b = SimpleAxis(edges=edges_b, name="b")

    def hist1d(edges: np.ndarray, weighted: bool = False):
        return [
            np.zeros(len(edges) - 1, dtype=np.float64),
            np.zeros(len(edges) - 1, dtype=np.float64) if weighted else None,
            edges,
        ]

    def hist2d(ea: np.ndarray, eb: np.ndarray, weighted: bool = False):
        return [
            np.zeros((len(ea) - 1, len(eb) - 1), dtype=np.float64),
            np.zeros((len(ea) - 1, len(eb) - 1), dtype=np.float64) if weighted else None,
            (ea, eb),
        ]

    def fill1d(h, x, weight=None):
        w = np.ones_like(x, dtype=np.float64) if weight is None else np.asarray(weight, dtype=np.float64)
        c, _ = np.histogram(x, bins=h[2], weights=w)
        h[0] += c
        if h[1] is not None:
            c2, _ = np.histogram(x, bins=h[2], weights=w * w)
            h[1] += c2

    def fill2d(h, a, b, weight=None):
        w = np.ones_like(a, dtype=np.float64) if weight is None else np.asarray(weight, dtype=np.float64)
        c, _, _ = np.histogram2d(a, b, bins=list(h[2]), weights=w)
        h[0] += c
        if h[1] is not None:
            c2, _, _ = np.histogram2d(a, b, bins=list(h[2]), weights=w * w)
            h[1] += c2

    h1_data = hist1d(edges_x)
    h2_data = hist2d(edges_a, edges_b)
    h1_sig = hist1d(edges_x, weighted=True)
    h2_sig = hist2d(edges_a, edges_b, weighted=True)
    h1_bkg = hist1d(edges_x, weighted=True)
    h2_bkg = hist2d(edges_a, edges_b, weighted=True)
    h1_bkg_2 = hist1d(edges_x, weighted=True)
    h1_sig_masked = hist1d(edges_x, weighted=True)

    rng_state = np.random.get_state()
    try:
        np.random.seed(42)

        def get_sig(factor=1):
            x = np.random.normal(0, 1, 10000 * factor)
            w_x = np.random.normal(1 / factor, 0.2, 10000 * factor)
            a = np.random.normal(2, 1, 15000 * factor)
            b = np.random.normal(10, 2.5, 15000 * factor)
            w_ab = np.random.normal(1 / factor, 0.2, 15000 * factor)
            return x, w_x, a, b, w_ab

        def get_sig_masked(factor=1):
            x = np.random.normal(0, 0.8, 10000 * factor)
            w_x = np.random.normal(1 / factor, 0.1, 10000 * factor)
            return x, w_x

        def get_bkg(factor=1):
            x = np.random.uniform(-5, 5, 5000 * factor)
            w_x = np.random.normal(1 / factor, 0.2, 5000 * factor)
            a = np.random.uniform(0, 5, 7000 * factor)
            b = np.random.uniform(0, 20, 7000 * factor)
            w_ab = np.random.normal(1 / factor, 0.2, 7000 * factor)
            return x, w_x, a, b, w_ab

        def get_bkg_2():
            return np.random.normal(0.5, 1.5, 5000)

        x, w_x, a, b, w_ab = get_sig()
        fill1d(h1_data, x)
        fill2d(h2_data, a, b)

        x, w_x, a, b, w_ab = get_bkg()
        fill1d(h1_data, x)
        fill2d(h2_data, a, b)

        fill1d(h1_data, get_bkg_2())

        x, w_x, a, b, w_ab = get_sig(3)
        fill1d(h1_sig, x, weight=w_x)
        fill2d(h2_sig, a, b, weight=w_ab)

        x, w_x, a, b, w_ab = get_bkg(2)
        fill1d(h1_bkg, x, weight=w_x)
        fill2d(h2_bkg, a, b, weight=w_ab)

        fill1d(h1_bkg_2, get_bkg_2())

        x, w_x = get_sig_masked(3)
        fill1d(h1_sig_masked, x, weight=w_x)
    finally:
        np.random.set_state(rng_state)

    h1_sig[0] *= 0.9
    h2_sig[0] *= 0.9
    h1_bkg[0] *= 1.05
    h2_bkg[0] *= 1.05
    h1_bkg_2[0] *= 0.9

    sh1 = lambda h: _SimpleHist([ax_x], h[0].copy(), None if h[1] is None else h[1].copy())
    sh2 = lambda h: _SimpleHist([ax_a, ax_b], h[0].copy(), None if h[1] is None else h[1].copy())

    writer = SimpleTensorWriter(sparse=False, systematic_type="log_normal")
    writer.add_channel([ax_x], "ch0")
    writer.add_channel([ax_a, ax_b], "ch1")
    writer.add_data(sh1(h1_data), "ch0")
    writer.add_data(sh2(h2_data), "ch1")

    writer.add_process(sh1(h1_sig), "sig", "ch0", signal=True)
    writer.add_process(sh2(h2_sig), "sig", "ch1", signal=True)
    writer.add_process(sh1(h1_bkg), "bkg", "ch0")
    writer.add_process(sh2(h2_bkg), "bkg", "ch1")
    writer.add_process(sh1(h1_bkg_2), "bkg_2", "ch0")

    writer.add_channel([ax_x], "ch0_masked", masked=True)
    writer.add_process(sh1(h1_sig_masked), "sig", "ch0_masked", signal=True)

    writer.add_norm_systematic("norm", ["sig", "bkg", "bkg_2"], "ch0", 1.02)
    writer.add_norm_systematic("norm", ["sig", "bkg"], "ch1", [1.02, 1.03])
    writer.add_norm_systematic("bkg_norm", "bkg", "ch0", 1.05)
    writer.add_norm_systematic("bkg_norm", "bkg", "ch1", 1.05)
    writer.add_norm_systematic("bkg_2_norm", "bkg_2", "ch0", 1.1)

    a_c, b_c = 0.01, -0.05
    centers_x = 0.5 * (edges_x[:-1] + edges_x[1:])
    centers_x = centers_x - centers_x[0]
    w_ch0 = a_c * centers_x + b_c

    writer.add_systematic(
        _SimpleHist([ax_x], h1_bkg[0] * (1 + w_ch0)),
        "slope_background",
        "bkg",
        "ch0",
        groups=["slopes", "slopes_background"],
        constrained=False,
    )
    s1_up = _SimpleHist([ax_x], h1_sig[0] * (1 + w_ch0))
    s1_dn = _SimpleHist([ax_x], h1_sig[0] * (1 - w_ch0))
    writer.add_systematic(
        [s1_up, s1_dn],
        "slope_signal_ch0",
        "sig",
        "ch0",
        groups=["slopes", "slopes_signal"],
        symmetrize="average",
        kfactor=1.2,
        constrained=True,
        noi=True,
    )
    writer.add_systematic(
        [s1_up, s1_dn],
        "slope_signal",
        "sig",
        "ch0",
        symmetrize="average",
        constrained=False,
        noi=True,
    )
    sm_up = _SimpleHist([ax_x], h1_sig_masked[0] * (1 + w_ch0))
    sm_dn = _SimpleHist([ax_x], h1_sig_masked[0] * (1 - w_ch0))
    writer.add_systematic(
        [sm_up, sm_dn],
        "slope_signal",
        "sig",
        "ch0_masked",
        symmetrize="average",
        constrained=False,
        noi=True,
    )

    s2_up = _SimpleHist([ax_x], h1_sig[0] * (1 + w_ch0) ** 2)
    s2_dn = _SimpleHist([ax_x], h1_sig[0] * (1 - w_ch0))
    writer.add_systematic(
        [s2_up, s2_dn],
        "slope_lin_signal_ch0",
        "sig",
        "ch0",
        groups=["slopes", "slopes_signal"],
        symmetrize="linear",
    )
    writer.add_systematic(
        [s2_up, s2_dn],
        "slope_quad_signal_ch0",
        "sig",
        "ch0",
        groups=["slopes", "slopes_signal"],
        symmetrize="quadratic",
    )

    centers_a = 0.5 * (edges_a[:-1] + edges_a[1:])
    centers_a = centers_a - centers_a[0]
    w_ch1 = (a_c * centers_a + b_c)[..., None]

    writer.add_systematic(
        _SimpleHist([ax_a, ax_b], h2_bkg[0] * (1 + w_ch1)),
        "slope_background",
        "bkg",
        "ch1",
        groups=["slopes", "slopes_background"],
        constrained=False,
    )
    h2s1_up = _SimpleHist([ax_a, ax_b], h2_sig[0] * (1 + w_ch1))
    h2s1_dn = _SimpleHist([ax_a, ax_b], h2_sig[0] * (1 - w_ch1))
    writer.add_systematic(
        [h2s1_up, h2s1_dn],
        "slope_signal_ch1",
        "sig",
        "ch1",
        groups=["slopes", "slopes_signal"],
        symmetrize="conservative",
    )
    writer.add_systematic(
        [h2s1_up, h2s1_dn],
        "slope_signal",
        "sig",
        "ch1",
        symmetrize="average",
        constrained=False,
        noi=True,
    )
    h2s2_up = _SimpleHist([ax_a, ax_b], h2_sig[0] * (1 + w_ch1) ** 2)
    h2s2_dn = _SimpleHist([ax_a, ax_b], h2_sig[0] * (1 - w_ch1))
    writer.add_systematic(
        [h2s2_up, h2s2_dn],
        "slope_2_signal_ch1",
        "sig",
        "ch1",
        groups=["slopes", "slopes_signal"],
        symmetrize=None,
    )

    return Path(
        writer.write(
            outfolder=out_dir,
            outfilename="test_tensor",
            meta_data_dict={"source": "make_tensor_test", "tag": "david_report"},
        )
    )


@pytest.fixture(scope="module")
def make_tensor_h5(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("make_tensor_60bin")
    return _build_upstream_make_tensor(d)


# ---------------------------------------------------------------------------
# Priority 1: Zero Silently Ignored CLI Flags
# ---------------------------------------------------------------------------


def _sample_nondefault_cli_tokens(action: Any) -> list[str]:
    """Synthesize a valid non-default CLI invocation for any argparse action."""
    flag = next((o for o in action.option_strings if o.startswith("--")), action.option_strings[0])
    # store_true / store_false
    if action.nargs == 0:
        return [flag]
    if action.choices:
        non_def = [c for c in action.choices if c != action.default]
        assert non_def, f"No non-default choice for {action.dest}"
        return [flag, str(non_def[0])]
    if action.dest == "contourLevels":
        return [flag, "1.0", "3.0"]
    if action.dest in ("contourScan2D", "scan2D"):
        return [flag, "sig", "norm"]
    if action.dest in ("contourScan",):
        return [flag, "sig"]
    if action.dest in ("mapping",):
        return [flag, "no.such.Mapping", "ch1"]
    if action.dest in ("regularization",):
        return [flag, "bogus.Regularizer", "x"]
    if action.type is int:
        val = 2 if action.default != 2 else 3
        return [flag, str(val)]
    if action.type is float:
        val = 1.25 if action.default != 1.25 else 2.5
        return [flag, str(val)]
    return [flag, "dummy_value"]


def test_priority1_all_unimplemented_options_fail_closed(capsys: pytest.CaptureFixture[str]) -> None:
    """Every entry in UNIMPLEMENTED_OPTIONS must fail closed with SystemExit(2)."""
    rf = _load_rabbit_fit_module()
    parser = rf.make_parser()
    actions_by_dest = {a.dest: a for a in parser._actions if a.option_strings}

    assert len(rf.UNIMPLEMENTED_OPTIONS) >= 39
    for dest in sorted(rf.UNIMPLEMENTED_OPTIONS):
        assert dest in actions_by_dest, f"{dest} missing from make_parser()"
        tokens = ["dummy_input.hdf5", *_sample_nondefault_cli_tokens(actions_by_dest[dest])]
        with pytest.raises(SystemExit) as excinfo:
            rf.main(tokens)
        assert excinfo.value.code == 2, f"Expected exit code 2 for {dest}, got {excinfo.value.code}"
        err = capsys.readouterr().err
        assert "Unsupported/unimplemented" in err, f"Missing actionable error for {dest}: {err}"


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--fullNll"],
        ["--asymImpacts"],
        ["--contourScan", "sig"],
        ["--precondition"],
        ["--nDevices", "2"],
    ],
)
def test_priority1_cli_subprocess_fail_closed(
    make_tensor_h5: Path, tmp_path: Path, extra_args: list[str]
) -> None:
    """Subprocess CLI rejects unimplemented flags immediately with rc=2."""
    proc = subprocess.run(
        [
            sys.executable,
            str(RABBIT_FIT),
            str(make_tensor_h5),
            "-t",
            "-1",
            *extra_args,
            "-o",
            str(tmp_path),
            "--outname",
            "should_not_exist.hdf5",
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2, f"Expected rc=2 for {extra_args}, got {proc.returncode}: {proc.stderr}"
    assert "Unsupported/unimplemented" in proc.stderr
    assert not (tmp_path / "should_not_exist.hdf5").exists()


@pytest.mark.parametrize(
    "extra_args",
    [
        ["-m", "no.such.Mapping", "ch1"],
        ["--regularization", "bogus.Regularizer", "x"],
        ["-r", "bogus.Regularizer", "x"],
    ],
)
def test_priority1_bogus_mapping_and_regularizer_fail_closed(
    make_tensor_h5: Path, tmp_path: Path, extra_args: list[str]
) -> None:
    """Subprocess CLI rejects unknown/bogus mappings and regularizers with non-zero rc."""
    proc = subprocess.run(
        [
            sys.executable,
            str(RABBIT_FIT),
            str(make_tensor_h5),
            "-t",
            "-1",
            *extra_args,
            "-o",
            str(tmp_path),
            "--outname",
            "should_not_exist.hdf5",
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, f"Expected non-zero rc for {extra_args}, got 0"
    assert not (tmp_path / "should_not_exist.hdf5").exists()


# ---------------------------------------------------------------------------
# Priority 2A: Grouped Traditional Impacts (`stat` vs `binByBinStat`, no `Total`)
# ---------------------------------------------------------------------------


def test_priority2a_grouped_traditional_impacts_match_upstream(
    make_tensor_h5: Path, tmp_path: Path
) -> None:
    """Verify exact 1:1 upstream stat vs binByBinStat split and no extra Total column."""
    from rabbit import io_tools
    from rabbit_jax import fitter as jfitter
    from rabbit_jax.io_and_aux import JaxFitInputData
    from rabbit_jax.param_models import load_model

    out_bb = tmp_path / "fit_make_tensor_bb.hdf5"
    p_bb = subprocess.run(
        [
            sys.executable,
            str(RABBIT_FIT),
            str(make_tensor_h5),
            "-t",
            "0",
            "--doImpacts",
            "--unblind",
            "-o",
            str(tmp_path),
            "--outname",
            out_bb.name,
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bb.returncode == 0, p_bb.stderr

    res, meta = io_tools.get_fitresult(out_bb, meta=True)

    # 1) Exact labels and values for `slope_signal`
    vals_ss, lbls_ss = io_tools.read_impacts_poi(res, "slope_signal", grouped=True, add_total=False)
    lbl_list = lbls_ss.tolist()
    assert lbl_list == ["slopes", "slopes_background", "slopes_signal", "stat", "binByBinStat"], lbl_list
    assert "Total" not in lbl_list

    ss_map = dict(zip(lbl_list, vals_ss.tolist()))
    assert abs(ss_map["stat"] - 0.5211) < 5e-4, f"Expected stat ≈ 0.5211, got {ss_map['stat']}"
    assert abs(ss_map["binByBinStat"] - 0.4189) < 5e-4, (
        f"Expected binByBinStat ≈ 0.4189, got {ss_map['binByBinStat']}"
    )

    # 2) Verify quadrature: sqrt(stat^2 + binByBinStat^2) == sqrt(cov_stat[t, t]) to < 1e-6
    indata = JaxFitInputData(str(make_tensor_h5))
    pm = load_model("Mu", indata, allowNegativeParam=False)
    ft = jfitter.JaxFitter(indata, pm, jfitter._default_options(allowNegativeParam=False))
    ft.minimize(method="trust-exact")
    nstat = ft.npoi + ft.npou + int(indata.nsystnoconstraint)
    cov_stat_ref = np.linalg.inv(ft.bread[:nstat, :nstat])
    ss_idx = ft._parm_to_idx["slope_signal"]
    sig_idx = ft._parm_to_idx["sig"]

    quad_ss = float(np.hypot(ss_map["stat"], ss_map["binByBinStat"]))
    ref_ss = float(np.sqrt(cov_stat_ref[ss_idx, ss_idx]))
    assert abs(quad_ss - ref_ss) < 1e-6, f"slope_signal quadrature {quad_ss} vs cov_stat {ref_ss}"

    vals_sig, lbls_sig = io_tools.read_impacts_poi(res, "sig", grouped=True, add_total=False)
    sig_map = dict(zip(lbls_sig.tolist(), vals_sig.tolist()))
    quad_sig = float(np.hypot(sig_map["stat"], sig_map["binByBinStat"]))
    ref_sig = float(np.sqrt(cov_stat_ref[sig_idx, sig_idx]))
    assert abs(quad_sig - ref_sig) < 1e-6, f"sig quadrature {quad_sig} vs cov_stat {ref_sig}"

    # 3) Constrained NOI (`slope_signal_ch0`) gets 0.0 for both stat and binByBinStat
    vals_cnoi, lbls_cnoi = io_tools.read_impacts_poi(res, "slope_signal_ch0", grouped=True, add_total=False)
    cnoi_map = dict(zip(lbls_cnoi.tolist(), vals_cnoi.tolist()))
    assert cnoi_map["stat"] == 0.0
    assert cnoi_map["binByBinStat"] == 0.0

    # 4) read_impacts_poi(..., add_total=True) still adds Total on read
    _, lbls_tot = io_tools.read_impacts_poi(res, "slope_signal", grouped=True, add_total=True)
    assert "Total" in lbls_tot.tolist()

    # 5) With --noBinByBinStat: NO `binByBinStat` and NO `Total` column
    out_nobb = tmp_path / "fit_make_tensor_nobb.hdf5"
    p_nobb = subprocess.run(
        [
            sys.executable,
            str(RABBIT_FIT),
            str(make_tensor_h5),
            "-t",
            "0",
            "--doImpacts",
            "--noBinByBinStat",
            "--unblind",
            "-o",
            str(tmp_path),
            "--outname",
            out_nobb.name,
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_nobb.returncode == 0, p_nobb.stderr
    res_nobb = io_tools.get_fitresult(out_nobb)
    _, lbls_nobb = io_tools.read_impacts_poi(res_nobb, "slope_signal", grouped=True, add_total=False)
    assert lbls_nobb.tolist() == ["slopes", "slopes_background", "slopes_signal", "stat"]

    # 6) Check metadata & wums fallback WARNING on the same run
    assert "meta_info" in meta and isinstance(meta["meta_info"], dict)
    for key in ("command", "time", "git_hash", "version", "args"):
        assert key in meta["meta_info"], f"Missing meta_info['{key}']"
    assert "meta_info_input" in meta and isinstance(meta["meta_info_input"], dict)
    assert meta["meta_info_input"].get("systematic_type") == "log_normal"
    assert meta["meta_info_input"].get("source") == "make_tensor_test"
    assert meta["meta_info_input"].get("tag") == "david_report"

    # Verify fallback HDF5 writer emitted a WARNING (not INFO) mentioning wums
    with h5py.File(out_bb, "r") as hf:
        is_fallback = "engine" in hf.attrs
    if is_fallback:
        assert "WARNING" in p_bb.stderr and "wums" in p_bb.stderr, p_bb.stderr


# ---------------------------------------------------------------------------
# Priority 2B: Asimov with --setConstraintMinimum & --expectSignal
# ---------------------------------------------------------------------------


def test_priority2b_asimov_set_constraint_minimum(make_tensor_h5: Path, tmp_path: Path) -> None:
    """Asimov fit with `--setConstraintMinimum slope_background 1.5` recovers 1.5 with reduced NLL == 0."""
    from rabbit import io_tools

    out_h5 = tmp_path / "fit_asimov_cm.hdf5"
    proc = subprocess.run(
        [
            sys.executable,
            str(RABBIT_FIT),
            str(make_tensor_h5),
            "-t",
            "-1",
            "--setConstraintMinimum",
            "slope_background",
            "1.5",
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
    labels, pulls, _ = io_tools.get_pulls_and_constraints(res)
    _, pre_pulls, _ = io_tools.get_pulls_and_constraints(res, prefit=True)
    post_map = dict(zip(labels.tolist(), pulls.tolist()))
    pre_map = dict(zip(labels.tolist(), pre_pulls.tolist()))

    assert abs(pre_map["slope_background"] - 1.5) < 1e-12
    assert abs(post_map["slope_background"] - 1.5) < 1e-10
    assert abs(float(res["nllvalreduced"])) < 1e-12

    # Unknown parameter name fails closed
    p_bad = subprocess.run(
        [
            sys.executable,
            str(RABBIT_FIT),
            str(make_tensor_h5),
            "-t",
            "-1",
            "--setConstraintMinimum",
            "no_such_parameter",
            "1.5",
            "-o",
            str(tmp_path),
            "--outname",
            "bad_cm.hdf5",
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bad.returncode != 0
    assert "no_such_parameter" in p_bad.stderr


def test_priority2b_asimov_expect_signal(make_tensor_h5: Path, tmp_path: Path) -> None:
    """Asimov fit with `--expectSignal` recovers the expected signal and reduced NLL == 0."""
    from rabbit import io_tools

    # 1) With --allowNegativeParam (linear POI coordinate)
    out_lin = tmp_path / "fit_asimov_es_lin.hdf5"
    p_lin = subprocess.run(
        [
            sys.executable,
            str(RABBIT_FIT),
            str(make_tensor_h5),
            "-t",
            "-1",
            "--expectSignal",
            "sig",
            "1.5",
            "--allowNegativeParam",
            "-o",
            str(tmp_path),
            "--outname",
            out_lin.name,
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_lin.returncode == 0, p_lin.stderr
    res_lin = io_tools.get_fitresult(out_lin, result="asimov")
    labels, pulls, _ = io_tools.get_pulls_and_constraints(res_lin)
    assert abs(dict(zip(labels.tolist(), pulls.tolist()))["sig"] - 1.5) < 1e-10
    assert abs(float(res_lin["nllvalreduced"])) < 1e-12

    # 2) Without --allowNegativeParam (squared positivity coordinate: x == sqrt(1.5), x^2 == 1.5)
    out_pos = tmp_path / "fit_asimov_es_pos.hdf5"
    p_pos = subprocess.run(
        [
            sys.executable,
            str(RABBIT_FIT),
            str(make_tensor_h5),
            "-t",
            "-1",
            "--expectSignal",
            "sig",
            "1.5",
            "-o",
            str(tmp_path),
            "--outname",
            out_pos.name,
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_pos.returncode == 0, p_pos.stderr
    res_pos = io_tools.get_fitresult(out_pos, result="asimov")
    labels_p, pulls_p, _ = io_tools.get_pulls_and_constraints(res_pos)
    sig_x = dict(zip(labels_p.tolist(), pulls_p.tolist()))["sig"]
    assert abs(sig_x ** 2 - 1.5) < 1e-10
    assert abs(float(res_pos["nllvalreduced"])) < 1e-12

    # 3) Unknown signal name fails closed
    p_bad = subprocess.run(
        [
            sys.executable,
            str(RABBIT_FIT),
            str(make_tensor_h5),
            "-t",
            "-1",
            "--expectSignal",
            "nonexistent_signal",
            "1.5",
            "-o",
            str(tmp_path),
            "--outname",
            "bad_es.hdf5",
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bad.returncode != 0
    assert "nonexistent_signal" in p_bad.stderr
