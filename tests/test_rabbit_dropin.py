"""Standalone drop-in tests for `rabbit.*` imports and `bin/rabbit_fit.py` / `bin/rabbit_text2hdf5.py`."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("jax")
pytest.importorskip("h5py")

REPO_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = REPO_ROOT / "bin"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{prev}" if prev else str(REPO_ROOT)
    env["JAX_PLATFORMS"] = "cpu"
    return env


def test_dropin_rabbit_python_imports_zero_tensorflow() -> None:
    code = """
import sys
from rabbit import (
    asymptotic_limits,
    auxiliary,
    blinding,
    chi2,
    common,
    datacard_converter,
    debugdata,
    fitter,
    inputdata,
    io_tools,
    parsing,
    snapshot,
    tensorwriter,
)
from rabbit.bbstat.bbstat import BinByBinStat
from rabbit.constraints.constraints import Bounds, Constraints
from rabbit.constraints.helpers import load_constraints
from rabbit.constraints.postfit import face_held_covariance
from rabbit.constraints.scipy_adapter import build_nonlinear_constraints
from rabbit.constraints.warm_start import centred_barrier, scipy_supports_slack_override
from rabbit.mappings.mapping import BaseMapping
from rabbit.param_models.helpers import load_model, load_models
from rabbit.param_models.param_model import (
    AxisExpPolyModel,
    CompositeParamModel,
    Mu,
    Ones,
    SaturatedProjectModel,
    SmoothExtendedABCDIsoMT,
)
from rabbit.regularization.regularizer import Regularizer

assert "tensorflow" not in sys.modules
print("DROPIN_IMPORTS_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], env=_env(), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "DROPIN_IMPORTS_OK" in proc.stdout


def test_dropin_text2hdf5_and_rabbit_fit_cli_end_to_end() -> None:
    dc_text = """\
imax 2
jmax 1
kmax 1
bin          SR    CR
observation  65    105
bin          SR    SR    CR    CR
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         20.0  40.0  5.0   100.0
lumi  lnN    1.05  1.05  1.05  1.05
"""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        card = td_p / "card.txt"
        card.write_text(dc_text, encoding="utf-8")

        p_conv = subprocess.run(
            [sys.executable, str(BIN_DIR / "rabbit_text2hdf5.py"), str(card), "--outpath", str(td_p)],
            env=_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_conv.returncode == 0, p_conv.stderr
        h5_in = td_p / "card.hdf5"
        assert h5_in.is_file()

        p_fit = subprocess.run(
            [
                sys.executable,
                str(BIN_DIR / "rabbit_fit.py"),
                str(h5_in),
                "-t",
                "0",
                "-1",
                "--doImpacts",
                "--globalImpacts",
                "--unblind",
                "--allowNegativeParam",
                "--scan",
                "sig",
                "--scanPoints",
                "5",
                "--significance",
                "sig",
                "-o",
                str(td_p),
                "--outname",
                "fitresults.hdf5",
                "-p",
                "jaxrun",
            ],
            env=_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_fit.returncode == 0, p_fit.stderr
        fit_h5 = td_p / "fitresults_jaxrun.hdf5"
        assert fit_h5.is_file()

        check_code = f"""
from rabbit import io_tools
res_data, meta = io_tools.get_fitresult({str(fit_h5)!r}, meta=True)
res_asimov = io_tools.get_fitresult({str(fit_h5)!r}, result="asimov")
labels, pulls, errs = io_tools.get_pulls_and_constraints(res_data)
imp, imp_labels = io_tools.read_impacts_poi(res_data, "sig")
gimp, gimp_labels = io_tools.read_impacts_poi(res_data, "sig", grouped=True, add_total=False)
gimp_tot, gimp_tot_labels = io_tools.read_impacts_poi(res_data, "sig", grouped=True, add_total=True)
_, pulls_a, _ = io_tools.get_pulls_and_constraints(res_asimov)
assert abs(pulls_a[0] - 1.0) < 1e-6, pulls_a
assert pulls[0] > 1.0, pulls
assert "lumi" in list(imp_labels) and "Total" in list(imp_labels)
assert "stat" in list(gimp_labels) and "binByBinStat" in list(gimp_labels), gimp_labels
assert "Total" not in list(gimp_labels), gimp_labels
assert "Total" in list(gimp_tot_labels), gimp_tot_labels
print("FITRESULTS_OK")
"""
        p_rd = subprocess.run([sys.executable, "-c", check_code], env=_env(), capture_output=True, text=True, check=False)
        assert p_rd.returncode == 0, p_rd.stderr
        assert "FITRESULTS_OK" in p_rd.stdout

        p_tc = subprocess.run(
            [
                sys.executable,
                str(BIN_DIR / "rabbit_fit.py"),
                str(h5_in),
                "-t",
                "0",
                "--unblind",
                "--noBinByBinStat",
                "--minimizerMethod",
                "trust-constr",
                "--constraints",
                "Bounds",
                "sig<=0.9",
                "-o",
                str(td_p),
                "--outname",
                "fit_tc.hdf5",
            ],
            env=_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_tc.returncode == 0, p_tc.stderr
        p_tc_chk = subprocess.run(
            [
                sys.executable,
                "-c",
                f"from rabbit import io_tools; r = io_tools.get_fitresult({str(td_p / 'fit_tc.hdf5')!r}); "
                "_, p, _ = io_tools.get_pulls_and_constraints(r); assert p[0]**2 <= 0.9 + 1e-5, p; print('TC_OK')",
            ],
            env=_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_tc_chk.returncode == 0, p_tc_chk.stderr
        assert "TC_OK" in p_tc_chk.stdout

