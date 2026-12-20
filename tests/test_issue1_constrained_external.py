"""Regression tests for GitHub issue #1 (constrained external-model workflow).

Covers:
1. Dotted-path (`module.Class`) resolution in `rabbit.constraints.helpers.load_constraint`
   alongside built-in `Bounds`, both programmatically and via `bin/rabbit_fit.py --constraints`.
2. Skipping dense Hessian (`jax.hessian`) and `face_held_covariance` under constrained
   `trust-constr` fits when `compute_postfit=False` or `--noHessian` / `--noHessian --noEDM`
   is set, plus verifying default behavior, `--noEDM`-only behavior, and the two-pass
   `--noHessian --noEDM` -> `--externalPostfit --noFit` recipe.
3. Structured `minimizer_status` and `minimizer_result` records in `fitresults.hdf5` for
   both constrained (`trust-constr`) fits with a `jax.pure_callback` + `jax.custom_jvp`
   external `ParamModel` (including `compute_batched` via `vmap_method="sequential"`) and
   unconstrained fits.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

pytest.importorskip("h5py")

REPO_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = REPO_ROOT / "bin"

DATACARD_TEXT = """\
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


def _cli_env(extra_pythonpath: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    parts = [str(REPO_ROOT)]
    if extra_pythonpath is not None:
        parts.insert(0, str(extra_pythonpath))
    prev = env.get("PYTHONPATH", "")
    if prev:
        parts.append(prev)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["JAX_PLATFORMS"] = "cpu"
    return env


def _build_datacard_h5(work_dir: Path) -> Path:
    card = work_dir / "card.txt"
    card.write_text(DATACARD_TEXT, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(BIN_DIR / "rabbit_text2hdf5.py"), str(card), "--outpath", str(work_dir)],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    h5_in = work_dir / "card.hdf5"
    assert h5_in.is_file()
    return h5_in


# ---------------------------------------------------------------------------
# 1. Dotted-path `--constraints` loading (`load_constraint` / `load_constraints`)
# ---------------------------------------------------------------------------


def test_load_constraint_builtin_and_dotted_user_class(monkeypatch: pytest.MonkeyPatch) -> None:
    from rabbit.constraints.constraints import Bounds, Constraints
    from rabbit.constraints.helpers import load_constraint, load_constraints

    # Built-in Bounds still works unchanged
    b = load_constraint("Bounds", None, "sig<=0.9", "lumi>=-2.0")
    assert isinstance(b, Bounds)
    assert b.labels == ["sig<=0.9", "lumi>=-2.0"]
    assert np.allclose(b.upper, [0.9, np.inf])
    assert np.allclose(b.lower, [-np.inf, -2.0])

    # Register synthetic user module with both Constraints subclass (parse_args)
    # and a plain duck-typed class (no parse_args, only __init__).
    mod_name = "_test_user_constraints_mod"
    user_mod = types.ModuleType(mod_name)

    class UpperCapConstraint(Constraints):
        def __init__(self, indata, param_name: str, cap: float):
            super().__init__(
                indata,
                labels=[f"{param_name}<={cap}"],
                lower=[-np.inf],
                upper=[float(cap)],
            )
            self.param_name = str(param_name)
            self._idx: int | None = None

        @classmethod
        def parse_args(cls, indata, param_name: str, cap: str):
            return cls(indata, param_name, float(cap))

        def set_layout(self, parms):
            idx_map = self.resolve_indices(parms, [self.param_name], "UpperCapConstraint")
            self._idx = idx_map[self.param_name]

        def values(self, x: jnp.ndarray) -> jnp.ndarray:
            assert self._idx is not None
            return jnp.asarray([x[self._idx]], dtype=jnp.float64)

    class PlainInitConstraint:
        def __init__(self, indata, token: str):
            self.indata = indata
            self.token = token
            self.labels = [token]
            self.lower = np.array([0.0], dtype=np.float64)
            self.upper = np.array([1.0], dtype=np.float64)

    user_mod.UpperCapConstraint = UpperCapConstraint  # type: ignore[attr-defined]
    user_mod.PlainInitConstraint = PlainInitConstraint  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod_name, user_mod)

    dummy_indata = types.SimpleNamespace(name="dummy_indata")
    loaded = load_constraints(
        [
            ["Bounds", "lumi>=-3.0"],
            [f"{mod_name}.UpperCapConstraint", "sig", "0.85"],
            [f"{mod_name}.PlainInitConstraint", "custom_tok"],
        ],
        indata=dummy_indata,
    )
    assert len(loaded) == 3
    assert isinstance(loaded[0], Bounds)
    assert isinstance(loaded[1], UpperCapConstraint)
    assert loaded[1].indata is dummy_indata
    assert np.allclose(loaded[1].upper, [0.85])
    assert isinstance(loaded[2], PlainInitConstraint)
    assert loaded[2].token == "custom_tok"

    # Error cases
    with pytest.raises(AttributeError, match="MissingClass"):
        load_constraint(f"{mod_name}.MissingClass", None)
    with pytest.raises(ValueError, match="Unknown built-in constraint"):
        load_constraint("NonExistentConstraint", None)
    with pytest.raises(ValueError, match="Invalid constraint class path"):
        load_constraint(".LeadingDot", None)


# ---------------------------------------------------------------------------
# 2. Constrained `trust-constr` skips dense Hessian under `--noHessian --noEDM`
# ---------------------------------------------------------------------------


def test_trust_constr_skips_dense_hessian_with_no_hessian_no_edm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rabbit.constraints.constraints import Bounds
    from rabbit_jax.constraints import solve_trust_constr
    from rabbit_jax.fitter import JaxFitter, _default_options
    from rabbit_jax.io_and_aux import JaxFitInputData
    from rabbit_jax.param_models import Mu

    hess_calls = {"count": 0}
    orig_hessian = jax.hessian

    def spy_hessian(*args, **kwargs):
        hess_calls["count"] += 1
        return orig_hessian(*args, **kwargs)

    # 2a) Direct solve_trust_constr: compute_postfit=False must make ZERO jax.hessian calls
    def quad_loss(x: jnp.ndarray) -> jnp.ndarray:
        return 0.5 * ((x[0] - 2.0) ** 2 + 3.0 * (x[1] + 0.5) ** 2)

    bounds = Bounds(names=["a", "b"], lower=[-np.inf, -np.inf], upper=[1.0, np.inf])
    monkeypatch.setattr(jax, "hessian", spy_hessian)

    res_default = solve_trust_constr(
        quad_loss,
        x0=[0.0, 0.0],
        constraints=[bounds],
        parms=["a", "b"],
        gtol=1e-12,
        xtol=1e-12,
        barrier_tol=1e-12,
        compute_postfit=True,
    )
    assert hess_calls["count"] >= 1
    assert res_default["hess"] is not None
    assert "postfit" in res_default
    assert np.allclose(res_default["x"], [1.0, -0.5], atol=1e-4)

    hess_calls["count"] = 0
    res_no_postfit = solve_trust_constr(
        quad_loss,
        x0=[0.0, 0.0],
        constraints=[bounds],
        parms=["a", "b"],
        gtol=1e-12,
        xtol=1e-12,
        barrier_tol=1e-12,
        compute_postfit=False,
    )
    assert hess_calls["count"] == 0, f"Expected 0 jax.hessian calls, got {hess_calls['count']}"
    assert res_no_postfit["hess"] is None
    assert "postfit" not in res_no_postfit
    assert np.allclose(res_no_postfit["x"], res_default["x"], atol=1e-9)
    assert res_no_postfit["success"] is True
    assert res_no_postfit["optimality"] < 1e-6
    assert np.isfinite(res_no_postfit["barrier_parameter"])
    assert res_no_postfit["multipliers"].shape == (2,)
    assert abs(float(res_no_postfit["multipliers"][0])) > 0.5  # active bound a <= 1 at unconstrained a=2
    assert abs(float(res_no_postfit["multipliers"][1])) < 1e-6  # inactive unbounded b

    # 2b) JaxFitter.minimize with constraints across all 4 (noHessian, noEDM) combinations
    with tempfile.TemporaryDirectory() as td:
        h5_in = _build_datacard_h5(Path(td))
        indata = JaxFitInputData(h5_in)
        pm = Mu(indata, allowNegativeParam=True)
        cons = [Bounds(indata, "sig<=0.9")]

        # Default (noHessian=False, noEDM=False): computes Hessian & face_held_covariance
        hess_calls["count"] = 0
        f_def = JaxFitter(
            indata,
            pm,
            _default_options(noBinByBinStat=True, minimizerMethod="trust-constr"),
            constraints=cons,
        )
        f_def.minimize()
        assert f_def.status == 0
        assert hess_calls["count"] >= 1
        assert np.any(np.diag(f_def.cov) > 0.0)
        assert f_def.x[0] <= 0.9 + 1e-6

        # Both --noHessian --noEDM: ZERO dense Hessian calls, exact same minimum
        hess_calls["count"] = 0
        f_both = JaxFitter(
            indata,
            pm,
            _default_options(
                noBinByBinStat=True,
                minimizerMethod="trust-constr",
                noHessian=True,
                noEDM=True,
            ),
            constraints=cons,
        )
        f_both.minimize()
        assert f_both.status == 0
        assert hess_calls["count"] == 0, f"Expected 0 jax.hessian calls, got {hess_calls['count']}"
        assert np.allclose(f_both.x, f_def.x, atol=1e-9)
        assert np.all(f_both.cov == 0.0)
        assert f_both.edmval == 0.0

        # Only --noHessian (noEDM=False): ALSO ZERO dense Hessian calls
        hess_calls["count"] = 0
        f_nh = JaxFitter(
            indata,
            pm,
            _default_options(
                noBinByBinStat=True,
                minimizerMethod="trust-constr",
                noHessian=True,
                noEDM=False,
            ),
            constraints=cons,
        )
        f_nh.minimize()
        assert f_nh.status == 0
        assert hess_calls["count"] == 0, f"Expected 0 jax.hessian calls, got {hess_calls['count']}"
        assert np.allclose(f_nh.x, f_def.x, atol=1e-9)
        assert np.all(f_nh.cov == 0.0)

        # Only --noEDM (noHessian=False): STILL computes Hessian & cov, sets edmval=0.0
        hess_calls["count"] = 0
        f_ne = JaxFitter(
            indata,
            pm,
            _default_options(
                noBinByBinStat=True,
                minimizerMethod="trust-constr",
                noHessian=False,
                noEDM=True,
            ),
            constraints=cons,
        )
        f_ne.minimize()
        assert f_ne.status == 0
        assert hess_calls["count"] >= 1
        assert np.allclose(f_ne.x, f_def.x, atol=1e-9)
        assert np.allclose(f_ne.cov, f_def.cov, atol=1e-9)
        assert f_ne.edmval == 0.0


# ---------------------------------------------------------------------------
# 3. External `jax.pure_callback` + `jax.custom_jvp` model + CLI dotted constraint
#    + HDF5 `minimizer_status` / `minimizer_result` + two-pass `--externalPostfit`
# ---------------------------------------------------------------------------


EXTERNAL_PLUGIN_SOURCE = '''\
"""External pure_callback + custom_jvp ParamModel and custom dotted Constraints."""
from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rabbit.constraints.constraints import Constraints
from rabbit_jax.param_models import JaxParamModel


class ExternalCallbackMu(JaxParamModel):
    """ParamModel whose forward pass runs via host `jax.pure_callback` under `@jax.custom_jvp`."""

    def __init__(self, indata, allowNegativeParam: bool = True):
        super().__init__(indata)
        self.allowNegativeParam = bool(allowNegativeParam)
        self.is_linear = False
        sig_names = [
            s.decode("utf-8") if isinstance(s, bytes) else str(s)
            for s in indata.signals
        ]
        proc_names = [
            p.decode("utf-8") if isinstance(p, bytes) else str(p)
            for p in indata.procs
        ]
        self.params = np.array(sig_names, dtype=object)
        self.npoi = len(sig_names)
        self.npou = 0
        self.xparamdefault = np.ones(self.npoi, dtype=np.float64)
        self._nproc = len(proc_names)
        self._sig_idx = np.array([proc_names.index(s) for s in sig_names], dtype=np.int64)

        nproc = self._nproc
        sig_idx = self._sig_idx
        npoi = self.npoi

        def _host_eval(p_np):
            p_arr = np.asarray(p_np, dtype=np.float64).reshape(npoi)
            out = np.ones((1, nproc), dtype=np.float64)
            # Mildly nonlinear external response: scale = p + 0.05 * (p - 1)^2
            for k, col in enumerate(sig_idx):
                out[0, col] = p_arr[k] + 0.05 * (p_arr[k] - 1.0) ** 2
            return out

        def _host_jac(p_np):
            p_arr = np.asarray(p_np, dtype=np.float64).reshape(npoi)
            jac = np.zeros((1, nproc, npoi), dtype=np.float64)
            for k, col in enumerate(sig_idx):
                jac[0, col, k] = 1.0 + 0.1 * (p_arr[k] - 1.0)
            return jac

        val_spec = jax.ShapeDtypeStruct((1, nproc), jnp.float64)
        jac_spec = jax.ShapeDtypeStruct((1, nproc, npoi), jnp.float64)

        @jax.custom_jvp
        def _ext_compute(p):
            return jax.pure_callback(
                _host_eval, val_spec, p, vmap_method="sequential"
            )

        @_ext_compute.defjvp
        def _ext_compute_jvp(primals, tangents):
            (p,), (t,) = primals, tangents
            val = _ext_compute(p)
            jac = jax.pure_callback(
                _host_jac, jac_spec, jax.lax.stop_gradient(p), vmap_method="sequential"
            )
            return val, jnp.einsum("bpk,k->bp", jac, t)

        self._ext_compute = _ext_compute

    def compute(self, param: jax.Array, full: bool = False) -> jax.Array:
        p = jnp.asarray(param, dtype=jnp.float64).reshape(self.npoi)
        if not self.allowNegativeParam:
            p = p * p
        return self._ext_compute(p)


class SignalUpperCap(Constraints):
    """User-defined constraint loaded via `--constraints user_ext_plugin.SignalUpperCap sig 0.9`."""

    def __init__(self, indata, param_name: str, upper_bound: float):
        super().__init__(
            indata,
            labels=[f"{param_name}<={float(upper_bound)}"],
            lower=[-np.inf],
            upper=[float(upper_bound)],
        )
        self.param_name = str(param_name)
        self._idx: int | None = None

    @classmethod
    def parse_args(cls, indata, param_name: str, upper_bound: str):
        return cls(indata, param_name, float(upper_bound))

    def set_layout(self, parms):
        idx_map = self.resolve_indices(parms, [self.param_name], "SignalUpperCap")
        self._idx = idx_map[self.param_name]

    def values(self, x: jnp.ndarray) -> jnp.ndarray:
        assert self._idx is not None
        return jnp.asarray([x[self._idx]], dtype=jnp.float64)
'''


def test_external_callback_constrained_cli_hdf5_minimizer_record_and_two_pass() -> None:
    from rabbit import io_tools
    from rabbit_jax.io_and_aux import JaxFitInputData
    from rabbit_jax.param_models import compute_batched

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        h5_in = _build_datacard_h5(td_p)
        plugin_path = td_p / "user_ext_plugin.py"
        plugin_path.write_text(EXTERNAL_PLUGIN_SOURCE, encoding="utf-8")

        # Verify `compute_batched` works on the `pure_callback` + `custom_jvp` model
        sys.path.insert(0, str(td_p))
        try:
            import importlib

            mod = importlib.import_module("user_ext_plugin")
            indata = JaxFitInputData(h5_in)
            ext_pm = mod.ExternalCallbackMu(indata, allowNegativeParam=True)
            batch_p = jnp.asarray([[0.5, 1.0, 1.5]], dtype=jnp.float64)
            batched = np.asarray(compute_batched(ext_pm, batch_p), dtype=np.float64)
            assert batched.shape == (1, 2, 3)
            expected_sig = np.array([0.5, 1.0, 1.5]) + 0.05 * (np.array([0.5, 1.0, 1.5]) - 1.0) ** 2
            assert np.allclose(batched[0, 0, :], expected_sig, atol=1e-12)
            assert np.allclose(batched[0, 1, :], [1.0, 1.0, 1.0], atol=1e-12)
        finally:
            sys.path.remove(str(td_p))
            sys.modules.pop("user_ext_plugin", None)

        env = _cli_env(extra_pythonpath=td_p)

        # Pass 1: Constrained `trust-constr` with external pure_callback ParamModel,
        # dotted user constraint, and `--noHessian --noEDM`
        p1 = subprocess.run(
            [
                sys.executable,
                str(BIN_DIR / "rabbit_fit.py"),
                str(h5_in),
                "-t",
                "0",
                "--unblind",
                "--noBinByBinStat",
                "--allowNegativeParam",
                "--paramModel",
                "user_ext_plugin.ExternalCallbackMu",
                "--minimizerMethod",
                "trust-constr",
                "--constraints",
                "user_ext_plugin.SignalUpperCap",
                "sig",
                "0.9",
                "--noHessian",
                "--noEDM",
                "-o",
                str(td_p),
                "--outname",
                "fit_pass1.hdf5",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p1.returncode == 0, p1.stderr
        h5_pass1 = td_p / "fit_pass1.hdf5"
        assert h5_pass1.is_file()

        res1 = io_tools.get_fitresult(h5_pass1)
        assert int(res1["status"]) == 0
        assert int(res1["covstatus"]) == 0
        assert "cov" not in res1

        _, p_vals1, _ = io_tools.get_pulls_and_constraints(res1)
        assert abs(p_vals1[0] - 0.9) < 1e-6, f"Expected active cap sig=0.9, got {p_vals1}"

        # Check structured minimizer_status and minimizer_result written & readable back
        assert "minimizer_status" in res1 and isinstance(res1["minimizer_status"], dict)
        assert "minimizer_result" in res1 and isinstance(res1["minimizer_result"], dict)
        for key in ("minimizer_status", "minimizer_result"):
            mr = res1[key]
            assert str(mr["method"]) == "trust-constr"
            assert bool(mr["success"]) is True
            assert int(mr["status"]) in (1, 2)
            assert int(mr["nit"]) > 0
            assert int(mr["nfev"]) > 0
            assert isinstance(mr["message"], str) and len(mr["message"]) > 0
            assert np.isfinite(float(mr["optimality"])) and float(mr["optimality"]) < 1e-6
            assert np.isfinite(float(mr["barrier_parameter"])) and 0.0 < float(mr["barrier_parameter"]) < 1e-4
            assert float(mr["constr_violation"]) < 1e-8
            mult = np.asarray(mr["multipliers"], dtype=np.float64).reshape(-1)
            assert mult.shape == (1,)
            assert abs(float(mult[0])) > 1e-3, f"Expected non-zero multiplier on active cap, got {mult}"

        assert np.allclose(res1["minimizer_result"]["v"], res1["minimizer_result"]["multipliers"])

        # Pass 2: `--externalPostfit fit_pass1.hdf5 --noFit` computes constrained face-held cov!
        p2 = subprocess.run(
            [
                sys.executable,
                str(BIN_DIR / "rabbit_fit.py"),
                str(h5_in),
                "-t",
                "0",
                "--unblind",
                "--noBinByBinStat",
                "--allowNegativeParam",
                "--paramModel",
                "user_ext_plugin.ExternalCallbackMu",
                "--minimizerMethod",
                "trust-constr",
                "--constraints",
                "user_ext_plugin.SignalUpperCap",
                "sig",
                "0.9",
                "--externalPostfit",
                str(h5_pass1),
                "--noFit",
                "-o",
                str(td_p),
                "--outname",
                "fit_pass2.hdf5",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p2.returncode == 0, p2.stderr
        res2 = io_tools.get_fitresult(td_p / "fit_pass2.hdf5")
        assert int(res2["status"]) == 0
        assert int(res2["covstatus"]) == 3
        assert "cov" in res2
        cov2 = np.asarray(res2["cov"].get().values(), dtype=np.float64)
        # Active constraint on sig => sig variance is held at 0, lumi variance > 0
        assert abs(cov2[0, 0]) < 1e-10
        assert cov2[1, 1] > 0.0

        # Compare Pass 2 cov against single-pass constrained fit (default compute_postfit=True)
        p_full = subprocess.run(
            [
                sys.executable,
                str(BIN_DIR / "rabbit_fit.py"),
                str(h5_in),
                "-t",
                "0",
                "--unblind",
                "--noBinByBinStat",
                "--allowNegativeParam",
                "--paramModel",
                "user_ext_plugin.ExternalCallbackMu",
                "--minimizerMethod",
                "trust-constr",
                "--constraints",
                "user_ext_plugin.SignalUpperCap",
                "sig",
                "0.9",
                "-o",
                str(td_p),
                "--outname",
                "fit_full.hdf5",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_full.returncode == 0, p_full.stderr
        res_full = io_tools.get_fitresult(td_p / "fit_full.hdf5")
        assert int(res_full["covstatus"]) == 3
        cov_full = np.asarray(res_full["cov"].get().values(), dtype=np.float64)
        assert np.allclose(cov2, cov_full, rtol=1e-6, atol=1e-8)

        # Also verify unconstrained fit writes structured minimizer_status / minimizer_result
        p_unc = subprocess.run(
            [
                sys.executable,
                str(BIN_DIR / "rabbit_fit.py"),
                str(h5_in),
                "-t",
                "0",
                "--unblind",
                "--noBinByBinStat",
                "--allowNegativeParam",
                "--minimizerGtol",
                "1e-8",
                "-o",
                str(td_p),
                "--outname",
                "fit_unc.hdf5",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_unc.returncode == 0, p_unc.stderr
        res_unc = io_tools.get_fitresult(td_p / "fit_unc.hdf5")
        assert int(res_unc["status"]) == 0
        assert "minimizer_status" in res_unc and "minimizer_result" in res_unc
        mr_u = res_unc["minimizer_result"]
        assert bool(mr_u["success"]) is True
        assert int(mr_u["nit"]) > 0
        assert int(mr_u["nfev"]) > 0
        assert isinstance(mr_u["message"], str) and len(mr_u["message"]) > 0
        assert np.isfinite(float(mr_u["optimality"])) and float(mr_u["optimality"]) < 1e-6
        assert float(mr_u["constr_violation"]) == 0.0
        assert np.asarray(mr_u["multipliers"]).size == 0
