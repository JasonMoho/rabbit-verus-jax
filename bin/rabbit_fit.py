#!/usr/bin/env python3
"""Drop-in replacement for upstream `WMass/rabbit/bin/rabbit_fit.py` (ZERO TensorFlow).

Accepts upstream `rabbit_fit.py` CLI flags verbatim, executes on FP64 JAX
using core likelihood/morphing/Barlow-Beeston/constraint/impact kernels
generated from a Verus-verified IR (`verus/` -> `rabbit_jax/_verified_kernels.py`),
and writes upstream-compatible `fitresults*.hdf5` files.
"""

from __future__ import annotations

import argparse
import atexit
import logging
import logging.handlers
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

# Configure JAX/XLA memory defaults BEFORE any transitive `import jax`.
os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "xla_gpu_autotune_level" not in os.environ.get("XLA_FLAGS", ""):
    _cur_xla = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (f"{_cur_xla} --xla_gpu_autotune_level=0").strip()

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rabbit import fitter as rfitter  # noqa: E402
from rabbit import inputdata as rinputdata  # noqa: E402
from rabbit import io_tools as riotools  # noqa: E402
from rabbit import parsing as rparsing  # noqa: E402
from rabbit.constraints import helpers as rcons_helpers  # noqa: E402
from rabbit.mappings import helpers as rm_helpers  # noqa: E402
from rabbit.mappings import mapping as rm_mapping  # noqa: E402
from rabbit.param_models import helpers as rpm_helpers  # noqa: E402
from rabbit.regularization import helpers as rreg_helpers  # noqa: E402
from rabbit.regularization.lcurve import l_curve_optimize_tau, l_curve_scan_tau  # noqa: E402
from rabbit_jax import _verified_dispatch as _vd  # noqa: E402

logger = logging.getLogger("rabbit_fit")


def make_parser():
    parser = rparsing.common_parser()
    parser.add_argument("--outname", default="fitresults.hdf5")
    parser.add_argument("--fullNll", action="store_true")
    parser.add_argument("--contourScan", default=None, type=str, nargs="*")
    parser.add_argument("--contourLevels", default=[1.0, 2.0], type=float, nargs="+")
    parser.add_argument("--contourScan2D", default=None, type=str, nargs="+", action="append")
    parser.add_argument("--significance", default=None, type=str, nargs="*")
    parser.add_argument("--scan", default=None, type=str, nargs="*")
    parser.add_argument("--scan2D", default=None, type=str, nargs="+", action="append")
    parser.add_argument("--scanPoints", default=15, type=int)
    parser.add_argument("--scanRange", default=3.0, type=float)
    parser.add_argument("--scanRangeUsePrefit", default=False, action="store_true")
    parser.add_argument("--scanSaveDetail", default=False, action="store_true")
    parser.add_argument("--prefitOnly", default=False, action="store_true")
    parser.add_argument("--saveHists", default=False, action="store_true")
    parser.add_argument("--saveHistsPerProcess", default=False, action="store_true")
    parser.add_argument("--computeHistErrors", default=False, action="store_true")
    parser.add_argument("--computeHistErrorsPerProcess", default=False, action="store_true")
    parser.add_argument("--computeHistCov", default=False, action="store_true")
    parser.add_argument("--computeHistImpacts", default=False, action="store_true")
    parser.add_argument("--computeHistGaussianImpacts", default=False, action="store_true")
    parser.add_argument("--computeVariations", default=False, action="store_true")
    parser.add_argument("--computeSaturatedProjectionTests", default=False, action="store_true")
    parser.add_argument("--noChi2", default=False, action="store_true")
    parser.add_argument("--externalPostfit", "--snapshot", dest="externalPostfit", default=None, type=str)
    parser.add_argument("--externalPostfitResult", default=None, type=str)
    parser.add_argument("--noFit", default=False, action="store_true")
    parser.add_argument("--noPostfitProfileBB", default=False, action="store_true")
    parser.add_argument("--doImpacts", default=False, action="store_true")
    parser.add_argument("--globalImpacts", default=False, action="store_true")
    parser.add_argument("--gaussianGlobalImpacts", default=False, action="store_true")
    parser.add_argument("--globalImpactsDisableJVP", default=False, action="store_true")
    parser.add_argument("--globalImpactsEager", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--nonProfiledImpacts", default=False, action="store_true")
    parser.add_argument("--asymImpacts", default=False, action="store_true")
    parser.add_argument("--asymImpactsInclude", default=None, nargs="+")
    parser.add_argument("--asymImpactsExclude", default=None, nargs="+")
    parser.add_argument("--asymImpactsHess", default="exact", choices=rfitter.CONTOUR_HESS_MODES)
    parser.add_argument("--asymImpactsTol", default=1e-6, type=float)
    parser.add_argument("--globalAsymImpacts", default=False, action="store_true")
    parser.add_argument("--globalAsymImpactsInclude", default=None, nargs="+")
    parser.add_argument("--globalAsymImpactsExclude", default=None, nargs="+")
    parser.add_argument("--globalAsymImpactsSigma", default=1.0, type=float)
    parser.add_argument("--globalAsymImpactsLinearWarmstart", default=False, action="store_true")
    parser.add_argument("--lCurveScan", default=False, action="store_true")
    parser.add_argument("--lCurveOptimize", default=False, action="store_true")
    parser.add_argument("--regularizationStrength", default=0.0, type=float)
    return parser


# Fail-closed registry of parsed upstream CLI options not yet implemented in
# rabbit-verus-jax. Kept as a plain module-level dict assignment so static
# audits (`verikon port-audit cli-flags`) verify zero silently ignored flags.
UNIMPLEMENTED_OPTIONS = {
    "asymImpacts": "asymmetric traditional impacts (--asymImpacts) are not yet implemented in rabbit_fit.py",
    "asymImpactsExclude": "asymmetric traditional impacts (--asymImpactsExclude) are not yet implemented in rabbit_fit.py",
    "asymImpactsHess": "asymmetric traditional impacts (--asymImpactsHess) are not yet implemented in rabbit_fit.py",
    "asymImpactsInclude": "asymmetric traditional impacts (--asymImpactsInclude) are not yet implemented in rabbit_fit.py",
    "asymImpactsTol": "asymmetric traditional impacts (--asymImpactsTol) are not yet implemented in rabbit_fit.py",
    "computeSaturatedProjectionTests": "saturated projection tests (--computeSaturatedProjectionTests) are not yet implemented in rabbit_fit.py",
    "contourLevels": "likelihood contour scans (--contourLevels) are not yet implemented in rabbit_fit.py",
    "contourScan": "1D likelihood contour scans (--contourScan) are not yet implemented in rabbit_fit.py",
    "contourScan2D": "2D likelihood contour scans (--contourScan2D) are not yet implemented in rabbit_fit.py",
    "devices": "multi-device selection (--devices) is not yet implemented in rabbit_fit.py",
    "diagnostics": "minimizer/beta diagnostics (--diagnostics) are not yet implemented in rabbit_fit.py",
    "fullNll": "full-NLL constant offset evaluation (--fullNll) is not yet implemented in rabbit_fit.py",
    "globalAsymImpacts": "asymmetric global impacts (--globalAsymImpacts) are not yet implemented in rabbit_fit.py",
    "globalAsymImpactsExclude": "asymmetric global impacts (--globalAsymImpactsExclude) are not yet implemented in rabbit_fit.py",
    "globalAsymImpactsInclude": "asymmetric global impacts (--globalAsymImpactsInclude) are not yet implemented in rabbit_fit.py",
    "globalAsymImpactsLinearWarmstart": "asymmetric global impacts (--globalAsymImpactsLinearWarmstart) are not yet implemented in rabbit_fit.py",
    "globalAsymImpactsSigma": "asymmetric global impacts (--globalAsymImpactsSigma) are not yet implemented in rabbit_fit.py",
    "globalImpactsDisableJVP": "disabling JVP global impacts (--globalImpactsDisableJVP) is not yet implemented in rabbit_fit.py",
    "globalImpactsEager": "eager global impacts mode (--globalImpactsEager) is not yet implemented in rabbit_fit.py",
    "hvpMethod": "selecting HVP differentiation mode (--hvpMethod) is not yet implemented in rabbit_fit.py",
    "minimizerFtol": "minimizer ftol override (--minimizerFtol) is not yet implemented in rabbit_fit.py",
    "minimizerInitialBarrier": "trust-constr initial barrier (--minimizerInitialBarrier) is not yet implemented in rabbit_fit.py",
    "minimizerInitialBarrierTol": "trust-constr initial barrier tol (--minimizerInitialBarrierTol) is not yet implemented in rabbit_fit.py",
    "minimizerInitialTrRadius": "trust-region initial radius (--minimizerInitialTrRadius) is not yet implemented in rabbit_fit.py",
    "minimizerWarmStart": "minimizer warm-start mode (--minimizerWarmStart) is not yet implemented in rabbit_fit.py",
    "nDevices": "multi-device sharding (--nDevices != 1) is not yet implemented in rabbit_fit.py",
    "nonProfiledImpacts": "non-profiled impacts (--nonProfiledImpacts) are not yet implemented in rabbit_fit.py",
    "precondition": "Hessian preconditioning (--precondition) is not yet implemented in rabbit_fit.py",
    "preconditionBlockThreshold": "Hessian preconditioning (--preconditionBlockThreshold) is not yet implemented in rabbit_fit.py",
    "preconditionBlocks": "Hessian preconditioning (--preconditionBlocks) is not yet implemented in rabbit_fit.py",
    "preconditionFrom": "Hessian preconditioning (--preconditionFrom) is not yet implemented in rabbit_fit.py",
    "preconditionParams": "Hessian preconditioning (--preconditionParams) is not yet implemented in rabbit_fit.py",
    "preconditionRidge": "Hessian preconditioning (--preconditionRidge) is not yet implemented in rabbit_fit.py",
    "preconditionTransform": "Hessian preconditioning (--preconditionTransform) is not yet implemented in rabbit_fit.py",
    "scan2D": "2D likelihood scans (--scan2D) are not yet implemented in rabbit_fit.py",
    "scanRangeUsePrefit": "prefit scan range (--scanRangeUsePrefit) is not yet implemented in rabbit_fit.py",
    "scanSaveDetail": "detailed scan output (--scanSaveDetail) is not yet implemented in rabbit_fit.py",
    "toysDataMode": "toy data mode override (--toysDataMode) is not yet implemented in rabbit_fit.py",
    "toysDataRandomize": "toy data randomization mode (--toysDataRandomize) is not yet implemented in rabbit_fit.py",
}


def _validate_supported_options(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Fail closed with exit code 2 if any unimplemented CLI option is passed."""
    option_flags: dict[str, str] = {}
    for action in parser._actions:
        if action.dest:
            flags = [opt for opt in action.option_strings if opt.startswith("--")] or list(action.option_strings)
            if flags:
                option_flags[action.dest] = "/".join(flags)

    errors: list[str] = []
    for dest, reason in UNIMPLEMENTED_OPTIONS.items():
        default = parser.get_default(dest)
        val = getattr(args, dest, default)
        if val != default:
            flag_str = option_flags.get(dest, f"--{dest}")
            errors.append(f"  - {flag_str} (got {val!r}, default {default!r}): {reason}")

    if errors:
        msg = (
            "ERROR [rabbit_fit] Unsupported/unimplemented CLI option(s) for rabbit-verus-jax:\n"
            + "\n".join(errors)
            + "\nRefusing to silently ignore unsupported options. Remove these flags or use upstream WMass/rabbit."
        )
        print(msg, file=sys.stderr)
        raise SystemExit(2)


def _resolve_outpath(outpath: str, outname: str, postfix: Optional[str]) -> Path:
    out_dir = Path(outpath)
    p = Path(outname)
    stem = p.stem if p.suffix else p.name
    suffix = p.suffix if p.suffix else ".hdf5"
    if postfix:
        fname = f"{stem}_{postfix}{suffix}"
    else:
        fname = f"{stem}{suffix}"
    return out_dir / fname


def _reported_params_and_cov(
    x: np.ndarray,
    cov: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return fit coordinates and covariance directly (1:1 with upstream `bin/rabbit_fit.py` `parms`)."""
    return np.asarray(x, dtype=np.float64).copy(), np.asarray(cov, dtype=np.float64).copy()


def _invert_sym_block(h_sub: np.ndarray) -> np.ndarray:
    """Invert a symmetric positive-definite (or fallback LU/pinv) sub-Hessian block."""
    n = int(h_sub.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    h_sym = 0.5 * (h_sub + h_sub.T)
    try:
        import scipy.linalg as _sl

        c_fac = _sl.cho_factor(h_sym, lower=True, check_finite=False)
        inv_m = _sl.cho_solve(c_fac, np.eye(n, dtype=np.float64), check_finite=False)
        if np.all(np.isfinite(inv_m)):
            return 0.5 * (inv_m + inv_m.T)
    except Exception:
        pass
    try:
        inv_m = np.linalg.inv(h_sym)
        if np.all(np.isfinite(inv_m)):
            return 0.5 * (inv_m + inv_m.T)
    except np.linalg.LinAlgError:
        pass
    inv_m = np.linalg.pinv(h_sym)
    return 0.5 * (inv_m + inv_m.T)


def _compute_traditional_impacts(
    cov: np.ndarray,
    *,
    target_indices: Sequence[int],
    npoi: int,
    npou: int,
    nsyst: int,
    systgroups: Sequence[str],
    systgroupidxs: Sequence[Sequence[int]],
    constrained_mask: Optional[np.ndarray] = None,
    bread: Optional[np.ndarray] = None,
    frozen_mask: Optional[np.ndarray] = None,
    cov_stat: Optional[np.ndarray] = None,
    cov_stat_no_bbb: Optional[np.ndarray] = None,
    bin_by_bin_stat: bool = False,
    mcstat_extra_var: Optional[np.ndarray] = None,
) -> tuple[Optional[np.ndarray], list[str], Optional[np.ndarray], list[str]]:
    """Compute traditional per-parameter and grouped impacts 1:1 with upstream `WMass/rabbit`.

    Column order in `impacts_grouped` matches `rabbit/workspace.py:getGroupedImpactsAxes`
    and `rabbit/impacts/traditional_impacts.py:impacts_parms`:
      - `[...systgroups, "stat", "binByBinStat"]` when `bin_by_bin_stat=True`
      - `[...systgroups, "stat"]` when `bin_by_bin_stat=False`
      - optional trailing `["mcStatDebias", "mcStat"]` when `mcstat_extra_var` is provided
    Does NOT append an extra `"Total"` column (`io_tools.read_impacts_poi(..., add_total=True)`
    adds `"Total"` on read when requested).
    """
    t_idx = [int(i) for i in target_indices]
    nt = len(t_idx)
    if nt <= 0:
        return None, [], None, []
    npar = cov.shape[0]
    syst_off = npoi + npou
    imp_mat: Optional[np.ndarray] = None
    if npar > 0:
        p_var = np.diag(cov)
        p_err = np.sqrt(np.maximum(p_var, 0.0))
        valid = np.isfinite(p_err) & (p_err > 0.0)
        imp_mat = np.zeros((nt, npar), dtype=np.float64)
        for row_i, p in enumerate(t_idx):
            imp_mat[row_i, valid] = cov[p, valid] / p_err[valid]

    grp_names = [str(g) for g in systgroups]
    grp_idxs = [[syst_off + int(i) for i in idxs] for idxs in systgroupidxs]

    all_grp_names = list(grp_names) + ["stat"]
    if bin_by_bin_stat:
        all_grp_names.append("binByBinStat")
    if mcstat_extra_var is not None:
        all_grp_names.extend(["mcStatDebias", "mcStat"])

    grp_mat = np.zeros((nt, len(all_grp_names)), dtype=np.float64)
    import jax
    import jax.numpy as jnp
    import scipy.linalg as _sl

    use_gpu_solve = any(d.platform == "gpu" for d in jax.devices())
    frozen_arr = (
        np.asarray(frozen_mask, dtype=bool)
        if frozen_mask is not None
        else np.zeros(npar, dtype=bool)
    )

    @jax.jit
    def _gpu_cho_quad(sub_j: jax.Array, v_j: jax.Array) -> jax.Array:
        c_j, lo = jax.scipy.linalg.cho_factor(sub_j, lower=True)
        sol_j = jax.scipy.linalg.cho_solve((c_j, lo), v_j.T)
        return jnp.einsum("ij,ji->i", v_j, sol_j)

    @jax.jit
    def _gpu_lu_quad(sub_j: jax.Array, v_j: jax.Array) -> jax.Array:
        sol_j = jnp.linalg.solve(sub_j, v_j.T)
        return jnp.einsum("ij,ji->i", v_j, sol_j)

    def _fast_quad_solve(mem_idx: Sequence[int]) -> np.ndarray:
        sub_m = cov[np.ix_(mem_idx, mem_idx)]
        v_mat = cov[np.ix_(t_idx, mem_idx)]
        if use_gpu_solve and len(mem_idx) >= 1024:
            sub_j = jnp.asarray(sub_m, dtype=jnp.float64)
            v_j = jnp.asarray(v_mat, dtype=jnp.float64)
            try:
                val_np = np.asarray(_gpu_cho_quad(sub_j, v_j), dtype=np.float64)
                if np.all(np.isfinite(val_np)):
                    return val_np
            except Exception:
                pass
            val_np = np.asarray(_gpu_lu_quad(sub_j, v_j), dtype=np.float64)
            if np.all(np.isfinite(val_np)):
                return val_np

        try:
            c_fac = _sl.cho_factor(sub_m, lower=True, check_finite=False)
            sol_np = _sl.cho_solve(c_fac, v_mat.T, check_finite=False)
            if np.all(np.isfinite(sol_np)):
                return np.einsum("ij,ji->i", v_mat, sol_np)
        except Exception:
            pass
        sol_np = np.linalg.solve(sub_m, v_mat.T)
        return np.einsum("ij,ji->i", v_mat, sol_np)

    for gi, mem in enumerate(grp_idxs):
        mem_act = [m for m in mem if 0 <= m < npar and (not bool(frozen_arr[m]))]
        if not mem_act:
            continue
        try:
            val_sq = _fast_quad_solve(mem_act)
            grp_mat[:, gi] = np.sqrt(np.maximum(val_sq, 0.0))
        except Exception:
            if imp_mat is not None:
                grp_mat[:, gi] = np.linalg.norm(imp_mat[:, mem_act], axis=1)

    stat_col = len(grp_names)
    bbb_sq: Optional[np.ndarray] = None

    if cov_stat is not None:
        if bin_by_bin_stat and cov_stat_no_bbb is not None:
            data_stat_v = np.maximum(np.diag(cov_stat_no_bbb)[t_idx], 0.0)
            bbb_sq = np.diag(cov_stat - cov_stat_no_bbb)[t_idx]
            grp_mat[:, stat_col] = np.sqrt(data_stat_v)
            grp_mat[:, stat_col + 1] = np.sqrt(np.maximum(bbb_sq, 0.0))
        else:
            stat_v = np.maximum(np.diag(cov_stat)[t_idx], 0.0)
            grp_mat[:, stat_col] = np.sqrt(stat_v)
            if bin_by_bin_stat:
                bbb_sq = np.zeros(nt, dtype=np.float64)
                grp_mat[:, stat_col + 1] = 0.0
    else:
        # Fallback when full Hessian `bread` is unavailable (e.g. external cov without Hessian)
        if constrained_mask is not None:
            all_s = [
                i for i in range(syst_off, syst_off + nsyst)
                if bool(constrained_mask[i]) and (not bool(frozen_arr[i]))
            ]
        else:
            all_s = [
                i for i in range(syst_off, syst_off + nsyst)
                if (i not in set(t_idx)) and (not bool(frozen_arr[i]))
            ]
        tot_v = np.maximum(np.diag(cov)[t_idx], 0.0)
        stat_v = None
        all_s_set = set(all_s)
        if bread is not None and all_s and all(t not in all_s_set for t in t_idx):
            active_mask = ~frozen_arr if frozen_mask is not None else (np.diag(cov) > 0.0)
            u_idx = [i for i in range(npar) if bool(active_mask[i]) and (i not in all_s_set)]
            if u_idx and all(t in u_idx for t in t_idx):
                u_pos = {idx: pos for pos, idx in enumerate(u_idx)}
                t_in_u = [u_pos[t] for t in t_idx]
                c_u = _invert_sym_block(bread[np.ix_(u_idx, u_idx)])
                cand = np.array([c_u[pos, pos] for pos in t_in_u], dtype=np.float64)
                if np.all(np.isfinite(cand)):
                    stat_v = np.maximum(cand, 0.0)

        if stat_v is None:
            syst_v = np.zeros(nt, dtype=np.float64)
            if all_s:
                try:
                    syst_v = _fast_quad_solve(all_s)
                except Exception:
                    if imp_mat is not None:
                        syst_v = np.sum(imp_mat[:, all_s] ** 2, axis=1)
            stat_v = np.maximum(tot_v - syst_v, 0.0)
        grp_mat[:, stat_col] = np.sqrt(stat_v)
        if bin_by_bin_stat:
            bbb_sq = np.zeros(nt, dtype=np.float64)
            grp_mat[:, stat_col + 1] = 0.0

    if mcstat_extra_var is not None:
        extra_col = stat_col + (2 if bin_by_bin_stat else 1)
        var_debias = np.maximum(np.asarray(mcstat_extra_var, dtype=np.float64)[t_idx], 0.0)
        var_mcstat = var_debias + (np.maximum(bbb_sq, 0.0) if bbb_sq is not None else 0.0)
        grp_mat[:, extra_col] = np.sqrt(var_debias)
        grp_mat[:, extra_col + 1] = np.sqrt(var_mcstat)

    return imp_mat, [], grp_mat, all_grp_names


def _get_name_label_expected_hists(
    name: Optional[str] = None,
    label: Optional[str] = None,
    prefit: bool = False,
    variations: bool = False,
    process_axis: bool = False,
) -> tuple[str, str]:
    if name is None:
        name = "hist"
        name += "_prefit" if prefit else "_postfit"
        if not process_axis:
            name += "_inclusive"
        if variations:
            name += "_variations"
    if label is None:
        label = "expected number of events, "
        label = f"prefit {label}" if prefit else f"postfit {label}"
        if not process_axis:
            label += "for all processes combined, "
        if variations:
            label += "with variations, "
    return name, label


def _axis_extent_len(ax: Any, flow: bool) -> int:
    if isinstance(ax, dict):
        kind = ax.get("kind", "str")
        if kind == "str":
            return len(ax["labels"])
        if kind == "int":
            return int(ax["stop"]) - int(ax["start"])
        if kind == "regular":
            return int(ax["bins"])
        return max(0, len(ax["edges"]) - 1)
    if flow and hasattr(ax, "extent") and getattr(ax, "categories", None) is None:
        return int(ax.extent)
    return int(ax.size)


def _make_hist_spec(
    name: str,
    axes: Sequence[Any],
    values: Any,
    *,
    variances: Any = None,
    start: Optional[int] = None,
    stop: Optional[int] = None,
    label: Optional[str] = None,
    is_matrix: bool = False,
    flow: bool = False,
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    var = None if variances is None else np.asarray(variances, dtype=np.float64)
    if start is not None or stop is not None:
        if is_matrix:
            arr = arr[start:stop, start:stop]
            if var is not None:
                var = var[start:stop, start:stop]
        else:
            arr = arr[start:stop]
            if var is not None:
                var = var[start:stop]

    shape = tuple(_axis_extent_len(a, flow) for a in axes)
    arr = arr.reshape(shape)
    if var is not None:
        var = var.reshape(shape)

    return {
        "__hist_spec__": True,
        "name": str(name),
        "axes": list(axes),
        "values": arr,
        "variances": var,
        "label": label,
        "flow": bool(flow),
    }


def _make_1d_integer_hist_spec(
    values: Sequence[float] | np.ndarray,
    name_x: str,
    name_y: str,
) -> tuple[str, dict[str, Any]]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    ax = {"kind": "int", "start": 0, "stop": int(arr.size), "name": str(name_x)}
    hname = f"{name_x}_{name_y}"
    return hname, _make_hist_spec(hname, [ax], arr, label=f"{name_x} {name_y}")


def _ensure_mapping_bucket(mappings_out: dict[str, Any], mapping_key: str) -> dict[str, Any]:
    return mappings_out.setdefault(str(mapping_key), {"channels": {}})


def _save_observed_hists(
    mappings: Sequence[Any],
    fitter: Any,
    mappings_out: dict[str, Any],
) -> None:
    data_cov_inv = (
        np.asarray(fitter.data_cov_inv_j, dtype=np.float64)
        if getattr(fitter, "data_cov_inv_j", None) is not None
        else None
    )
    for mapping in mappings:
        if not getattr(mapping, "has_data", True):
            continue
        vals_data, vars_data, cov_data = mapping.get_data(
            fitter.indata.data_obs,
            data_var=fitter.indata.data_var,
            data_cov_inv=getattr(fitter.indata, "data_cov_inv", None),
        )
        vals_nobs, vars_nobs, cov_nobs = mapping.get_data(
            fitter.nobs_np,
            data_var=fitter.varnobs_np,
            data_cov_inv=data_cov_inv,
        )
        bucket = _ensure_mapping_bucket(mappings_out, mapping.key)
        start = 0
        for channel, info in mapping.channel_info.items():
            axes = list(info["axes"])
            stop = start + (int(np.prod([a.size for a in axes])) if axes else 1)
            if info.get("masked", False):
                continue
            hist_axes = axes if len(axes) > 0 else [
                {"kind": "int", "start": 0, "stop": 1, "name": "yield"}
            ]
            ch_dict = bucket["channels"].setdefault(str(channel), {})
            ch_dict["hist_data_obs"] = _make_hist_spec(
                "hist_data_obs",
                hist_axes,
                vals_data,
                variances=vars_data,
                start=start,
                stop=stop,
                label="observed number of events in data",
            )
            ch_dict["hist_nobs"] = _make_hist_spec(
                "hist_nobs",
                hist_axes,
                vals_nobs,
                variances=vars_nobs,
                start=start,
                stop=stop,
                label="observed number of events for fit",
            )
            if getattr(fitter.indata, "data_cov_inv", None) is not None:
                axes_x = [rm_helpers.clone_axis_with_name(a, f"{getattr(a, 'name', 'x')}_x") if not isinstance(a, dict) else {**a, "name": f"{a['name']}_x"} for a in hist_axes]
                axes_y = [rm_helpers.clone_axis_with_name(a, f"{getattr(a, 'name', 'y')}_y") if not isinstance(a, dict) else {**a, "name": f"{a['name']}_y"} for a in hist_axes]
                ch_dict["cov_data_obs"] = _make_hist_spec(
                    "cov_data_obs",
                    [*axes_x, *axes_y],
                    cov_data,
                    start=start,
                    stop=stop,
                    is_matrix=True,
                    label="covariance of observed number of events in data",
                )
            if data_cov_inv is not None:
                axes_x = [rm_helpers.clone_axis_with_name(a, f"{getattr(a, 'name', 'x')}_x") if not isinstance(a, dict) else {**a, "name": f"{a['name']}_x"} for a in hist_axes]
                axes_y = [rm_helpers.clone_axis_with_name(a, f"{getattr(a, 'name', 'y')}_y") if not isinstance(a, dict) else {**a, "name": f"{a['name']}_y"} for a in hist_axes]
                ch_dict["cov_nobs_obs"] = _make_hist_spec(
                    "cov_nobs_obs",
                    [*axes_x, *axes_y],
                    cov_nobs,
                    start=start,
                    stop=stop,
                    is_matrix=True,
                    label="covariance of observed number of events for fit",
                )
            start = stop


def _add_expected_hists_to_bucket(
    mappings_out: dict[str, Any],
    mapping: Any,
    fitter: Any,
    exp: np.ndarray,
    *,
    var: Optional[np.ndarray] = None,
    cov: Optional[np.ndarray] = None,
    impacts: Optional[np.ndarray] = None,
    impacts_grouped: Optional[np.ndarray] = None,
    gaussian_impacts: Optional[np.ndarray] = None,
    gaussian_impacts_grouped: Optional[np.ndarray] = None,
    process_axis: bool = False,
    variations: bool = False,
    prefit: bool = False,
    has_mcstat_extra: bool = False,
) -> None:
    name, label = _get_name_label_expected_hists(
        prefit=prefit, variations=variations, process_axis=process_axis
    )
    all_parms = [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in fitter.parms]
    gi_axis = {"kind": "str", "labels": all_parms, "name": "impacts"}
    gi_grp_labels = fitter.global_impact_group_labels(has_mcstat_extra=has_mcstat_extra)
    gi_grp_axis = {"kind": "str", "labels": gi_grp_labels, "name": "impacts"}
    ggi_grp_labels = fitter.gaussian_global_impact_group_labels()
    ggi_grp_axis = {"kind": "str", "labels": ggi_grp_labels, "name": "impacts"}

    var_axes: list[Any] = []
    if variations:
        var_axes = [
            {"kind": "str", "labels": all_parms, "name": "vars"},
            {"kind": "regular", "bins": 2, "start": -2.0, "stop": 2.0, "name": "downUpVar"},
        ]

    bucket = _ensure_mapping_bucket(mappings_out, mapping.key)
    start = 0
    for channel, info in mapping.channel_info.items():
        axes = list(info["axes"])
        flow = bool(info.get("flow", False))
        stop = start + (
            int(np.prod([a.extent if flow else a.size for a in axes])) if axes else 1
        )
        hist_axes: list[Any] = list(axes)
        if len(hist_axes) == 0:
            hist_axes = [{"kind": "int", "start": 0, "stop": 1, "name": "yield"}]
        if process_axis:
            procs = [
                p.decode("utf-8") if isinstance(p, bytes) else str(p)
                for p in info["processes"]
            ]
            hist_axes.append({"kind": "str", "labels": procs, "name": "processes"})

        ch_dict = bucket["channels"].setdefault(str(channel), {})
        ch_dict[name] = _make_hist_spec(
            name,
            [*hist_axes, *var_axes],
            exp,
            variances=var,
            start=start,
            stop=stop,
            label=label,
            flow=flow,
        )
        if impacts is not None:
            ch_dict[f"{name}_global_impacts"] = _make_hist_spec(
                f"{name}_global_impacts",
                [*hist_axes, gi_axis],
                impacts,
                start=start,
                stop=stop,
                label=label,
                flow=flow,
            )
        if impacts_grouped is not None:
            ch_dict[f"{name}_global_impacts_grouped"] = _make_hist_spec(
                f"{name}_global_impacts_grouped",
                [*hist_axes, gi_grp_axis],
                impacts_grouped,
                start=start,
                stop=stop,
                label=label,
                flow=flow,
            )
        if gaussian_impacts is not None:
            ch_dict[f"{name}_gaussian_global_impacts"] = _make_hist_spec(
                f"{name}_gaussian_global_impacts",
                [*hist_axes, gi_axis],
                gaussian_impacts,
                start=start,
                stop=stop,
                label=label,
                flow=flow,
            )
        if gaussian_impacts_grouped is not None:
            ch_dict[f"{name}_gaussian_global_impacts_grouped"] = _make_hist_spec(
                f"{name}_gaussian_global_impacts_grouped",
                [*hist_axes, ggi_grp_axis],
                gaussian_impacts_grouped,
                start=start,
                stop=stop,
                label=label,
                flow=flow,
            )
        start = stop

    if cov is not None:
        cov_arr = np.asarray(cov, dtype=np.float64)
        flat_x = {"kind": "int", "start": 0, "stop": int(cov_arr.shape[0]), "name": "x"}
        flat_y = {"kind": "int", "start": 0, "stop": int(cov_arr.shape[1]), "name": "y"}
        bucket[f"{name}_cov"] = _make_hist_spec(
            f"{name}_cov",
            [flat_x, flat_y],
            cov_arr,
            label=f"{label} covariance",
            is_matrix=True,
        )


def _save_hists(
    args: Any,
    mappings: Sequence[Any],
    fitter: Any,
    mappings_out: dict[str, Any],
    *,
    prefit: bool,
    profile: bool,
) -> None:
    has_mcstat_extra = bool(
        (not prefit)
        and getattr(fitter, "mcstat_debias_active", False)
        and getattr(fitter, "cov_curv", None) is not None
    )
    for mapping in mappings:
        if prefit and getattr(mapping, "skip_prefit", False):
            continue

        if not getattr(mapping, "skip_incusive", False):
            exp, aux = fitter.expected_events(
                mapping,
                inclusive=True,
                compute_variance=bool(args.computeHistErrors),
                compute_cov=bool(args.computeHistCov),
                compute_chi2=(not bool(args.noChi2)) and bool(getattr(mapping, "has_data", True)),
                compute_global_impacts=bool(args.computeHistImpacts),
                compute_gaussian_global_impacts=bool(args.computeHistGaussianImpacts),
                profile=profile,
            )
            _add_expected_hists_to_bucket(
                mappings_out,
                mapping,
                fitter,
                exp,
                var=aux[0],
                cov=aux[1],
                impacts=aux[2],
                impacts_grouped=aux[3],
                gaussian_impacts=aux[4],
                gaussian_impacts_grouped=aux[5],
                prefit=prefit,
                has_mcstat_extra=has_mcstat_extra,
            )
            if aux[-2] is not None:
                bucket = _ensure_mapping_bucket(mappings_out, mapping.key)
                postfix = "_prefit" if prefit else ""
                bucket[f"chi2{postfix}"] = float(aux[-2])
                bucket[f"ndf{postfix}"] = int(aux[-1])

        if args.saveHistsPerProcess and not getattr(mapping, "skip_per_process", False):
            exp_p, aux_p = fitter.expected_events(
                mapping,
                inclusive=False,
                compute_variance=bool(args.computeHistErrorsPerProcess),
                profile=profile,
            )
            _add_expected_hists_to_bucket(
                mappings_out,
                mapping,
                fitter,
                exp_p,
                var=aux_p[0],
                process_axis=True,
                prefit=prefit,
                has_mcstat_extra=has_mcstat_extra,
            )

        if args.computeVariations:
            if args.noHessian:
                raise RuntimeError(
                    "--computeVariations requires the parameter covariance matrix and is incompatible with --noHessian."
                )
            var_cov = fitter.prefit_covariance(unconstrained_err=1.0) if prefit else None
            exp_v, _ = fitter.expected_events(
                mapping,
                inclusive=True,
                compute_variance=False,
                compute_variations=True,
                profile=profile,
                cov=var_cov,
            )
            _add_expected_hists_to_bucket(
                mappings_out,
                mapping,
                fitter,
                exp_v,
                variations=True,
                prefit=prefit,
            )


def _run_single_jax_dataset(
    fitter: Any,
    indata: Any,
    args: Any,
    *,
    dataset_kind: str,
    nobs: np.ndarray,
    varnobs: Optional[np.ndarray],
    do_blinding: bool,
    mappings: Sequence[Any] = (),
) -> dict[str, Any]:
    fitter.defaultassign()
    # Apply --expectSignal if requested (sets initial POI values before Asimov/fit)
    if args.expectSignal:
        for pname, val_s in args.expectSignal:
            if pname not in fitter._parm_to_idx:
                raise ValueError(
                    f"Unknown parameter {pname!r} passed to --expectSignal "
                    f"(available parameters: {list(fitter.parms)})"
                )
            val = float(val_s)
            idx = fitter._parm_to_idx[pname]
            if idx < fitter.npoi and not fitter.allowNegativeParam:
                if val < 0.0:
                    raise ValueError(
                        f"--expectSignal {pname} {val} requires --allowNegativeParam when value < 0"
                    )
                x_val = float(np.sqrt(val))
            else:
                x_val = val
            fitter.x[idx] = x_val
            fitter.x0[idx] = x_val
    # Apply --setConstraintMinimum (sets BOTH x0 and x BEFORE Asimov generation!)
    if args.setConstraintMinimum:
        for pname, val_s in args.setConstraintMinimum:
            if pname not in fitter._parm_to_idx:
                raise RuntimeError(
                    f"Unknown parameter {pname!r} passed to --setConstraintMinimum "
                    f"(available parameters: {list(fitter.parms)})"
                )
            val = float(val_s)
            idx = fitter._parm_to_idx[pname]
            fitter.x0[idx] = val
            fitter.x[idx] = val

    # Disarm blinding before Asimov generation (1:1 with upstream defaultassign()),
    # then arm after nobs setup only when fitting real data (or forced blindingFrame).
    if do_blinding:
        fitter.blinding.arm(False)

    if dataset_kind == "asimov":
        asimov_obs = np.asarray(fitter.expected_yield(profile=False, full=False), dtype=np.float64)
        asimov_var = (
            varnobs
            if (varnobs is not None)
            else (fitter.mc_variance_np if args.chisqVariance == "mc" else asimov_obs)
        )
        fitter.set_nobs(asimov_obs, asimov_var if fitter.chisqFit else None)
    else:
        fitter.set_nobs(nobs, varnobs)

    # Save observed & prefit mapping histograms BEFORE arming blinding or fitting (1:1 upstream)
    mappings_out: dict[str, Any] = {}
    if args.saveHists and mappings:
        _save_observed_hists(mappings, fitter, mappings_out)
        _save_hists(args, mappings, fitter, mappings_out, prefit=True, profile=False)

    if do_blinding and (dataset_kind != "asimov" or args.blindingFrame != "auto"):
        fitter.blinding.arm(True)

    # Restore external postfit / snapshot parameters (and optional covariance) before fitting or --noFit
    if args.externalPostfit is not None:
        fitter.load_fitresult(
            args.externalPostfit,
            args.externalPostfitResult,
            profile=not bool(args.noPostfitProfileBB),
        )

    # Build Verus-verified fit dispatch plan (enforces zero silent fallbacks across
    # --covMode, --mcStatDebias, --externalPostfit/--snapshot + --noFit, --globalImpacts).
    dispatch_req = _vd.FitDispatchRequest(
        cov_mode=_vd.CovMode(str(args.covMode)),
        debias_mode=_vd.DebiasMode(str(args.mcStatDebias)),
        debias_cov_mode=_vd.DebiasCovMode(str(args.mcStatDebiasCov)),
        has_folds=bool(getattr(fitter, "_fold_debias_active", lambda: False)()),
        has_mcstat_m=bool(getattr(fitter, "mcstat_M", None) is not None),
        want_global_impacts=bool(args.globalImpacts),
        global_impacts_ok=True,
        has_external_postfit=(args.externalPostfit is not None),
        external_has_cov=bool(getattr(fitter, "external_cov_loaded", False)),
        no_fit=bool(args.noFit),
        prefit_only=bool(args.prefitOnly),
        no_hessian=bool(args.noHessian),
        no_edm=bool(args.noEDM),
        is_asimov=(dataset_kind == "asimov"),
    )
    plan = _vd.build_fit_dispatch_plan(dispatch_req)

    npar = fitter.npar
    npoi = fitter.npoi
    npou = fitter.npou
    nsyst = fitter.nsyst
    all_names = [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in fitter.parms]
    poi_names = all_names[:npoi]
    syst_names = all_names[npoi + npou :]

    prefit_x, _ = _reported_params_and_cov(
        fitter.x0.copy(),
        np.eye(npar, dtype=np.float64),
    )
    prefit_var = np.where(fitter.cw_np > 0.0, 1.0 / np.where(fitter.cw_np > 0.0, fitter.cw_np, 1.0), 0.0)
    if args.prefitUnconstrainedNuisanceUncertainty > 0.0:
        uncon = fitter.cw_np == 0.0
        prefit_var = np.where(uncon, float(args.prefitUnconstrainedNuisanceUncertainty) ** 2, prefit_var)

    # For Asimov datasets with MC-stat de-biasing, recentre the objective and switch covMode to fisher
    is_asimov_debiased = (dataset_kind == "asimov") and plan.debias_active
    if is_asimov_debiased:
        fitter.set_mcstat_asimov(True)

    lcurve_out: dict[str, Any] = {}
    try:
        if not args.prefitOnly:
            if args.lCurveScan:
                tau_values, l_curve_values = l_curve_scan_tau(fitter)
                k_t, s_t = _make_1d_integer_hist_spec(tau_values, "step", "tau")
                k_l, s_l = _make_1d_integer_hist_spec(l_curve_values, "step", "lcurve")
                lcurve_out[k_t] = s_t
                lcurve_out[k_l] = s_l
            if args.lCurveOptimize:
                best_tau, max_curvature = l_curve_optimize_tau(fitter)
                k_t, s_t = _make_1d_integer_hist_spec([best_tau], "best", "tau")
                k_l, s_l = _make_1d_integer_hist_spec([max_curvature], "best", "lcurve")
                lcurve_out[k_t] = s_t
                lcurve_out[k_l] = s_l

        if plan.run_minimize:
            method = args.minimizerMethod
            if method in ("tf-trust-exact", "tf-trust-ncg", "tf-trust-krylov"):
                method = method[3:]
            if not fitter.constraints and method == "trust-krylov" and npar <= 128:
                method = "trust-exact"
            maxiter = int(args.minimizerMaxiter) if args.minimizerMaxiter is not None else None
            fitter.minimize(
                method=method,
                maxiter=maxiter,
                mcstat_warm_start=(plan.restore_snapshot == _vd.SnapshotRestoreMode.NONE),
                no_hessian=bool(args.noHessian),
                no_edm=bool(args.noEDM),
            )
        elif plan.recompute_cov:
            # --noFit with snapshot (or no external cov): Verus plan mandates recomputing cov/EDM
            fitter.compute_postfit_covariances(cov_mode=plan.effective_cov_mode.value)
            fitter.status = 0

        nll_red = float(fitter.reduced_nll())
        nll_full = nll_red
        edm = float(getattr(fitter, "edmval", 0.0))
        status = int(getattr(fitter, "status", 0))
        cov_raw = np.asarray(
            getattr(fitter, "cov", np.zeros((npar, npar), dtype=np.float64)),
            dtype=np.float64,
        )
        covstatus = 3 if (status == 0 and np.all(np.isfinite(cov_raw)) and np.any(np.diag(cov_raw) > 0.0)) else 0

        params_rep, cov_rep = _reported_params_and_cov(
            fitter.x,
            cov_raw,
        )
        variances_rep = np.maximum(np.diag(cov_rep), 0.0)

        systgroups = [g.decode("utf-8") if isinstance(g, bytes) else str(g) for g in indata.systgroups]
        systgroupidxs = [list(map(int, idxs)) for idxs in indata.systgroupidxs]

        write_cov = (not bool(args.noHessian)) or bool(getattr(fitter, "external_cov_loaded", False))
        out: dict[str, Any] = {
            "param_names": all_names,
            "poi_names": poi_names,
            "syst_names": syst_names,
            "params": params_rep,
            "variances": variances_rep,
            "prefit_params": prefit_x,
            "prefit_variances": prefit_var,
            "cov": cov_rep if write_cov else None,
            "nllvalfull": nll_full,
            "nllvalreduced": nll_red,
            "edmval": edm,
            "status": status,
            "covstatus": covstatus,
        }
        min_rec = fitter.get_minimizer_record() if hasattr(fitter, "get_minimizer_record") else None
        if min_rec is not None:
            out["minimizer_result"] = min_rec
            out["minimizer_status"] = {
                k: min_rec[k]
                for k in (
                    "method",
                    "status",
                    "success",
                    "nit",
                    "nfev",
                    "message",
                    "optimality",
                    "barrier_parameter",
                    "constr_violation",
                    "multipliers",
                )
                if k in min_rec
            }

        if args.doImpacts or args.globalImpacts or args.gaussianGlobalImpacts:
            noi_indices = [npoi + npou + int(i) for i in indata.noiidxs if 0 <= int(i) < nsyst]
            target_indices = list(range(npoi)) + noi_indices
            target_names = [all_names[i] for i in target_indices]
            out["impact_target_names"] = target_names
            grp_labels = (
                list(fitter.traditional_impact_group_labels(has_mcstat_extra=bool(plan.debias_active and getattr(fitter, "mcstat_extra_var", None) is not None)))
                if hasattr(fitter, "traditional_impact_group_labels")
                else list(systgroups) + ["stat"] + (["binByBinStat"] if bool(fitter.bbstat.enabled) else [])
            )
            if args.doImpacts:
                trad_cov = (
                    getattr(fitter, "cov_curv", None)
                    if (plan.debias_active and getattr(fitter, "cov_curv", None) is not None)
                    else cov_rep
                )
                trad_bread = (
                    getattr(fitter, "bread", None)
                    if ((not plan.use_sandwich_cov) or plan.debias_active)
                    else None
                )
                trad_mcstat_extra = getattr(fitter, "mcstat_extra_var", None) if plan.debias_active else None
                frozen_arr = np.asarray(
                    getattr(fitter, "frozen_mask", np.zeros(npar, dtype=bool)),
                    dtype=bool,
                )
                stat_idx = [
                    i
                    for i in range(npar)
                    if (not bool(frozen_arr[i]))
                    and (i < npoi + npou or float(fitter.cw_np[i]) == 0.0)
                ]
                cov_stat: Optional[np.ndarray] = None
                cov_stat_no_bbb: Optional[np.ndarray] = None
                bb_enabled = bool(getattr(getattr(fitter, "bbstat", None), "enabled", False))
                if trad_bread is not None:
                    cov_stat = np.zeros((npar, npar), dtype=np.float64)
                    if stat_idx:
                        cov_stat[np.ix_(stat_idx, stat_idx)] = _invert_sym_block(
                            trad_bread[np.ix_(stat_idx, stat_idx)]
                        )
                    if bb_enabled and hasattr(fitter, "hess_stat_no_bbb"):
                        h_no_bbb = fitter.hess_stat_no_bbb(stat_idx)
                        cov_stat_no_bbb = np.zeros((npar, npar), dtype=np.float64)
                        if stat_idx and h_no_bbb is not None:
                            cov_stat_no_bbb[np.ix_(stat_idx, stat_idx)] = _invert_sym_block(h_no_bbb)
                imp_mat, _, grp_mat, grp_labels = _compute_traditional_impacts(
                    trad_cov,
                    target_indices=target_indices,
                    npoi=npoi,
                    npou=npou,
                    nsyst=nsyst,
                    systgroups=systgroups,
                    systgroupidxs=systgroupidxs,
                    constrained_mask=(fitter.cw_np > 0.0),
                    bread=trad_bread,
                    frozen_mask=frozen_arr,
                    cov_stat=cov_stat,
                    cov_stat_no_bbb=cov_stat_no_bbb,
                    bin_by_bin_stat=bb_enabled,
                    mcstat_extra_var=trad_mcstat_extra,
                )
                out["impacts"] = imp_mat
                out["impact_labels"] = all_names
                out["impacts_grouped"] = grp_mat
                out["impact_group_labels"] = grp_labels
            if args.globalImpacts:
                gi_err: Optional[Exception] = None
                gmat = None
                ggrp = None
                g_labels = list(grp_labels)
                try:
                    if not hasattr(fitter, "global_impacts_parms"):
                        raise RuntimeError("Fitter does not expose global_impacts_parms()")
                    gi_cov = getattr(fitter, "cov_curv", None) if (plan.debias_active or plan.use_sandwich_cov) else None
                    gi_extra = getattr(fitter, "mcstat_extra_var", None) if (plan.debias_active or plan.use_sandwich_cov) else None
                    gi = fitter.global_impacts_parms(cov=gi_cov, mcstat_extra_var=gi_extra)
                    if isinstance(gi, tuple) and len(gi) == 2:
                        gmat = np.asarray(gi[0], dtype=np.float64)
                        ggrp = np.asarray(gi[1], dtype=np.float64)
                        g_labels = (
                            list(fitter.global_impact_group_labels(has_mcstat_extra=(gi_extra is not None)))
                            if hasattr(fitter, "global_impact_group_labels")
                            else list(grp_labels)
                        )
                    elif isinstance(gi, dict) and gi.get("impacts") is not None:
                        gmat = np.asarray(gi["impacts"], dtype=np.float64)
                        ggrp = np.asarray(gi["grouped"], dtype=np.float64) if gi.get("grouped") is not None else None
                        g_labels = list(gi.get("group_names", grp_labels))
                    else:
                        raise RuntimeError(f"Unexpected return value from global_impacts_parms(): {type(gi)!r}")
                    if not np.all(np.isfinite(gmat)) or (ggrp is not None and not np.all(np.isfinite(ggrp))):
                        raise RuntimeError("Non-finite values produced by global_impacts_parms()")
                    gi_ok = True
                except Exception as exc:
                    gi_ok = False
                    gi_err = exc

                # Verus-verified zero-silent-fallback enforcement: NEVER fall back to traditional impacts!
                gi_plan = _vd.build_fit_dispatch_plan(
                    _vd.FitDispatchRequest(
                        cov_mode=dispatch_req.cov_mode,
                        debias_mode=dispatch_req.debias_mode,
                        debias_cov_mode=dispatch_req.debias_cov_mode,
                        has_folds=dispatch_req.has_folds,
                        has_mcstat_m=dispatch_req.has_mcstat_m,
                        want_global_impacts=True,
                        global_impacts_ok=gi_ok,
                        has_external_postfit=dispatch_req.has_external_postfit,
                        external_has_cov=dispatch_req.external_has_cov,
                        no_fit=dispatch_req.no_fit,
                        prefit_only=dispatch_req.prefit_only,
                        no_hessian=dispatch_req.no_hessian,
                        no_edm=dispatch_req.no_edm,
                        is_asimov=dispatch_req.is_asimov,
                    )
                )
                if gi_plan.abort_on_global_impacts_failure or gi_plan.global_impacts_outcome == _vd.GlobalImpactsOutcome.HARD_ERROR:
                    raise RuntimeError(
                        f"--globalImpacts failed (Verus dispatch forbids silent fallback to traditional impacts): {gi_err}"
                    ) from gi_err

                assert gmat is not None
                out["global_impacts"] = gmat
                out["global_impact_labels"] = all_names if gmat.shape[1] == len(all_names) else syst_names
                if ggrp is not None:
                    out["global_impacts_grouped"] = ggrp
                    out["global_impact_group_labels"] = g_labels
            if args.gaussianGlobalImpacts:
                gg_mat, gg_grp = fitter.gaussian_global_impacts_parms()
                out["gaussian_global_impacts"] = np.asarray(gg_mat, dtype=np.float64)
                out["gaussian_global_impact_labels"] = all_names
                out["gaussian_global_impacts_grouped"] = np.asarray(gg_grp, dtype=np.float64)
                out["gaussian_global_impact_group_labels"] = fitter.gaussian_global_impact_group_labels()

        if (not args.prefitOnly) and args.saveHists and mappings:
            _save_hists(
                args,
                mappings,
                fitter,
                mappings_out,
                prefit=False,
                profile=not bool(args.noPostfitProfileBB),
            )

        if mappings_out:
            out["mappings"] = mappings_out
        if lcurve_out:
            out.update(lcurve_out)

        if (not args.noChi2) and (not args.prefitOnly) and (not args.noFit) and (not fitter.constraints):
            out["chi2"] = float(2.0 * nll_red)
            out["ndf"] = int(fitter.ndfsat)
            if args.mapping or args.saveHists:
                try:
                    c_res = fitter.chi2_mapping_response()
                    out["chi2"] = float(c_res["chi2"])
                    out["ndf"] = int(c_res["ndf"])
                except Exception:
                    pass

        if args.significance is not None:
            targets = args.significance if len(args.significance) > 0 else poi_names
            sig_out = {}
            for t in targets:
                if t in fitter._parm_to_idx:
                    sig_out[t] = fitter.significance(t)
            out["significance"] = sig_out

        if args.scan is not None:
            targets = args.scan if len(args.scan) > 0 else poi_names
            scans_out = {}
            for t in targets:
                if t in fitter._parm_to_idx:
                    grid, d2nll, edms = fitter.nll_scan(
                        t, n_points=int(args.scanPoints), scan_range=float(args.scanRange)
                    )
                    scans_out[t] = {"grid": grid, "delta_2nll": d2nll, "edms": edms}
            out["scans"] = scans_out

        return out
    finally:
        if is_asimov_debiased:
            fitter.set_mcstat_asimov(False)


def _configure_logging(verbose: int) -> None:
    """Configure buffered logging for rabbit loggers while silencing JAX internal DEBUG spam."""
    level = {0: logging.CRITICAL, 1: logging.ERROR, 2: logging.WARNING, 3: logging.INFO, 4: logging.DEBUG}[
        int(verbose)
    ]
    fmt = logging.Formatter("%(levelname)s [rabbit_fit] %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    # Buffer DEBUG/INFO log records in memory (flushed on WARNING+ or capacity or at exit)
    # so writing verbose logs to networked filesystems (e.g. Ceph) never stalls execution.
    mem_handler = logging.handlers.MemoryHandler(
        capacity=256,
        flushLevel=logging.WARNING,
        target=stream_handler,
        flushOnClose=True,
    )

    def _safe_flush() -> None:
        try:
            st = getattr(stream_handler, "stream", None)
            if st is not None and not getattr(st, "closed", False):
                mem_handler.flush()
            else:
                mem_handler.buffer.clear()
        except Exception:
            pass

    atexit.register(_safe_flush)

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    root.addHandler(mem_handler)

    for noisy in ("jax", "jax._src", "jaxlib", "absl", "h5py", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    for name in ("rabbit", "rabbit_fit", "rabbit_jax"):
        lg = logging.getLogger(name)
        lg.setLevel(level)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    _validate_supported_options(args, parser)
    _configure_logging(int(args.verbose))

    t0 = time.perf_counter()
    out_file = _resolve_outpath(args.outpath, args.outname, args.postfix)
    if args.snapshotFile is None and float(getattr(args, "snapshotInterval", 0.0) or 0.0) > 0.0:
        args.snapshotFile = str(out_file.with_name(f"{out_file.stem}_snapshot.hdf5"))

    indata = rinputdata.FitInputData(args.filename, pseudodata=args.pseudoData)

    if args.expectSignal and not args.allowNegativeParam:
        for pname, val_s in args.expectSignal:
            if float(val_s) < 0.0:
                raise ValueError(
                    f"--expectSignal {pname} {val_s} requires --allowNegativeParam when value < 0"
                )

    if args.paramModel:
        pm_kwargs: dict[str, Any] = {"allowNegativeParam": args.allowNegativeParam}
        if len(args.paramModel) == 1 and args.expectSignal:
            pm_kwargs["expectSignal"] = args.expectSignal
        pm = rpm_helpers.load_models(args.paramModel, indata, **pm_kwargs)
    else:
        pm = rpm_helpers.load_model(
            "Mu",
            indata,
            expectSignal=args.expectSignal,
            allowNegativeParam=args.allowNegativeParam,
        )

    cons = rcons_helpers.load_constraints(args.constraints, indata) if args.constraints else None

    # Validate & instantiate mappings (default to BaseMapping if --saveHists with no -m)
    mapping_specs = list(args.mapping)
    if len(mapping_specs) == 0 and args.saveHists:
        mapping_specs = [["BaseMapping"]]
    mappings = rm_helpers.load_mappings(mapping_specs, indata)
    if args.compositeMapping and len(mappings) > 0:
        mappings = [rm_mapping.CompositeMapping(mappings)]

    # Validate & instantiate regularizers (-r/--regularization)
    regularizers = (
        rreg_helpers.load_regularizers(args.regularization, indata)
        if args.regularization
        else []
    )
    if (args.lCurveScan or args.lCurveOptimize) and len(regularizers) == 0:
        raise ValueError(
            "--lCurveScan and --lCurveOptimize require at least one regularizer (-r/--regularization)."
        )
    if args.computeVariations and args.noHessian:
        raise RuntimeError(
            "--computeVariations requires the parameter covariance matrix and is incompatible with --noHessian."
        )
    if (args.globalImpacts or args.gaussianGlobalImpacts) and args.noHessian:
        raise RuntimeError(
            "--globalImpacts / --gaussianGlobalImpacts require the parameter covariance matrix and are incompatible with --noHessian."
        )

    # Match upstream jitCompile semantics: "auto"/"on" => True, "off" => False
    args.jitCompile = args.jitCompile != "off" and not bool(args.eager)
    if args.minimizerMethod == "trust-constr":
        if args.minimizerGtol is None:
            args.minimizerGtol = 1e-12
        if args.minimizerXtol is None:
            args.minimizerXtol = 1e-12
        if args.minimizerBarrierTol is None:
            args.minimizerBarrierTol = 1e-12

    # Determine blinding: upstream blinds data unless --unblind .* or Asimov-only
    do_blinding = not (len(args.unblind) == 1 and args.unblind[0] == ".*")

    fitter = rfitter.make_fitter(
        indata,
        pm,
        args,
        do_blinding=do_blinding,
        constraints=cons,
        regularizers=regularizers,
    )
    fitter.tau = float(args.regularizationStrength)

    results_by_key: dict[str, dict[str, Any]] = {}
    data_obs = np.asarray(indata.data_obs, dtype=np.float64)
    data_var = None if indata.data_var is None else np.asarray(indata.data_var, dtype=np.float64)

    if args.pseudoData is not None and indata.pseudodata_obs is not None:
        pd_obs_all = np.asarray(indata.pseudodata_obs, dtype=np.float64)
        pd_var_all = None if indata.pseudodata_var is None else np.asarray(indata.pseudodata_var, dtype=np.float64)
        for idx, pd_name in enumerate(indata.pseudodatanames):
            obs_i = pd_obs_all[:, idx] if pd_obs_all.ndim >= 2 else pd_obs_all
            var_i = (
                (pd_var_all[:, idx] if pd_var_all.ndim >= 2 else pd_var_all)
                if pd_var_all is not None
                else None
            )
            results_by_key[f"results_{pd_name}"] = _run_single_jax_dataset(
                fitter,
                indata,
                args,
                dataset_kind="pseudodata",
                nobs=obs_i,
                varnobs=var_i,
                do_blinding=False,
                mappings=mappings,
            )
    else:
        for tval in args.toys:
            if tval == 0:
                results_by_key["results"] = _run_single_jax_dataset(
                    fitter,
                    indata,
                    args,
                    dataset_kind="data",
                    nobs=data_obs,
                    varnobs=data_var,
                    do_blinding=do_blinding,
                    mappings=mappings,
                )
            elif tval == -1:
                results_by_key["results_asimov"] = _run_single_jax_dataset(
                    fitter,
                    indata,
                    args,
                    dataset_kind="asimov",
                    nobs=data_obs,
                    varnobs=data_var,
                    do_blinding=do_blinding,
                    mappings=mappings,
                )
            elif tval > 0:
                rng = np.random.default_rng(int(args.seed))
                for ti in range(tval):
                    fitter.defaultassign()
                    fitter.set_nobs(data_obs, data_var)
                    fitter.toyassign(
                        rng,
                        randomize_parameters=bool(args.toysRandomizeParameters),
                        bayesian=(args.toysSystRandomize == "bayesian"),
                    )
                    results_by_key[f"results_toy_{ti}"] = _run_single_jax_dataset(
                        fitter,
                        indata,
                        args,
                        dataset_kind="toy",
                        nobs=fitter.nobs_np.copy(),
                        varnobs=fitter.varnobs_np,
                        do_blinding=False,
                        mappings=mappings,
                    )

    all_names = [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in fitter.parms]
    poi_names = all_names[: fitter.npoi]
    syst_names = all_names[fitter.npoi + fitter.npou :]
    noi_names = [
        indata.systs[int(i)].decode("utf-8") if isinstance(indata.systs[int(i)], bytes) else str(indata.systs[int(i)])
        for i in indata.noiidxs
    ]
    meta = {
        "engine": "rabbit_verus_jax",
        "meta_info": riotools.make_meta_info_dict(args=args, argv=argv, repo_root=_REPO_ROOT),
        "meta_info_input": dict(getattr(indata, "metadata", {}) or {}),
        "pois": poi_names,
        "signals": poi_names,
        "nois": noi_names,
        "procs": [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in indata.procs],
        "systs": syst_names,
        "systgroups": [g.decode("utf-8") if isinstance(g, bytes) else str(g) for g in indata.systgroups],
        "input_file": str(args.filename),
        "args": {k: str(v) for k, v in vars(args).items()},
    }

    info = riotools.write_fitresults_hdf5(out_file, results_by_key, meta)
    dt = time.perf_counter() - t0
    logger.info(
        f"Wrote {out_file} ({info['format']}, keys={list(results_by_key.keys())}) "
        f"in {dt:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
