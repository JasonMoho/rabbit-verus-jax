#!/usr/bin/env python3
"""Drop-in replacement for upstream `WMass/rabbit/bin/rabbit_fit.py` (ZERO TensorFlow).

Accepts upstream `rabbit_fit.py` CLI flags verbatim, executes on FP64 JAX
using core likelihood/morphing/Barlow-Beeston/constraint/impact kernels
generated from a Verus-verified IR (`verus/` -> `rabbit_jax/_verified_kernels.py`),
and writes upstream-compatible `fitresults*.hdf5` files.
"""

from __future__ import annotations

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
from rabbit.param_models import helpers as rpm_helpers  # noqa: E402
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
) -> tuple[Optional[np.ndarray], list[str], Optional[np.ndarray], list[str]]:
    """Compute traditional per-parameter impacts (ntargets, npar) and grouped impacts (ntargets, ngroups+2)."""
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
    if not grp_names and nsyst > 0:
        grp_names = ["all_systematics"]
        grp_idxs = [list(range(syst_off, syst_off + nsyst))]
    # Match upstream WMass/rabbit grouped impacts (`read_impacts_poi(..., add_total=False)`):
    # include both "stat" and "Total" columns in impacts_grouped.
    all_grp_names = list(grp_names) + ["stat", "Total"]
    grp_mat = np.zeros((nt, len(all_grp_names)), dtype=np.float64)
    import jax
    import jax.numpy as jnp
    import scipy.linalg as _sl

    use_gpu_solve = any(d.platform == "gpu" for d in jax.devices())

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
        if not mem:
            continue
        try:
            val_sq = _fast_quad_solve(mem)
            grp_mat[:, gi] = np.sqrt(np.maximum(val_sq, 0.0))
        except Exception:
            loc = [m for m in mem if 0 <= m < npar]
            if imp_mat is not None and loc:
                grp_mat[:, gi] = np.linalg.norm(imp_mat[:, loc], axis=1)

    # Stat remainder (exact Schur complement on bread = cov^-1 when available, else GPU Cholesky)
    if constrained_mask is not None:
        all_s = [i for i in range(syst_off, syst_off + nsyst) if bool(constrained_mask[i])]
    else:
        all_s = [i for i in range(syst_off, syst_off + nsyst) if i not in set(t_idx)]
    tot_v = np.maximum(np.diag(cov)[t_idx], 0.0)
    grp_mat[:, -1] = np.sqrt(tot_v)

    stat_v: Optional[np.ndarray] = None
    all_s_set = set(all_s)
    if bread is not None and all_s and all(t not in all_s_set for t in t_idx):
        active_mask = (
            ~np.asarray(frozen_mask, dtype=bool)
            if frozen_mask is not None
            else (np.diag(cov) > 0.0)
        )
        u_idx = [i for i in range(npar) if bool(active_mask[i]) and (i not in all_s_set)]
        s_active = [i for i in all_s if bool(active_mask[i])]
        if u_idx and len(u_idx) < len(s_active) and all(t in u_idx for t in t_idx):
            u_pos = {idx: pos for pos, idx in enumerate(u_idx)}
            t_in_u = [u_pos[t] for t in t_idx]
            h_uu = bread[np.ix_(u_idx, u_idx)]
            h_uu = 0.5 * (h_uu + h_uu.T)
            rhs = np.zeros((len(u_idx), nt), dtype=np.float64)
            for col_i, row_u in enumerate(t_in_u):
                rhs[row_u, col_i] = 1.0
            try:
                if use_gpu_solve and len(u_idx) >= 512:
                    c_u, lo_u = jax.scipy.linalg.cho_factor(jnp.asarray(h_uu, dtype=jnp.float64), lower=True)
                    sol_u = np.asarray(
                        jax.scipy.linalg.cho_solve((c_u, lo_u), jnp.asarray(rhs, dtype=jnp.float64)),
                        dtype=np.float64,
                    )
                else:
                    c_fac = _sl.cho_factor(h_uu, lower=True, check_finite=False)
                    sol_u = _sl.cho_solve(c_fac, rhs, check_finite=False)
                cand = np.array([sol_u[row_u, col_i] for col_i, row_u in enumerate(t_in_u)], dtype=np.float64)
                if np.all(np.isfinite(cand)):
                    stat_v = np.maximum(cand, 0.0)
            except Exception:
                stat_v = None

    if stat_v is None:
        syst_v = np.zeros(nt, dtype=np.float64)
        if all_s:
            try:
                syst_v = _fast_quad_solve(all_s)
            except Exception:
                if imp_mat is not None:
                    syst_v = np.sum(imp_mat[:, all_s] ** 2, axis=1)
        stat_v = np.maximum(tot_v - syst_v, 0.0)
    grp_mat[:, -2] = np.sqrt(stat_v)

    return imp_mat, [], grp_mat, all_grp_names


def _run_single_jax_dataset(
    fitter: Any,
    indata: Any,
    args: Any,
    *,
    dataset_kind: str,
    nobs: np.ndarray,
    varnobs: Optional[np.ndarray],
    do_blinding: bool,
) -> dict[str, Any]:
    fitter.defaultassign()
    # Apply --expectSignal if requested (sets initial POI values before Asimov/fit)
    if args.expectSignal:
        for pname, val_s in args.expectSignal:
            val = float(val_s)
            if pname in fitter._parm_to_idx:
                idx = fitter._parm_to_idx[pname]
                if idx < fitter.npoi and not fitter.allowNegativeParam:
                    fitter.x[idx] = np.sqrt(max(val, 0.0))
                else:
                    fitter.x[idx] = val
    # Apply --setConstraintMinimum
    if args.setConstraintMinimum:
        for pname, val_s in args.setConstraintMinimum:
            if pname in fitter._parm_to_idx:
                fitter.x0[fitter._parm_to_idx[pname]] = float(val_s)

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

    # Disarm blinding on Asimov / pseudodata unless user explicitly forced blindingFrame
    if do_blinding and dataset_kind == "asimov" and args.blindingFrame == "auto":
        fitter.blinding.arm(False)
    elif do_blinding:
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

    try:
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

        if args.doImpacts or args.globalImpacts:
            noi_indices = [npoi + npou + int(i) for i in indata.noiidxs if 0 <= int(i) < nsyst]
            target_indices = list(range(npoi)) + noi_indices
            target_names = [all_names[i] for i in target_indices]
            out["impact_target_names"] = target_names
            trad_bread = getattr(fitter, "bread", None) if (not plan.use_sandwich_cov) else None
            imp_mat, _, grp_mat, grp_labels = _compute_traditional_impacts(
                cov_rep,
                target_indices=target_indices,
                npoi=npoi,
                npou=npou,
                nsyst=nsyst,
                systgroups=systgroups,
                systgroupidxs=systgroupidxs,
                constrained_mask=(fitter.cw_np > 0.0),
                bread=trad_bread,
                frozen_mask=getattr(fitter, "frozen_mask", None),
            )
            if args.doImpacts:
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
    args = make_parser().parse_args(argv)
    _configure_logging(int(args.verbose))

    t0 = time.perf_counter()
    out_file = _resolve_outpath(args.outpath, args.outname, args.postfix)
    if args.snapshotFile is None and float(getattr(args, "snapshotInterval", 0.0) or 0.0) > 0.0:
        args.snapshotFile = str(out_file.with_name(f"{out_file.stem}_snapshot.hdf5"))

    indata = rinputdata.FitInputData(args.filename, pseudodata=args.pseudoData)

    if args.paramModel:
        pm = rpm_helpers.load_models(args.paramModel, indata, allowNegativeParam=args.allowNegativeParam)
    else:
        pm = rpm_helpers.load_model("Mu", indata, allowNegativeParam=args.allowNegativeParam)

    cons = rcons_helpers.load_constraints(args.constraints, indata) if args.constraints else None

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
    )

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
