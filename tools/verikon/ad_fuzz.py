#!/usr/bin/env python3
"""Automatic IR corner-case & autodiff-NaN fuzzer for Verus-emitted JAX kernels.

Loads all Verus-verified kernels from `_verified_kernels.py` (173 in SCETlib, 27 in Rabbit)
and probes BOTH forward values and 1st-order JAX autodiff gradients (`jax.grad`) at:
  1. Interior physical nominal points, and
  2. Known AD/branch singularity corners (lam_inf=0, bT=0, Y=0, nobs=0, nobs==nexp,
     theta=0, small positive limits, large scale limits).

Usage:
  python3 tools/ir_ad_fuzzer.py engine/scetlib_verus_jax engine/fit
  python3 tools/ir_ad_fuzzer.py --json engine/scetlib_verus_jax engine/fit
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Realistic domain-aware argument builders (scalars & Rabbit tensors)
# ---------------------------------------------------------------------------

def _is_int_param(name: str) -> bool:
    low = name.lower()
    if low in ("nb", "nproc", "nnz_norm", "nbinsfull", "n", "k", "order", "nf", "n_bins", "n_proc"):
        return True
    if low.endswith(("_rows", "_cols", "_idx", "_flag", "_id", "_order", "_kind")):
        return True
    return False


def _make_rabbit_args(fn_name: str, params: Sequence[str], mode: str = "nominal") -> Tuple[List[Any], List[int]]:
    """Build valid shaped float64/int32 JAX arguments for all 27 Rabbit kernels."""
    nb = 4
    nbinsfull = 6
    nproc = 3
    nsyst = 2
    nnz_norm = 4
    theta_val = 0.0 if mode == "zero_corner" else (5.0 if mode == "large_corner" else 0.35)
    nobs_val = 0.0 if mode == "zero_nobs" else (10.0 if mode == "exact_match" else 12.0)
    nexp_val = 1e-12 if mode == "tiny_nexp" else 10.0

    args: List[Any] = []
    diff_idx: List[int] = []

    for i, p in enumerate(params):
        if p == "nb":
            args.append(nb)
        elif p == "nbinsfull":
            args.append(nbinsfull)
        elif p == "nproc":
            args.append(nproc)
        elif p == "nnz_norm":
            args.append(nnz_norm)
        elif p == "theta":
            args.append(jnp.full((nsyst,), theta_val, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "mta":
            args.append(jnp.full((2 * nsyst,), theta_val, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "norm_dense":
            args.append(jnp.full((nbinsfull, nproc), 2.5, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "logk_2d":
            args.append(jnp.full((nb * nproc, 2 * nsyst), 0.05, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "rnorm":
            args.append(jnp.full((nb, nproc), 1.0, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "norm_vals":
            args.append(jnp.full((nnz_norm,), 2.0, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "norm_rows":
            args.append(jnp.array([0, 1, 2, 3], dtype=jnp.int32))
        elif p == "norm_cols":
            args.append(jnp.array([0, 1, 2, 0], dtype=jnp.int32))
        elif p == "lk_vals":
            args.append(jnp.full((nnz_norm,), 0.05, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "lk_rows":
            args.append(jnp.array([0, 1, 2, 3], dtype=jnp.int32))
        elif p == "lk_cols":
            args.append(jnp.array([0, 1, 2, 3], dtype=jnp.int32))
        elif p == "nexp":
            args.append(jnp.full((nb,), nexp_val, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "nobs":
            args.append(jnp.full((nb,), nobs_val, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("varnobs", "var"):
            args.append(jnp.full((nb,), 14.0, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("nexp_nom", "nexp_tot", "sumw", "sumw2", "k", "k_val", "beta", "beta_val"):
            args.append(jnp.full((nb,), 10.0, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("a", "b", "c"):
            val = 1.0 if p == "a" else (-3.0 if p == "b" else 1.5)
            args.append(jnp.full((nb,), val, dtype=jnp.float64))
            diff_idx.append(i)
        elif "cov" in p or "inv" in p or "hess" in p:
            args.append(jnp.eye(nb, dtype=jnp.float64) * 2.0)
            diff_idx.append(i)
        elif "vec" in p or "diff" in p or "x0" in p or "grad" in p or "val" in p or "mean" in p or "sigma" in p or "constraint" in p:
            args.append(jnp.full((nb,), 0.5, dtype=jnp.float64))
            diff_idx.append(i)
        else:
            args.append(jnp.full((nb,), 1.25, dtype=jnp.float64))
            diff_idx.append(i)

    return args, diff_idx


_SCETLIB_NOMINAL: Dict[str, float] = {
    "bT": 0.5, "qT": 10.0, "qT_lo": 5.0, "qT_hi": 15.0, "Y": 0.4,
    "lam_inf": 0.6, "lam2": 0.35, "lam2_f": 0.35, "dlam2": 0.05, "lam4": 0.04, "lam6": 0.01,
    "softplus_s": 0.1, "s": 0.1, "quadratic": 0.25,
    "mu": 91.1876, "mu_min": 1.0, "mu0_start": 10.0, "mu0": 10.0, "Q": 91.1876, "Q0": 91.1876,
    "as_": 0.118, "as0": 0.118, "asB": 0.14, "alpha0": 0.118, "aem": 1.0 / 137.036, "s2": 0.2312,
    "mZ": 91.1876, "mW": 80.379, "mH": 125.0, "mt": 172.5, "mb": 4.75, "mc": 1.4,
    "GZ": 2.4952, "GW": 2.085, "nf": 5.0,
    "b0": 7.6667, "b1": 38.6667, "b2": 180.9, "b3": 1000.0, "b4": 4000.0,
    "G0": 5.3333, "G1": 36.84, "G2": 239.2, "G3": 1500.0, "G4": 9000.0,
    "g0": -8.0, "g1": -50.0, "g2": -300.0, "g3": -1500.0,
    "bmax": 1.5, "b_max": 1.5, "b0_bmax": 0.75, "eta": 0.2, "Kg": 0.15,
    "x": 0.5, "x0": 0.1, "x1": 0.25, "x2": 0.6, "x3": 0.9,
    "z1": 0.25, "z2": 0.6, "z3": 0.9,
    "lx": 0.4, "lx0": 0.2, "lx1": 0.8, "f0": 0.5, "f1": 0.7,
    "X": 0.7, "q2": 2.5,
    "t": 0.3, "u": 0.4, "z": 0.5, "w": 0.5, "r": 0.5,
    "nnlp_flag": 1.0,
}


def _make_scetlib_args(fn_name: str, params: Sequence[str], overrides: Optional[Dict[str, float]] = None) -> Tuple[List[Any], List[int]]:
    ov = overrides or {}
    args: List[Any] = []
    diff_idx: List[int] = []
    for i, p in enumerate(params):
        if p in ov:
            val = ov[p]
        elif p in _SCETLIB_NOMINAL:
            val = _SCETLIB_NOMINAL[p]
        elif p.endswith("_flag") or p.startswith("is_"):
            val = 1.0
        elif "lo" in p:
            val = 0.2
        elif "hi" in p:
            val = 0.8
        else:
            val = 0.45
        if p.endswith("_flag") or p == "order":
            args.append(jnp.asarray(val, dtype=jnp.float64))
        else:
            args.append(jnp.asarray(val, dtype=jnp.float64))
            diff_idx.append(i)
    return args, diff_idx


def _scalar_loss(out: Any) -> jnp.ndarray:
    if isinstance(out, (tuple, list)):
        return sum(jnp.sum(jnp.real(jnp.asarray(x))) for x in out)
    return jnp.sum(jnp.real(jnp.asarray(out)))


def _all_finite(out: Any) -> bool:
    if isinstance(out, (tuple, list)):
        return all(_all_finite(x) for x in out)
    arr = np.asarray(out)
    return bool(np.all(np.isfinite(arr)))


def _load_module(kpy: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(kpy))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_egm_tnp_args(fn_name: str, params: Sequence[str], mode: str = "nominal") -> Tuple[List[Any], List[int]]:
    """Build valid shaped float64/int arguments for all 44 EGM TnP kernels."""
    n_bins = 12
    n_cache = 16
    n_buf = 4
    n_total = n_cache + 2 * n_buf
    x_min = 60.0
    x_max = 120.0
    mean_v = 91.1876
    x_arr = jnp.linspace(62.5, 117.5, n_bins, dtype=jnp.float64)
    if mode == "x_eq_mean":
        x_arr = jnp.full((n_bins,), mean_v, dtype=jnp.float64)

    args: List[Any] = []
    diff_idx: List[int] = []
    non_diff_fns = {"fft_conv_grids"}

    for i, p in enumerate(params):
        if p == "n_bins":
            args.append(n_bins)
        elif p == "n_cache":
            args.append(n_cache)
        elif p == "n_buf":
            args.append(n_buf)
        elif p == "n_total":
            args.append(n_total)
        elif p in ("x", "m", "x_eval"):
            args.append(x_arr)
            if fn_name not in non_diff_fns:
                diff_idx.append(i)
        elif p in ("x_min", "xmin"):
            args.append(jnp.asarray(x_min, dtype=jnp.float64))
        elif p in ("x_max", "xmax"):
            args.append(jnp.asarray(x_max, dtype=jnp.float64))
        elif p in ("mean", "m0", "peak"):
            args.append(jnp.asarray(mean_v, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("width", "sigma", "sigma_2", "gamma", "beta"):
            v = 2.5 if p in ("width", "sigma", "sigma_2") else (0.08 if p == "beta" else 0.05)
            args.append(jnp.asarray(v, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("alpha", "alpha1", "alpha2"):
            v = 75.0 if "cms" in fn_name or "erfc_exp" in fn_name else 1.5
            args.append(jnp.asarray(v, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("n", "n1", "n2"):
            args.append(jnp.asarray(3.0, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "c":
            v = 0.0 if mode == "zero_corner" else -0.02
            args.append(jnp.asarray(v, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "x_ref":
            args.append(jnp.asarray(60.0, dtype=jnp.float64))
        elif p in ("c1", "c2", "c3", "c4"):
            args.append(jnp.asarray(0.05, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("b0", "b1", "b2", "b3", "b4"):
            args.append(jnp.asarray(0.5, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "bin_centers":
            args.append(jnp.linspace(62.5, 117.5, n_bins, dtype=jnp.float64))
        elif p == "bin_values":
            args.append(jnp.linspace(1.0, 2.0, n_bins, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("f_raw", "g_raw"):
            args.append(jnp.exp(-0.5 * ((jnp.linspace(-3.0, 3.0, n_total, dtype=jnp.float64)) ** 2)))
            diff_idx.append(i)
        elif p == "grid_x":
            args.append(jnp.linspace(x_min, x_max, n_cache, dtype=jnp.float64))
        elif p == "dx":
            args.append(jnp.asarray((x_max - x_min) / n_cache, dtype=jnp.float64))
        elif p in ("raw_vals", "p_sig", "p_bkg", "main_prob", "fsr_prob", "vals", "grid_vals", "w_grid"):
            args.append(jnp.full((n_bins,), 1.0 / n_bins, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "log_vals":
            args.append(jnp.full((n_bins,), -2.0, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("norm", "n_sig", "n_bkg", "n_p", "n_f"):
            args.append(jnp.asarray(50.0, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("e_p", "e_f"):
            args.append(jnp.asarray(5.0, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "frac":
            args.append(jnp.asarray(0.15, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("mu", "mu_tot", "mu_hat"):
            args.append(jnp.full((n_bins,), 10.0, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "y_obs":
            yv = 0.0 if mode == "zero_nobs" else (10.0 if mode == "exact_match" else 12.0)
            args.append(jnp.full((n_bins,), yv, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("err_obs", "weights", "sigmas", "means"):
            args.append(jnp.full((n_bins,), 2.0, dtype=jnp.float64))
            diff_idx.append(i)
        else:
            args.append(jnp.asarray(0.5, dtype=jnp.float64))
            diff_idx.append(i)
    return args, diff_idx


def _make_recoil_args(fn_name: str, params: Sequence[str], mode: str = "nominal") -> Tuple[List[Any], List[int]]:
    """Build valid shaped float64/int arguments for all 36 RecoilCalibration kernels."""
    n_k = 6
    n_q = 4
    n_c = 3
    n_s = 4
    xi_arr = jnp.linspace(-2.0, 2.0, n_k, dtype=jnp.float64)
    yi_arr = jnp.linspace(0.05, 0.95, n_k, dtype=jnp.float64)
    if mode == "flat_pchip":
        yi_arr = jnp.array([0.1, 0.3, 0.3, 0.6, 0.6, 0.9], dtype=jnp.float64)
    xq_arr = jnp.linspace(-1.5, 1.5, n_q, dtype=jnp.float64)
    non_diff_fns = {"bracket_indices", "legacy_left_bracket_indices", "prepare_nll_weights"}

    args: List[Any] = []
    diff_idx: List[int] = []
    for i, p in enumerate(params):
        if p == "xi":
            args.append(xi_arr)
        elif p == "yi":
            args.append(yi_arr)
            if fn_name not in non_diff_fns:
                diff_idx.append(i)
        elif p in ("x", "xq"):
            if fn_name == "pchip_eval_piece":
                args.append(jnp.asarray(0.5, dtype=jnp.float64))
            elif fn_name == "cubic_spline_eval_piece":
                args.append(jnp.asarray(0.5, dtype=jnp.float64))
            else:
                args.append(xq_arr)
            if fn_name not in non_diff_fns:
                diff_idx.append(i)
        elif p == "x_min_b":
            args.append(jnp.asarray(-1.5, dtype=jnp.float64))
        elif p == "z":
            args.append(jnp.zeros((n_k,), dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "h":
            args.append(jnp.diff(xi_arr))
        elif p in ("z0", "z1", "d_0", "d_1"):
            args.append(jnp.asarray(0.1, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("h0", "h_0"):
            args.append(jnp.asarray(1.0, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("x0", "xi_0"):
            args.append(jnp.asarray(0.0, dtype=jnp.float64))
        elif p in ("x1", "xi_1"):
            args.append(jnp.asarray(1.0, dtype=jnp.float64))
        elif p in ("y0", "yi_0"):
            args.append(jnp.asarray(0.2, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("y1", "yi_1"):
            v = 0.2 if mode == "flat_pchip" else 0.7
            args.append(jnp.asarray(v, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("x_b", "x_max_q", "x_min_q", "y_b", "yp_max", "yp_min", "y"):
            vals = {"x_b": 1.2, "x_max_q": 1.0, "x_min_q": -1.0, "y_b": 0.9, "yp_max": 0.2, "yp_min": 0.2, "y": 0.5}
            args.append(jnp.asarray(vals[p], dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("cdfvals", "cdf_sig", "bkg_c", "bkg_cdf"):
            if "chunk_nll" in fn_name:
                args.append(jnp.broadcast_to(jnp.linspace(0.0, 1.0, n_k, dtype=jnp.float64), (n_c, n_k)))
            else:
                args.append(jnp.linspace(0.0, 1.0, n_k, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("yvals", "yvariances", "yv"):
            v = 0.0 if (mode == "zero_y" and p in ("yvals", "yv")) else 10.0
            args.append(jnp.full((n_k - 1,), v, dtype=jnp.float64))
            if fn_name not in non_diff_fns:
                diff_idx.append(i)
        elif p in ("yv_c", "ss_c"):
            v = 0.0 if (mode == "zero_y" and p == "yv_c") else 10.0
            args.append(jnp.full((n_c, n_k - 1), v, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "isn_c":
            args.append(jnp.zeros((n_c, n_k - 1), dtype=jnp.bool_))
        elif p == "las_c":
            args.append(jnp.ones((n_c, n_k - 1), dtype=jnp.float64))
        elif p == "qt_mask_c":
            args.append(jnp.ones((n_c,), dtype=jnp.float64))
        elif p in ("fs_c", "fb_c"):
            v = 0.8 if p == "fs_c" else 0.2
            args.append(jnp.full((n_c, 1), v, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("qparms",):
            args.append(jnp.array([-1.0, 0.2, 0.2, 0.2, 0.2], dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("quants", "quants_up", "quants_dn"):
            args.append(jnp.linspace(-1.0, 1.0, n_k - 1, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "quant_errs":
            args.append(jnp.full((n_k - 1,), 0.05, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("qcdf", "q_up", "q_dn"):
            args.append(jnp.linspace(0.1, 0.9, n_k - 1, dtype=jnp.float64))
            diff_idx.append(i)
        elif p == "ntot":
            args.append(jnp.asarray(100.0, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("x_low", "ut_low", "ut_lo", "u_lo", "rec_min", "qmin"):
            args.append(jnp.asarray(-2.0, dtype=jnp.float64))
        elif p in ("x_high", "ut_high", "ut_hi", "u_hi", "rec_max", "qmax", "pt_max"):
            args.append(jnp.asarray(2.0, dtype=jnp.float64))
        elif p in ("pdf_val", "pdf_s", "pdf_t", "pdf_t_alt", "pdf_s_alt", "dpchip_du", "vn", "vp"):
            v = 0.0 if (mode == "zero_pdf" and p == "pdf_val") else 0.35
            args.append(jnp.asarray(v, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("ut", "ut_t"):
            args.append(jnp.asarray(0.25, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("g_src", "g_tgt"):
            args.append(jnp.full((n_q, n_s), 0.1, dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("v_src", "v_tgt"):
            args.append(jnp.eye(n_s, dtype=jnp.float64) * 0.05)
            diff_idx.append(i)
        elif p == "ones_nom":
            args.append(jnp.ones((2 * n_q, n_s), dtype=jnp.float64))
        elif p in ("weights",):
            args.append(jnp.array([0.4, 0.35, 0.25], dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("mus",):
            args.append(jnp.array([-0.5, 0.0, 0.5], dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("sigmas",):
            args.append(jnp.array([0.6, 1.0, 1.4], dtype=jnp.float64))
            diff_idx.append(i)
        elif p in ("f_sig", "f_bkg", "pt", "qT"):
            v = 0.8 if p == "f_sig" else (0.2 if p == "f_bkg" else 0.5)
            args.append(jnp.asarray(v, dtype=jnp.float64))
            diff_idx.append(i)
        else:
            args.append(jnp.asarray(0.5, dtype=jnp.float64))
            diff_idx.append(i)
    return args, diff_idx


def fuzz_kernels_file(kpy: Path) -> Dict[str, Any]:
    """Run nominal + AD-singularity corner fuzzing on every function in `_verified_kernels.py`."""
    s_path = str(kpy)
    is_rabbit = "rabbit" in s_path
    is_egm = "egm_tnp" in s_path or "tnp_jax" in s_path
    is_recoil = "recoil" in s_path
    tree = ast.parse(kpy.read_text(encoding="utf-8"))
    mod = _load_module(kpy, f"_vk_fuzz_{kpy.parent.name}")

    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    total = len(fn_nodes)
    nominal_val_ok = 0
    nominal_grad_ok = 0
    corner_checks = 0
    corner_grad_ok = 0
    failures: List[Dict[str, str]] = []

    for node in fn_nodes:
        fn = getattr(mod, node.name)
        params = [a.arg for a in node.args.args]

        # Build test scenarios: nominal + applicable singularity corners
        scenarios: List[Tuple[str, List[Any], List[int]]] = []
        if is_rabbit:
            scenarios.append(("nominal", *_make_rabbit_args(node.name, params, "nominal")))
            if "theta" in params or "mta" in params:
                scenarios.append(("theta=0", *_make_rabbit_args(node.name, params, "zero_corner")))
            if "nobs" in params:
                scenarios.append(("nobs=0", *_make_rabbit_args(node.name, params, "zero_nobs")))
                scenarios.append(("nobs==nexp", *_make_rabbit_args(node.name, params, "exact_match")))
            if "nexp" in params:
                scenarios.append(("nexp=1e-12", *_make_rabbit_args(node.name, params, "tiny_nexp")))
        elif is_egm:
            scenarios.append(("nominal", *_make_egm_tnp_args(node.name, params, "nominal")))
            if "x" in params and ("mean" in params or "peak" in params):
                scenarios.append(("x==mean", *_make_egm_tnp_args(node.name, params, "x_eq_mean")))
            if "c" in params:
                scenarios.append(("c=0", *_make_egm_tnp_args(node.name, params, "zero_corner")))
            if "y_obs" in params:
                scenarios.append(("y_obs=0", *_make_egm_tnp_args(node.name, params, "zero_nobs")))
                scenarios.append(("y_obs==mu", *_make_egm_tnp_args(node.name, params, "exact_match")))
        elif is_recoil:
            scenarios.append(("nominal", *_make_recoil_args(node.name, params, "nominal")))
            if "pchip" in node.name:
                scenarios.append(("flat_pchip", *_make_recoil_args(node.name, params, "flat_pchip")))
            if "pdf_val" in params:
                scenarios.append(("pdf_val=0", *_make_recoil_args(node.name, params, "zero_pdf")))
            if "yvals" in params or "yv_c" in params:
                scenarios.append(("y=0", *_make_recoil_args(node.name, params, "zero_y")))
        else:
            scenarios.append(("nominal", *_make_scetlib_args(node.name, params)))
            if "lam_inf" in params:
                scenarios.append(("lam_inf=0", *_make_scetlib_args(node.name, params, {"lam_inf": 0.0})))
            if "bT" in params and node.name.startswith("np_"):
                scenarios.append(("bT=0", *_make_scetlib_args(node.name, params, {"bT": 0.0})))
            if "Y" in params and node.name.startswith("np_"):
                scenarios.append(("Y=0", *_make_scetlib_args(node.name, params, {"Y": 0.0})))
            if "quadratic" in params and "softplus" in node.name:
                scenarios.append(("quadratic=0", *_make_scetlib_args(node.name, params, {"quadratic": 0.0})))
                scenarios.append(("quadratic=-5", *_make_scetlib_args(node.name, params, {"quadratic": -5.0})))

        for sc_name, args, diff_idx in scenarios:
            try:
                val = fn(*args)
                val_ok = _all_finite(val)
            except Exception as exc:
                val_ok = False
                failures.append({"kernel": node.name, "scenario": sc_name, "stage": "value", "error": str(exc)})
                continue

            if not val_ok:
                failures.append({"kernel": node.name, "scenario": sc_name, "stage": "value", "error": "non-finite value (NaN/Inf)"})
                continue

            if sc_name == "nominal":
                nominal_val_ok += 1
            else:
                corner_checks += 1

            # 1st-order autodiff gradient finiteness check
            grad_ok = True
            if diff_idx:
                try:
                    g_fn = jax.grad(lambda *a: _scalar_loss(fn(*a)), argnums=tuple(diff_idx))
                    grads = g_fn(*args)
                    grad_ok = _all_finite(grads)
                except Exception as exc:
                    grad_ok = False
                    failures.append({"kernel": node.name, "scenario": sc_name, "stage": "grad", "error": str(exc)})
                    continue

            if not grad_ok:
                failures.append({"kernel": node.name, "scenario": sc_name, "stage": "grad", "error": "non-finite gradient (NaN/Inf)"})
            else:
                if sc_name == "nominal":
                    nominal_grad_ok += 1
                else:
                    corner_grad_ok += 1

    return {
        "kernels_file": str(kpy),
        "total_kernels": total,
        "nominal_val_pass": nominal_val_ok,
        "nominal_grad_pass": nominal_grad_ok,
        "corner_checks": corner_checks,
        "corner_grad_pass": corner_grad_ok,
        "failures": failures,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Automatic IR corner-case & autodiff-NaN fuzzer.")
    ap.add_argument("repos", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    reports: List[Dict[str, Any]] = []
    any_fail = False
    for repo in args.repos:
        kfiles = sorted(
            p for p in repo.resolve().rglob("_verified_kernels.py")
            if "target" not in p.parts and "build" not in p.parts
        )
        for kpy in kfiles:
            rep = fuzz_kernels_file(kpy)
            reports.append(rep)
            if rep["failures"]:
                any_fail = True

    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for rep in reports:
            print(f"=== IR AD-NaN Fuzzer: {Path(rep['kernels_file']).parent.name} ===")
            print(f"  Nominal value pass:  {rep['nominal_val_pass']}/{rep['total_kernels']}")
            print(f"  Nominal grad pass:   {rep['nominal_grad_pass']}/{rep['total_kernels']}")
            print(f"  Corner AD pass:      {rep['corner_grad_pass']}/{rep['corner_checks']}")
            if rep["failures"]:
                print(f"  Failures ({len(rep['failures'])}):")
                for fl in rep["failures"][:15]:
                    print(f"    - {fl['kernel']} [{fl['scenario']}] ({fl['stage']}): {fl['error']}")
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
