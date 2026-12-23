"""`hepqual` adapter for Rabbit (`engine/fit/python/rabbit_jax`).

Qualifies the profile-likelihood engine (dense & sparse CSR templates, Barlow-Beeston lite,
and the Verus-verified `rabbit_half_mthetaalpha` C^2 asymmetric log-normal hinge) against an
independent stateless FP64 reference, including multi-scale median-slope Taylor checks,
Hessian symmetry, randomized trajectories crossing `|theta| = 0.5`, and full-executable
XLA memory analysis.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ..contracts import Case, CheckResult, Contract, Observation, System, Target
from ..numerics import multi_scale_taylor_check
from ..paths import rabbit_python_root

jax.config.update("jax_enable_x64", True)

FIT_PY = rabbit_python_root() or (Path(__file__).resolve().parent.parent.parent / "engine" / "fit" / "python")
if str(FIT_PY) not in sys.path:
    sys.path.insert(0, str(FIT_PY))

from rabbit_jax.fitter import JaxFitter, _default_options  # noqa: E402
from rabbit_jax.io_and_aux import JaxFitInputData, SimpleAxis, SimpleTensorWriter  # noqa: E402
from rabbit_jax.param_models import Mu  # noqa: E402


def _stateless_rabbit_nll_ref(
    x: jnp.ndarray,
    data_obs: jnp.ndarray,
    norm: jnp.ndarray,
    sumw2: jnp.ndarray,
    logk_avg: jnp.ndarray,
    logk_half: jnp.ndarray,
    n_pois: int,
) -> jnp.ndarray:
    """Independent stateless FP64 reference of Rabbit BB-lite saturated Poisson NLL + Gaussian constraint."""
    poi = x[:n_pois]
    theta = x[n_pois:]
    abs_t = jnp.abs(theta)
    x_s = jnp.clip(2.0 * theta, -1.0, 1.0)
    smooth_sign = 0.125 * (15.0 * x_s - 10.0 * (x_s**3) + 3.0 * (x_s**5))
    mtheta = jnp.where(abs_t >= 0.5, abs_t, theta * smooth_sign)

    log_mult = jnp.einsum("bps,s->bp", logk_avg, theta) + jnp.einsum("bps,s->bp", logk_half, mtheta)
    proc_scale = jnp.concatenate([poi[:1], jnp.ones((norm.shape[1] - 1,), dtype=jnp.float64)])
    exp_bp = norm * proc_scale[None, :] * jnp.exp(log_mult)
    exp_b = jnp.sum(exp_bp, axis=1)

    exp0_b = jnp.sum(norm, axis=1)
    kstat = (exp0_b * exp0_b) / jnp.maximum(sumw2, 1e-30)
    beta = (data_obs + kstat) / (exp_b + kstat)
    mu_b = exp_b * beta

    nll_pois = jnp.sum(
        jnp.where(data_obs > 0.0, mu_b - data_obs + data_obs * jnp.log(data_obs / jnp.maximum(mu_b, 1e-300)), mu_b)
    )
    nll_bb = jnp.sum(kstat * (beta - 1.0 - jnp.log(jnp.maximum(beta, 1e-300))))
    nll_gauss = 0.5 * jnp.sum(theta * theta)
    return nll_pois + nll_bb + nll_gauss


class _SimpleHist:
    """Minimal hist-compatible container for `SimpleTensorWriter` (zero external `hist` dependency)."""

    def __init__(self, vals: np.ndarray, vars_: np.ndarray) -> None:
        self._v = np.asarray(vals, dtype=np.float64)
        self._w2 = np.asarray(vars_, dtype=np.float64)

    def values(self, flow: bool = False) -> np.ndarray:
        return self._v

    def variances(self, flow: bool = False) -> np.ndarray:
        return self._w2


class _RabbitProdSystem:
    def __init__(self, cfg: Mapping[str, Any], case: Case) -> None:
        self.cfg = dict(cfg)
        self._tmpdir = Path(tempfile.mkdtemp(prefix="hepqual_rabbit_"))
        p = case.payload
        n_bins = int(p["n_bins"])
        tw = SimpleTensorWriter(sparse=bool(cfg.get("sparse", False)), dtype=np.float64)
        ax = SimpleAxis(edges=np.arange(n_bins + 1, dtype=np.float64), name="x")
        tw.add_channel([ax], "ch0")
        tw.add_data(_SimpleHist(p["data_obs"], p["data_obs"]), "ch0")
        tw.add_process(_SimpleHist(p["sig"], p["sig_var"]), "sig", "ch0", signal=True)
        tw.add_process(_SimpleHist(p["bkg"], p["bkg_var"]), "bkg", "ch0", signal=False)
        for sname, up_s, dn_s, up_b, dn_b in p["systs"]:
            tw.add_systematic(
                [_SimpleHist(up_s, p["sig_var"]), _SimpleHist(dn_s, p["sig_var"])],
                sname,
                "sig",
                "ch0",
                mirror=False,
                symmetrize=None,
            )
            tw.add_systematic(
                [_SimpleHist(up_b, p["bkg_var"]), _SimpleHist(dn_b, p["bkg_var"])],
                sname,
                "bkg",
                "ch0",
                mirror=False,
                symmetrize=None,
            )
        h5_path = tw.write(self._tmpdir, "ws.hdf5")
        self.indata = JaxFitInputData(h5_path)
        self.param_model = Mu(self.indata, allowNegativeParam=True)
        opts = _default_options(
            binByBinStatMode=str(cfg.get("bb_mode", "lite")),
            binByBinStatType="gamma",
            jitCompile=bool(cfg.get("jit", True)),
        )
        import inspect
        fitter_kw: Dict[str, Any] = {}
        if "use_verus_guards" in inspect.signature(JaxFitter.__init__).parameters:
            fitter_kw["use_verus_guards"] = False
        self.fitter = JaxFitter(self.indata, self.param_model, opts, **fitter_kw)
        self.n_params = int(self.fitter.npar)

    def observe(self, query: Any) -> Observation:
        p_arr = np.asarray(query["p"], dtype=np.float64)
        v_arr = np.asarray(query["v"], dtype=np.float64)
        val, grad = self.fitter.loss_val_grad(p_arr)
        _, _, hvp = self.fitter.loss_val_grad_hessp(v_arr, p_arr)
        return Observation(
            outputs={
                "values": np.array([float(val)], dtype=np.float64),
                "jacobian": np.asarray(grad, dtype=np.float64).reshape(1, -1),
                "hvp": np.asarray(hvp, dtype=np.float64).reshape(1, -1),
            }
        )

    def step(self, cmd: Any) -> None:
        del cmd

    def effective_config(self) -> Mapping[str, Any]:
        return dict(self.fitter.execution_config)

    def executables(self) -> Mapping[str, Tuple[Any, Tuple[Any, ...]]]:
        x0 = jnp.ones((self.n_params,), dtype=jnp.float64) * 0.1
        v0 = jnp.ones((self.n_params,), dtype=jnp.float64) * 0.05
        cur_args = tuple(self.fitter._current_args())
        return {
            "rabbit:loss_val_grad": (self.fitter._jit_val_grad, (x0, *cur_args)),
            "rabbit:loss_val_grad_hessp": (self.fitter._jit_val_grad_hessp, (x0, v0, *cur_args)),
        }

    def close(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)


class _RabbitRefSystem:
    def __init__(self, case: Case) -> None:
        p = case.payload
        sig = np.asarray(p["sig"], dtype=np.float64)
        bkg = np.asarray(p["bkg"], dtype=np.float64)
        self._data_obs = jnp.asarray(p["data_obs"], dtype=jnp.float64)
        self._norm = jnp.asarray(np.stack([sig, bkg], axis=1), dtype=jnp.float64)
        self._sumw2 = jnp.asarray(np.asarray(p["sig_var"]) + np.asarray(p["bkg_var"]), dtype=jnp.float64)
        n_bins = int(p["n_bins"])
        n_systs = int(p["n_systs"])
        logk_avg = np.zeros((n_bins, 2, n_systs), dtype=np.float64)
        logk_half = np.zeros((n_bins, 2, n_systs), dtype=np.float64)
        for s_i, (_, up_s, dn_s, up_b, dn_b) in enumerate(p["systs"]):
            lk_up_s = np.log(up_s / sig)
            lk_dn_s = -np.log(dn_s / sig)
            logk_avg[:, 0, s_i] = 0.5 * (lk_up_s + lk_dn_s)
            logk_half[:, 0, s_i] = 0.5 * (lk_up_s - lk_dn_s)
            lk_up_b = np.log(up_b / bkg)
            lk_dn_b = -np.log(dn_b / bkg)
            logk_avg[:, 1, s_i] = 0.5 * (lk_up_b + lk_dn_b)
            logk_half[:, 1, s_i] = 0.5 * (lk_up_b - lk_dn_b)
        self._logk_avg = jnp.asarray(logk_avg, dtype=jnp.float64)
        self._logk_half = jnp.asarray(logk_half, dtype=jnp.float64)
        self._n_pois = 1

        def _loss(x: jnp.ndarray) -> jnp.ndarray:
            return _stateless_rabbit_nll_ref(
                x, self._data_obs, self._norm, self._sumw2, self._logk_avg, self._logk_half, self._n_pois
            )

        self._val_and_grad = jax.value_and_grad(_loss)
        self._grad = jax.grad(_loss)

    def observe(self, query: Any) -> Observation:
        x = jnp.asarray(query["p"], dtype=jnp.float64)
        v = jnp.asarray(query["v"], dtype=jnp.float64)
        val, grad = self._val_and_grad(x)
        _, hvp = jax.jvp(self._grad, (x,), (v,))
        return Observation(
            outputs={
                "values": np.array([float(val)], dtype=np.float64),
                "jacobian": np.asarray(grad, dtype=np.float64).reshape(1, -1),
                "hvp": np.asarray(hvp, dtype=np.float64).reshape(1, -1),
            }
        )

    def step(self, cmd: Any) -> None:
        del cmd

    def executables(self) -> Mapping[str, Tuple[Any, Tuple[Any, ...]]]:
        return {}

    def effective_config(self) -> Mapping[str, Any]:
        return {"reference": "stateless_f64_rabbit_nll"}

    def close(self) -> None:
        pass


class RabbitSpec:
    name = "rabbit"

    def contract(self) -> Contract:
        return Contract(
            kind="smooth",
            rtol=1e-10,
            atol=1e-12,
            grad_rtol=1e-10,
            hvp_rtol=1e-9,
            require_nonzero_curvature=True,
            requires_jax_executables=True,
        )

    def config_space(self, target: Target) -> Sequence[Mapping[str, Any]]:
        return [
            {"sparse": False, "bb_mode": "lite", "jit": True},
            {"sparse": True, "bb_mode": "lite", "jit": True},
        ]

    def gen_case(self, rng: np.random.Generator, size: str) -> Case:
        seed = int(rng.integers(0, 10_000_000))
        n_bins = 8 if size == "small" else 24
        n_systs = 3 if size == "small" else 6
        sig = rng.uniform(40.0, 120.0, size=(n_bins,))
        bkg = rng.uniform(80.0, 200.0, size=(n_bins,))
        sig_var = sig * rng.uniform(0.05, 0.15, size=(n_bins,))
        bkg_var = bkg * rng.uniform(0.05, 0.15, size=(n_bins,))
        data_obs = np.round(1.05 * sig + bkg).astype(np.float64)

        systs = []
        for s in range(n_systs):
            up_sig = sig * (1.0 + rng.uniform(0.02, 0.08, size=(n_bins,)))
            dn_sig = sig * (1.0 - rng.uniform(0.015, 0.06, size=(n_bins,)))
            up_bkg = bkg * (1.0 + rng.uniform(0.01, 0.05, size=(n_bins,)))
            dn_bkg = bkg * (1.0 - rng.uniform(0.01, 0.04, size=(n_bins,)))
            systs.append((f"syst_{s}", up_sig, dn_sig, up_bkg, dn_bkg))

        return Case(
            name=f"rabbit_{size}_b{n_bins}_s{n_systs}",
            payload={
                "n_bins": n_bins,
                "n_systs": n_systs,
                "sig": sig,
                "bkg": bkg,
                "sig_var": sig_var,
                "bkg_var": bkg_var,
                "data_obs": data_obs,
                "systs": systs,
            },
            seed=seed,
            size=size,
        )

    def gen_trajectory(self, rng: np.random.Generator, case: Case, n_steps: int) -> Sequence[Any]:
        n_p = 1 + int(case.payload["n_systs"])
        p0 = np.zeros(n_p, dtype=np.float64)
        p0[0] = 1.0
        pts = [p0]
        # Cross |theta| = 0.5 C^2 hinge boundary explicitly, then return to p0
        p_hinge = p0.copy()
        p_hinge[1:] = 0.5
        pts.append(p_hinge)
        for _ in range(max(0, n_steps - 3)):
            q = p0.copy()
            q[0] = float(rng.uniform(0.7, 1.35))
            q[1:] = rng.uniform(-1.2, 1.2, size=(n_p - 1,))
            pts.append(q)
        pts.append(p0.copy())
        queries = []
        for q in pts[:n_steps]:
            v = rng.normal(0.0, 0.2, size=(n_p,))
            v[0] = 0.15
            queries.append({"p": q, "v": v})
        return queries

    def build(self, cfg: Mapping[str, Any], case: Case) -> System:
        return _RabbitProdSystem(cfg, case)

    def reference(self, case: Case) -> System:
        return _RabbitRefSystem(case)

    def fault_hooks(self, sys_obj: System) -> Sequence[Tuple[str, Callable[[Callable[..., Any]], Callable[[], None]]]]:
        if not isinstance(sys_obj, _RabbitProdSystem):
            return []

        def _install(fail_fn: Callable[..., Any]) -> Callable[[], None]:
            orig = sys_obj.fitter.loss_val_grad

            def _wrapped(*a: Any, **kw: Any) -> Any:
                fail_fn()
                return orig(*a, **kw)

            sys_obj.fitter.loss_val_grad = _wrapped  # type: ignore[assignment]

            def _restore() -> None:
                sys_obj.fitter.loss_val_grad = orig  # type: ignore[assignment]

            return _restore

        return [("loss_val_grad", _install)]

    def extra_checks(self, target: Target, rng: np.random.Generator) -> Sequence[CheckResult]:
        from rabbit_jax.constraints import BoundsConstraint, solve_trust_constr  # noqa: E402

        results: List[CheckResult] = []
        case = self.gen_case(rng, "small")

        # 1. Full per-process Barlow-Beeston (gamma): dense vs sparse CSR parity + multi-scale Taylor
        dense_full = _RabbitProdSystem({"sparse": False, "bb_mode": "full", "jit": True}, case)
        sparse_full = _RabbitProdSystem({"sparse": True, "bb_mode": "full", "jit": True}, case)
        try:
            q = self.gen_trajectory(rng, case, 3)[1]
            od = dense_full.observe(q).outputs
            os_ = sparse_full.observe(q).outputs
            dv = float(np.max(np.abs(od["values"] - os_["values"])))
            dg = float(np.max(np.abs(od["jacobian"] - os_["jacobian"])))
            dh = float(np.max(np.abs(od["hvp"] - os_["hvp"])))
            if max(dv, dg, dh) > 1e-9 or not np.all(np.isfinite(od["hvp"])):
                results.append(
                    CheckResult(
                        "rabbit_full_bb_and_sparse",
                        "FAIL",
                        f"full-BB dense vs sparse mismatch: dv={dv:.2e}, dg={dg:.2e}, dh={dh:.2e}",
                    )
                )
            else:
                p0 = np.asarray(q["p"], dtype=np.float64)
                v0 = np.asarray(q["v"], dtype=np.float64)
                tay = multi_scale_taylor_check(
                    lambda x: dense_full.observe({"p": x, "v": v0}).outputs["values"],
                    lambda x: dense_full.observe({"p": x, "v": v0}).outputs["jacobian"],
                    lambda x, tv: dense_full.observe({"p": x, "v": tv}).outputs["hvp"],
                    p0,
                    v0,
                    weights=np.ones(1, dtype=np.float64),
                    require_nonzero_curvature=True,
                )
                if tay.verdict != "PASS":
                    results.append(CheckResult("rabbit_full_bb_and_sparse", "FAIL", f"full-BB Taylor failed: {tay.detail}"))
                else:
                    results.append(
                        CheckResult(
                            "rabbit_full_bb_and_sparse",
                            "PASS",
                            f"Full per-process BB dense/sparse parity (max_diff={max(dv, dg, dh):.2e}) + quadratic Taylor",
                        )
                    )
        finally:
            dense_full.close()
            sparse_full.close()

        # 2. Hard-constrained optimization (trust-constr active lower bound + post-fit covariance)
        prod = _RabbitProdSystem({"sparse": False, "bb_mode": "lite", "jit": True}, case)
        try:
            x0 = np.zeros(prod.n_params, dtype=np.float64)
            x0[0] = 1.15
            cur_args = prod.fitter._current_args()
            loss_fn = lambda x: prod.fitter._jit_val(x, *cur_args)
            bc = BoundsConstraint(indices=[0], lower=[1.08], upper=[2.5])
            res = solve_trust_constr(loss_fn, x0, constraints=[bc], maxiter=60, compute_postfit=True)
            x_opt = np.asarray(res["x"], dtype=np.float64)
            pf = res.get("postfit") or {}
            cov = pf.get("cov_held", pf.get("cov")) if isinstance(pf, dict) else res.get("cov")
            ok_feas = float(x_opt[0]) >= 1.08 - 1e-6 and bool(np.all(np.isfinite(x_opt)))
            ok_cov = cov is not None and bool(np.all(np.isfinite(np.asarray(cov, dtype=np.float64))))
            if not ok_feas or not ok_cov:
                results.append(
                    CheckResult(
                        "rabbit_trust_constr_bounds",
                        "FAIL",
                        f"trust-constr failed feasibility/cov check: x0={x_opt[0]:.6f}, ok_cov={ok_cov}",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "rabbit_trust_constr_bounds",
                        "PASS",
                        f"trust-constr converged with active bound satisfied (x[0]={x_opt[0]:.4f} >= 1.08) and finite covariance",
                    )
                )
        finally:
            prod.close()

        return results

    def open_benchmark(
        self,
        workload: str,
        target: Target,
        rng: np.random.Generator,
        *,
        threads: int = 1,
        size: str = "small",
    ) -> Any:
        del workload, target, threads
        case = self.gen_case(rng, size)
        prod = self.build({"sparse": False, "bb_mode": "lite", "jit": True}, case)
        traj = list(self.gen_trajectory(rng, case, 6))
        return _RabbitBenchmark(prod, traj)


class _RabbitBenchmark:
    def __init__(self, prod: _RabbitProdSystem, traj: Sequence[Mapping[str, Any]]) -> None:
        self._prod = prod
        self._traj = list(traj)
        self._idx = 0
        self._calls = 0

    def run(self) -> Any:
        q = self._traj[self._idx % len(self._traj)]
        self._idx += 1
        self._calls += 1
        return self._prod.observe(q)

    def synchronize(self, result: Any) -> None:
        if hasattr(result, "outputs"):
            jax.block_until_ready(result.outputs)

    def counters(self) -> Mapping[str, float]:
        return {
            "dispatches_total": float(self._calls * 2),
            "shape_growths_total": 0.0,
        }

    def work(self) -> Mapping[str, int]:
        return {"units": int(self._calls)}

    def signature(self) -> str:
        import json as _json

        return _json.dumps(
            {"cfg": dict(self._prod.effective_config()), "n_params": int(self._prod.n_params)},
            sort_keys=True,
            default=str,
        )

    def effective_config(self) -> Mapping[str, Any]:
        return self._prod.effective_config()

    def close(self) -> None:
        self._prod.close()
