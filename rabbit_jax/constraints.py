"""Hard constraints, trust-constr warm-start adapter, and post-fit KKT algebra in JAX.

Pure JAX / NumPy / SciPy 1:1 port of upstream ``WMass/rabbit@cc42af608d3``:
- ``rabbit/constraints/constraints.py``
- ``rabbit/constraints/scipy_adapter.py``
- ``rabbit/constraints/warm_start.py``
- ``rabbit/constraints/postfit.py``
- ``Fitter.fit`` / ``Fitter._release_step`` / ``Fitter._face_held_impacts_parms``

Zero TensorFlow dependencies. All constraint Jacobians, Hessian-vector products,
and weighted constraint Hessians are computed via exact JAX autodiff in float64.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import re
from typing import Any, Callable, Mapping, Sequence

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.sparse.linalg

from . import _verified_kernels as _vk
from . import _verus_native as _vn

logger = logging.getLogger(__name__)

#: Minimizers that honour hard constraints.
CONSTRAINED_METHODS = ("trust-constr",)

#: A face whose release lowers the NLL by less than this is "weakly binding":
#: the optimum beyond it is within one sigma, so the interval along it is
#: one-sided and should be quoted from a likelihood scan.
WEAKLY_BINDING_DNLL = 0.5

#: Barrier parameter of a warm start when no row near its bound carries a
#: binding multiplier (nothing to centre on): the scale a converged fit ends on.
WARM_INITIAL_BARRIER = 1e-9

#: Range the centred barrier parameter is clipped to (see centred_barrier).
WARM_BARRIER_RANGE = (1e-12, 1e-3)

#: Slack floor for rows on or across their bound, relative to the barrier parameter.
WARM_SLACK_FLOOR_REL = 1e-3

#: Release rounds (release step + warm leg) before the last-resort cold leg.
WARM_RELEASE_ROUNDS = 3


def _vk_f64(x: Any) -> jnp.ndarray:
    return jnp.asarray(x, dtype=jnp.float64)


def _constraint_violation(c: Any, lb: Any, ub: Any) -> np.ndarray:
    return np.asarray(_vk.constraint_violation_vec(_vk_f64(c), _vk_f64(lb), _vk_f64(ub)), dtype=np.float64)


def _edm_quad(g: Any, m: Any) -> float:
    return float(_vk.constraint_edm_quad(_vk_f64(g), _vk_f64(m)))


def _normalize_floating_indices(
    n: int,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
) -> np.ndarray:
    """Convert a floating mask, index list, or None into int64 indices via Verus-verified Rust."""
    _, idx = _vn.normalize_floating_mask(n, floating)
    return idx


def _floating_bool_mask(
    n: int,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
) -> np.ndarray:
    """Return a boolean mask of length n indicating floating parameters via Verus-verified Rust."""
    mask, _ = _vn.normalize_floating_mask(n, floating)
    return mask


# =============================================================================
# Constraint classes (1:1 with rabbit/constraints/constraints.py + extensions)
# =============================================================================

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?inf"
_BOUND_RE = [
    # a<=name<=b
    (re.compile(rf"^\s*({_NUM})\s*<=\s*([^<>=\s]+)\s*<=\s*({_NUM})\s*$"), "both"),
    # name>=v
    (re.compile(rf"^\s*([^<>=\s]+)\s*>=\s*({_NUM})\s*$"), "lower"),
    # name<=v
    (re.compile(rf"^\s*([^<>=\s]+)\s*<=\s*({_NUM})\s*$"), "upper"),
]


class Constraint:
    """Base class for hard constraints ``lower <= c(x) <= upper``.

    Subclasses provide ``set_layout(parms)``, ``values(x)`` (returning a 1-D
    twice-differentiable JAX array), and populate ``labels``, ``lower``, and
    ``upper``. Optionally override ``parameter_indices()`` to restrict dense
    weighted Hessian evaluation to the referenced columns.
    """

    def __init__(
        self,
        indata: Any = None,
        *,
        labels: Sequence[str] | None = None,
        lower: Sequence[float] | np.ndarray | None = None,
        upper: Sequence[float] | np.ndarray | None = None,
    ):
        self.indata = indata
        self.dtype = jnp.float64
        self.labels: list[str] = [] if labels is None else [str(l) for l in labels]
        self.lower: np.ndarray = (
            np.zeros(0, dtype=np.float64)
            if lower is None
            else np.asarray(lower, dtype=np.float64).reshape(-1)
        )
        self.upper: np.ndarray = (
            np.zeros(0, dtype=np.float64)
            if upper is None
            else np.asarray(upper, dtype=np.float64).reshape(-1)
        )

    @classmethod
    def parse_args(cls, indata: Any, *args: Any, **kwargs: Any) -> "Constraint":
        return cls(indata, *args, **kwargs)

    def set_layout(self, parms: Sequence[str]) -> None:
        """Resolve parameter names to positions in the full parameter vector."""
        raise NotImplementedError

    def values(self, x: jnp.ndarray) -> jnp.ndarray:
        """Evaluate ``c(x)`` as a 1-D float64 JAX array of length ``len(labels)``."""
        raise NotImplementedError

    def parameter_indices(self) -> list[int] | None:
        """Positions in the current layout read by :meth:`values`, or None."""
        return None

    @staticmethod
    def resolve_indices(
        parms: Sequence[Any], names: Sequence[str], who: str = "Constraint"
    ) -> dict[str, int]:
        """Map parameter names to positions in ``parms``, raising if any is absent."""
        decoded = [
            p.decode() if isinstance(p, bytes) else str(p)
            for p in np.asarray(parms).reshape(-1)
        ]
        index = {name: i for i, name in enumerate(decoded)}
        missing = [n for n in names if n not in index]
        if missing:
            raise ValueError(f"{who}: {missing} not in the fit's parameter vector")
        return {n: index[n] for n in names}

    def eval_values(self, x: np.ndarray | jnp.ndarray) -> np.ndarray:
        """Evaluate ``c(x)`` as a 1-D float64 NumPy array."""
        x_jax = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
        return np.asarray(self.values(x_jax), dtype=np.float64).reshape(-1)

    def eval_val_jac(
        self,
        x: np.ndarray | jnp.ndarray,
        floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical value ``c(x)`` and Jacobian ``J(x)`` via ``jax.jacrev``.

        Columns corresponding to frozen parameters (where ``floating_mask`` is
        False) are zeroed.
        """
        x_jax = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
        n = int(x_jax.shape[0])
        c_val = jnp.asarray(self.values(x_jax), dtype=jnp.float64).reshape(-1)
        m = int(c_val.shape[0])
        if m == 0:
            return np.zeros(0, dtype=np.float64), np.zeros((0, n), dtype=np.float64)
        jac_fn = jax.jacrev(lambda xv: jnp.asarray(self.values(xv), dtype=jnp.float64).reshape(-1))
        J = np.array(jac_fn(x_jax), dtype=np.float64, copy=True).reshape(m, n)
        if floating_mask is not None:
            fmask = _floating_bool_mask(n, floating_mask)
            J[:, ~fmask] = 0.0
        return np.asarray(c_val, dtype=np.float64), J

    def eval_hvp(
        self,
        x: np.ndarray | jnp.ndarray,
        v: np.ndarray | jnp.ndarray,
        floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    ) -> scipy.sparse.linalg.LinearOperator:
        """Exact weighted constraint Hessian-vector product operator for ``sum_i v_i c_i``.

        Uses forward-over-reverse autodiff ``jax.jvp(jax.grad(...))``.
        """
        x_jax = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
        v_jax = jnp.asarray(v, dtype=jnp.float64).reshape(-1)
        n = int(x_jax.shape[0])
        fmask = None if floating_mask is None else _floating_bool_mask(n, floating_mask)
        fmask_jax = None if fmask is None else jnp.asarray(fmask)

        def weighted_c(xv: jnp.ndarray) -> jnp.ndarray:
            return jnp.dot(v_jax, jnp.asarray(self.values(xv), dtype=jnp.float64).reshape(-1))

        grad_fn = jax.grad(weighted_c)

        def matvec(p: np.ndarray) -> np.ndarray:
            p_arr = np.asarray(p, dtype=np.float64).reshape(n)
            if fmask is not None:
                p_arr = np.where(fmask, p_arr, 0.0)
            p_jax = jnp.asarray(p_arr, dtype=jnp.float64)
            _, hv = jax.jvp(grad_fn, (x_jax,), (p_jax,))
            if fmask_jax is not None:
                hv = jnp.where(fmask_jax, hv, 0.0)
            return np.asarray(hv, dtype=np.float64).reshape(n)

        return scipy.sparse.linalg.LinearOperator(
            (n, n), matvec=matvec, rmatvec=matvec, dtype=np.float64
        )

    def eval_hessian(
        self,
        x: np.ndarray | jnp.ndarray,
        v: np.ndarray | jnp.ndarray,
        floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    ) -> np.ndarray:
        """Exact dense weighted constraint Hessian ``sum_i v_i H_{c_i}(x)`` via ``jax.hessian``.

        If :meth:`parameter_indices` returns a subset of indices, differentiates
        only over those active coordinates and scatters into ``[n, n]``.
        """
        x_jax = jnp.asarray(x, dtype=jnp.float64).reshape(-1)
        v_jax = jnp.asarray(v, dtype=jnp.float64).reshape(-1)
        n = int(x_jax.shape[0])
        if int(v_jax.shape[0]) == 0 or not np.any(np.asarray(v_jax) != 0.0):
            return np.zeros((n, n), dtype=np.float64)

        fmask = None if floating_mask is None else _floating_bool_mask(n, floating_mask)
        pidx = self.parameter_indices()
        if pidx is not None:
            sub = sorted(set(int(i) for i in pidx))
            if fmask is not None:
                sub = [i for i in sub if fmask[i]]
            if not sub:
                return np.zeros((n, n), dtype=np.float64)
            sub_idx = jnp.asarray(sub, dtype=jnp.int32)

            def weighted_sub(x_sub: jnp.ndarray) -> jnp.ndarray:
                x_full = x_jax.at[sub_idx].set(x_sub)
                return jnp.dot(
                    v_jax, jnp.asarray(self.values(x_full), dtype=jnp.float64).reshape(-1)
                )

            H_sub = np.asarray(jax.hessian(weighted_sub)(x_jax[sub_idx]), dtype=np.float64)
            H = np.zeros((n, n), dtype=np.float64)
            H[np.ix_(sub, sub)] = 0.5 * (H_sub + H_sub.T)
            return H

        def weighted_full(xv: jnp.ndarray) -> jnp.ndarray:
            return jnp.dot(v_jax, jnp.asarray(self.values(xv), dtype=jnp.float64).reshape(-1))

        H = np.array(jax.hessian(weighted_full)(x_jax), dtype=np.float64, copy=True).reshape(n, n)
        H = 0.5 * (H + H.T)
        if fmask is not None:
            H[~fmask, :] = 0.0
            H[:, ~fmask] = 0.0
        return H


# Upstream alias
Constraints = Constraint


class BoundsConstraint(Constraint):
    """Simple box bounds on named or indexed parameters.

    Supports both upstream token syntax:
        ``BoundsConstraint("lambda2_nu>=0", "pdfEig3<=2", "-1<=bkg_norm<=1")``
        ``BoundsConstraint(indata, "x>=0", "y<=2")``
    and explicit arrays:
        ``BoundsConstraint(names=["x", "y"], lower=[0.0, -np.inf], upper=[np.inf, 2.0])``
        ``BoundsConstraint(indices=[0, 1], lower=[0.0, -np.inf], upper=[np.inf, 2.0])``
    """

    def __init__(
        self,
        *args: Any,
        names: Sequence[str] | None = None,
        indices: Sequence[int] | None = None,
        lower: Sequence[float] | np.ndarray | None = None,
        upper: Sequence[float] | np.ndarray | None = None,
        labels: Sequence[str] | None = None,
        indata: Any = None,
    ):
        # Support upstream calling convention Bounds(indata, 'x>=0', ...)
        tokens = list(args)
        if tokens and not isinstance(tokens[0], str) and names is None and indices is None:
            indata = tokens.pop(0)

        super().__init__(indata)

        if tokens:
            if names is not None or indices is not None:
                raise ValueError("BoundsConstraint: specify either bound tokens or names/indices")
            p_names, lows, ups = [], [], []
            for tok in tokens:
                for regex, kind in _BOUND_RE:
                    m = regex.match(tok)
                    if m is None:
                        continue
                    if kind == "both":
                        lo, name, up = float(m.group(1)), m.group(2), float(m.group(3))
                    elif kind == "lower":
                        name, lo, up = m.group(1), float(m.group(2)), np.inf
                    else:
                        name, lo, up = m.group(1), -np.inf, float(m.group(2))
                    break
                else:
                    raise ValueError(
                        f"Bounds: cannot parse '{tok}'; expected 'name>=v', "
                        "'name<=v' or 'a<=name<=b'"
                    )
                if not lo <= up:
                    raise ValueError(f"Bounds: empty interval in '{tok}'")
                p_names.append(name)
                lows.append(lo)
                ups.append(up)
            if len(set(p_names)) != len(p_names):
                raise ValueError(f"Bounds: a parameter appears twice in {list(tokens)}")
            self.names: list[str] | None = p_names
            self.labels = [tok.strip() for tok in tokens]
            self.lower = np.asarray(lows, dtype=np.float64)
            self.upper = np.asarray(ups, dtype=np.float64)
            self._pos: list[int] | None = None
            self._idx: jnp.ndarray | None = None
        elif names is not None or indices is not None:
            m = len(names) if names is not None else len(indices)  # type: ignore[arg-type]
            if m == 0:
                raise ValueError(
                    "Bounds: give at least one 'name>=v', 'name<=v' or 'a<=name<=b'"
                )
            lb = (
                np.full(m, -np.inf, dtype=np.float64)
                if lower is None
                else np.broadcast_to(np.asarray(lower, dtype=np.float64), (m,)).copy()
            )
            ub = (
                np.full(m, np.inf, dtype=np.float64)
                if upper is None
                else np.broadcast_to(np.asarray(upper, dtype=np.float64), (m,)).copy()
            )
            if not _vn.validate_constraint_bounds(lb, ub):
                raise ValueError("Bounds: empty interval (lower > upper)")
            self.names = None if names is None else [str(n) for n in names]
            if self.names is not None and len(set(self.names)) != len(self.names):
                raise ValueError(f"Bounds: duplicate parameter names in {self.names}")
            self.lower = lb
            self.upper = ub
            if labels is not None:
                self.labels = [str(l) for l in labels]
            else:
                tag_names = self.names if self.names is not None else [f"x[{i}]" for i in indices]  # type: ignore[union-attr]
                auto_labels = []
                for nm, l_i, u_i in zip(tag_names, lb, ub):
                    if np.isfinite(l_i) and np.isfinite(u_i):
                        auto_labels.append(f"{l_i:g}<={nm}<={u_i:g}")
                    elif np.isfinite(l_i):
                        auto_labels.append(f"{nm}>={l_i:g}")
                    else:
                        auto_labels.append(f"{nm}<={u_i:g}")
                self.labels = auto_labels
            if indices is not None:
                self._pos = [int(i) for i in indices]
                self._idx = jnp.asarray(self._pos, dtype=jnp.int32)
            else:
                self._pos = None
                self._idx = None
        else:
            raise ValueError(
                "Bounds: give at least one 'name>=v', 'name<=v' or 'a<=name<=b'"
            )

    def set_layout(self, parms: Sequence[Any]) -> None:
        if self.names is not None:
            index = self.resolve_indices(parms, self.names, "Bounds")
            self._pos = [index[n] for n in self.names]
            self._idx = jnp.asarray(self._pos, dtype=jnp.int32)

    def values(self, x: jnp.ndarray) -> jnp.ndarray:
        if self._idx is None:
            raise RuntimeError("BoundsConstraint: call set_layout(parms) before values(x)")
        return jnp.take(x, self._idx)

    def parameter_indices(self) -> list[int] | None:
        return None if self._pos is None else list(self._pos)

    def eval_hessian(
        self,
        x: np.ndarray | jnp.ndarray,
        v: np.ndarray | jnp.ndarray,
        floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    ) -> np.ndarray:
        n = int(np.asarray(x).reshape(-1).shape[0])
        return np.zeros((n, n), dtype=np.float64)


# Upstream alias
Bounds = BoundsConstraint


class LinearConstraint(Constraint):
    """Linear constraint ``lower <= A @ x + offset <= upper``.

    Can be constructed either from:
    - a matrix ``A`` of shape ``(m, n)`` (or ``(m, len(names))`` when ``names`` is given), or
    - a mapping ``coeffs: dict[str, float]`` (single row) or sequence of such dicts.
    """

    def __init__(
        self,
        A: np.ndarray | Sequence[Sequence[float]] | Mapping[str, float] | Sequence[Mapping[str, float]],
        lower: float | Sequence[float] | np.ndarray = -np.inf,
        upper: float | Sequence[float] | np.ndarray = np.inf,
        *,
        labels: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
        offset: float | Sequence[float] | np.ndarray | None = None,
        indata: Any = None,
    ):
        super().__init__(indata)
        self._coeffs_list: list[dict[str, float]] | None = None
        self._col_names: list[str] | None = None
        self._A_sub: np.ndarray | None = None
        self._A_full: jnp.ndarray | None = None
        self._pos: list[int] | None = None

        if isinstance(A, Mapping):
            self._coeffs_list = [{str(k): float(v) for k, v in A.items()}]
            m = 1
        elif (
            isinstance(A, Sequence)
            and len(A) > 0
            and isinstance(A[0], Mapping)
        ):
            self._coeffs_list = [
                {str(k): float(v) for k, v in row.items()} for row in A  # type: ignore[union-attr]
            ]
            m = len(self._coeffs_list)
        else:
            A_arr = np.atleast_2d(np.asarray(A, dtype=np.float64))
            m = int(A_arr.shape[0])
            if names is not None:
                self._col_names = [str(nm) for nm in names]
                if len(self._col_names) != A_arr.shape[1]:
                    raise ValueError(
                        f"LinearConstraint: A has {A_arr.shape[1]} columns for "
                        f"{len(self._col_names)} names"
                    )
                self._A_sub = A_arr
            else:
                self._A_full = jnp.asarray(A_arr, dtype=jnp.float64)
                nz_cols = np.flatnonzero(np.any(A_arr != 0.0, axis=0))
                self._pos = [int(i) for i in nz_cols]

        lb = np.broadcast_to(np.asarray(lower, dtype=np.float64), (m,)).copy()
        ub = np.broadcast_to(np.asarray(upper, dtype=np.float64), (m,)).copy()
        if not np.all(lb <= ub):
            raise ValueError("LinearConstraint: empty interval (lower > upper)")
        self.lower = lb
        self.upper = ub
        self.offset = (
            np.zeros(m, dtype=np.float64)
            if offset is None
            else np.broadcast_to(np.asarray(offset, dtype=np.float64), (m,)).copy()
        )
        self._offset_jax = jnp.asarray(self.offset, dtype=jnp.float64)
        if labels is not None:
            self.labels = [str(l) for l in labels]
        else:
            self.labels = [f"linear_{i}" for i in range(m)]

    def set_layout(self, parms: Sequence[Any]) -> None:
        n = len(parms)
        if self._coeffs_list is not None:
            all_names = sorted({k for row in self._coeffs_list for k in row})
            idx_map = self.resolve_indices(parms, all_names, "LinearConstraint")
            A_full = np.zeros((len(self._coeffs_list), n), dtype=np.float64)
            for r, row in enumerate(self._coeffs_list):
                for name, coeff in row.items():
                    A_full[r, idx_map[name]] = coeff
            self._A_full = jnp.asarray(A_full, dtype=jnp.float64)
            self._pos = sorted(idx_map.values())
        elif self._col_names is not None and self._A_sub is not None:
            idx_map = self.resolve_indices(parms, self._col_names, "LinearConstraint")
            A_full = np.zeros((self._A_sub.shape[0], n), dtype=np.float64)
            for c, name in enumerate(self._col_names):
                A_full[:, idx_map[name]] = self._A_sub[:, c]
            self._A_full = jnp.asarray(A_full, dtype=jnp.float64)
            self._pos = sorted(idx_map.values())

    def values(self, x: jnp.ndarray) -> jnp.ndarray:
        if self._A_full is None:
            raise RuntimeError("LinearConstraint: call set_layout(parms) before values(x)")
        return _vk.linear_constraint_eval(self._A_full, x, self._offset_jax)

    def parameter_indices(self) -> list[int] | None:
        return None if self._pos is None else list(self._pos)

    def eval_hessian(
        self,
        x: np.ndarray | jnp.ndarray,
        v: np.ndarray | jnp.ndarray,
        floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    ) -> np.ndarray:
        n = int(np.asarray(x).reshape(-1).shape[0])
        return np.zeros((n, n), dtype=np.float64)

    def eval_hvp(
        self,
        x: np.ndarray | jnp.ndarray,
        v: np.ndarray | jnp.ndarray,
        floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    ) -> scipy.sparse.linalg.LinearOperator:
        n = int(np.asarray(x).reshape(-1).shape[0])
        zero = lambda p: np.zeros(n, dtype=np.float64)
        return scipy.sparse.linalg.LinearOperator(
            (n, n), matvec=zero, rmatvec=zero, dtype=np.float64
        )


class NonlinearConstraint(Constraint):
    """Twice-differentiable nonlinear constraint ``lower <= fn(x) <= upper``.

    Uses ``jax.jacrev`` for exact Jacobian and ``jax.hessian`` / ``jax.jvp(jax.grad)``
    for exact weighted constraint Hessian ``sum_i v_i H_{c_i}(x)``.

    If ``names`` is provided, ``fn`` receives the slice ``x[indices]`` (in the
    order of ``names``) after :meth:`set_layout` resolves them; otherwise ``fn``
    receives the full physical parameter vector ``x``.
    """

    def __init__(
        self,
        fn: Callable[[jnp.ndarray], jnp.ndarray],
        lower: float | Sequence[float] | np.ndarray = -np.inf,
        upper: float | Sequence[float] | np.ndarray = np.inf,
        *,
        labels: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
        indices: Sequence[int] | None = None,
        indata: Any = None,
    ):
        super().__init__(indata)
        self.fn = fn
        self.names = None if names is None else [str(n) for n in names]
        self._pos: list[int] | None = (
            None if indices is None else [int(i) for i in indices]
        )
        self._idx: jnp.ndarray | None = (
            None if self._pos is None else jnp.asarray(self._pos, dtype=jnp.int32)
        )

        lb_arr = np.atleast_1d(np.asarray(lower, dtype=np.float64)).reshape(-1)
        ub_arr = np.atleast_1d(np.asarray(upper, dtype=np.float64)).reshape(-1)
        m = max(lb_arr.size, ub_arr.size, 0 if labels is None else len(labels))
        lb = np.broadcast_to(lb_arr, (m,)).copy()
        ub = np.broadcast_to(ub_arr, (m,)).copy()
        if not np.all(lb <= ub):
            raise ValueError("NonlinearConstraint: empty interval (lower > upper)")
        self.lower = lb
        self.upper = ub
        self.labels = (
            [f"nonlinear_{i}" for i in range(m)]
            if labels is None
            else [str(l) for l in labels]
        )

    def set_layout(self, parms: Sequence[Any]) -> None:
        if self.names is not None:
            idx_map = self.resolve_indices(parms, self.names, "NonlinearConstraint")
            self._pos = [idx_map[n] for n in self.names]
            self._idx = jnp.asarray(self._pos, dtype=jnp.int32)

    def values(self, x: jnp.ndarray) -> jnp.ndarray:
        if self.names is not None and self._idx is None:
            raise RuntimeError(
                "NonlinearConstraint: call set_layout(parms) before values(x)"
            )
        arg = x if self._idx is None else jnp.take(x, self._idx)
        out = jnp.asarray(self.fn(arg), dtype=jnp.float64)
        return jnp.atleast_1d(out).reshape(-1)

    def parameter_indices(self) -> list[int] | None:
        return None if self._pos is None else list(self._pos)


class CompositeConstraint(Constraint):
    """Concatenation of multiple :class:`Constraint` objects."""

    def __init__(self, constraints: Sequence[Constraint], *, indata: Any = None):
        super().__init__(indata)
        self.constraints: list[Constraint] = list(constraints)
        self._refresh_metadata()

    def _refresh_metadata(self) -> None:
        if not self.constraints:
            self.labels = []
            self.lower = np.zeros(0, dtype=np.float64)
            self.upper = np.zeros(0, dtype=np.float64)
            return
        self.labels = [lab for c in self.constraints for lab in c.labels]
        self.lower = np.concatenate(
            [np.asarray(c.lower, dtype=np.float64).reshape(-1) for c in self.constraints]
        )
        self.upper = np.concatenate(
            [np.asarray(c.upper, dtype=np.float64).reshape(-1) for c in self.constraints]
        )

    def set_layout(self, parms: Sequence[Any]) -> None:
        for c in self.constraints:
            c.set_layout(parms)
        self._refresh_metadata()

    def values(self, x: jnp.ndarray) -> jnp.ndarray:
        if not self.constraints:
            return jnp.zeros(0, dtype=jnp.float64)
        parts = [
            jnp.atleast_1d(jnp.asarray(c.values(x), dtype=jnp.float64)).reshape(-1)
            for c in self.constraints
        ]
        return jnp.concatenate(parts, axis=0)

    def parameter_indices(self) -> list[int] | None:
        if not self.constraints:
            return []
        collected: set[int] = set()
        for c in self.constraints:
            pidx = c.parameter_indices()
            if pidx is None:
                return None
            collected.update(int(i) for i in pidx)
        return sorted(collected)


# =============================================================================
# Warm-start slack recovery (1:1 with rabbit/constraints/warm_start.py)
# =============================================================================


def _tip_module():
    from scipy.optimize._trustregion_constr import tr_interior_point

    return tr_interior_point


def scipy_supports_slack_override() -> tuple[bool, str]:
    """``(ok, reason)``: whether :func:`consistent_slacks` can work on this SciPy."""
    try:
        tip = _tip_module()
        sub = tip.BarrierSubproblem
        names = list(inspect.signature(sub.__init__).parameters)
        src = inspect.getsource(tip.tr_interior_point)
    except Exception as e:
        return False, f"scipy trust-constr internals not found ({e})"
    for name in ("s0", "constr_ineq0"):
        if name not in names:
            return False, f"BarrierSubproblem.__init__ has no argument '{name}'"
    i_sub = src.find("BarrierSubproblem(")
    i_z = src.find("z = np.hstack((x0, s0))")
    if i_sub < 0 or i_z < 0 or i_z < i_sub:
        return False, "tr_interior_point no longer builds z from the s0 it passes on"
    return True, ""


@contextlib.contextmanager
def consistent_slacks(floor: float | np.ndarray):
    """Within the block, trust-constr starts each slack at ``max(c - lb, floor)``."""
    ok, why = scipy_supports_slack_override()
    if not ok:
        raise RuntimeError(f"cannot set trust-constr's starting slacks: {why}")
    tip = _tip_module()
    orig = tip.BarrierSubproblem
    sig = inspect.signature(orig.__init__)

    class _ConsistentSlackSubproblem(orig):
        def __init__(self, *args, **kwargs):
            bound = sig.bind(self, *args, **kwargs)
            s0 = bound.arguments["s0"]
            c_ineq0 = np.asarray(bound.arguments["constr_ineq0"], dtype=np.float64)
            s0[:] = np.maximum(-c_ineq0, floor)
            super().__init__(*args, **kwargs)

    tip.BarrierSubproblem = _ConsistentSlackSubproblem
    try:
        yield
    finally:
        tip.BarrierSubproblem = orig


def _near_multipliers(
    grad: np.ndarray,
    cval: np.ndarray,
    jac: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None,
    near_tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares multipliers of the rows near a bound."""
    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    J = np.atleast_2d(np.asarray(jac, dtype=np.float64))
    c = np.asarray(cval, dtype=np.float64).reshape(-1)
    lb = np.asarray(lower, dtype=np.float64).reshape(-1)
    ub = np.asarray(upper, dtype=np.float64).reshape(-1)
    F = _normalize_floating_indices(len(g), floating)
    empty = (
        np.zeros(0, dtype=int),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
    )
    if not len(c) or not len(F):
        return empty

    def near(b: np.ndarray) -> np.ndarray:
        fin = np.isfinite(b)
        scale = np.maximum(1.0, np.abs(np.where(fin, b, 0.0)))
        return fin & (np.abs(c - np.where(fin, b, 0.0)) <= near_tol * scale)

    near_lo, near_up = near(lb), near(ub)
    live = np.abs(J[:, F]).sum(axis=1) > 0
    rows = np.flatnonzero((near_lo ^ near_up) & live)  # equality rows: no sign
    if not len(rows):
        return empty
    mu = np.linalg.lstsq(J[np.ix_(rows, F)].T, g[F], rcond=None)[0]
    side = np.where(near_lo[rows], 1.0, -1.0)
    dist = np.where(side > 0, c[rows] - lb[rows], ub[rows] - c[rows])
    return rows, side, mu, dist


def centred_barrier(
    grad: np.ndarray,
    cval: np.ndarray,
    jac: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    near_tol: float = 1e-3,
) -> float:
    """Barrier parameter putting the start on the central path: ``max_i mu_i * s_i``."""
    rows, side, mu, dist = _near_multipliers(
        grad, cval, jac, lower, upper, floating, near_tol
    )
    comp = np.asarray(_vk.constraint_centred_barrier_terms(_vk_f64(side), _vk_f64(mu), _vk_f64(dist)), dtype=np.float64)
    if not len(comp) or not np.any(comp > 0):
        return WARM_INITIAL_BARRIER
    return float(np.clip(np.max(comp), *WARM_BARRIER_RANGE))


def release_direction(
    jac: np.ndarray,
    release: Sequence[int] | np.ndarray,
    release_side: Sequence[float] | np.ndarray,
    hold: Sequence[int] | np.ndarray,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
) -> np.ndarray | None:
    """Unit step moving ``release`` rows into the allowed region while holding ``hold``."""
    J = np.atleast_2d(np.asarray(jac, dtype=np.float64))
    n = J.shape[1]
    F = _normalize_floating_indices(n, floating)
    JF = J[:, F]
    d = np.zeros(len(F), dtype=np.float64)
    for i, sd in zip(release, release_side):
        norm = np.linalg.norm(JF[int(i)])
        if norm > 0:
            d += float(sd) * JF[int(i)] / norm
    hold_arr = np.asarray(hold, dtype=int)
    if len(hold_arr):
        A = JF[hold_arr]
        d -= A.T @ np.linalg.lstsq(A @ A.T, A @ d, rcond=None)[0]
    norm = np.linalg.norm(d)
    if not norm > 0:
        return None
    out = np.zeros(n, dtype=np.float64)
    out[F] = d / norm
    return out


def classify_near_rows(
    grad: np.ndarray,
    cval: np.ndarray,
    jac: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    near_tol: float = 1e-6,
    rel_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(rows, side, mu, distance, releasing)`` for rows near a bound."""
    rows, side, mu, dist = _near_multipliers(
        grad, cval, jac, lower, upper, floating, near_tol
    )
    if not len(rows):
        return rows, side, mu, dist, np.zeros(0, dtype=bool)
    tol = rel_tol * max(1.0, float(np.max(np.abs(mu))))
    return rows, side, mu, dist, side * mu < -tol


def releasing_rows(
    grad: np.ndarray,
    cval: np.ndarray,
    jac: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    labels: Sequence[str],
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    near_tol: float = 1e-6,
    rel_tol: float = 1e-6,
) -> list[tuple[str, float, float]]:
    """Rows near a bound whose multiplier has the releasing sign."""
    rows, side, mu, dist, bad = classify_near_rows(
        grad, cval, jac, lower, upper, floating, near_tol, rel_tol
    )
    return [
        (str(labels[int(i)]), float(m), float(d))
        for i, m, d in zip(rows[bad], mu[bad], dist[bad])
    ]


# =============================================================================
# SciPy adapter & solver (1:1 with rabbit/constraints/scipy_adapter.py)
# =============================================================================


def validate_minimizer_method(method: str, has_constraints: bool) -> None:
    """Reject non-constrained minimizers when hard constraints are present."""
    if has_constraints and method not in CONSTRAINED_METHODS:
        raise ValueError(
            f"--constraints needs a constrained minimizer "
            f"({', '.join(CONSTRAINED_METHODS)}); --minimizerMethod "
            f"{method} would silently ignore them."
        )


def build_nonlinear_constraints(
    val_jac: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    hvp: Callable[[np.ndarray, np.ndarray], scipy.sparse.linalg.LinearOperator],
    xstart: np.ndarray,
    lower: Sequence[float] | np.ndarray,
    upper: Sequence[float] | np.ndarray,
    labels: Sequence[str],
    to_physical: Callable[[np.ndarray], np.ndarray] | None = None,
    jac_to_internal: Callable[[np.ndarray], np.ndarray] | None = None,
    hessp_to_internal: Callable[[np.ndarray, Callable], np.ndarray] | None = None,
    hold_feasible: bool = True,
) -> tuple[list[scipy.optimize.NonlinearConstraint], dict[str, Any]]:
    """Build the SciPy ``NonlinearConstraint`` list for ``lower <= c(x) <= upper``."""
    if to_physical is None:

        def to_physical(v):
            return v

    if jac_to_internal is None:

        def jac_to_internal(j):
            return j

    lb_all = np.reshape(np.asarray(lower, dtype=np.float64), [-1])
    ub_all = np.reshape(np.asarray(upper, dtype=np.float64), [-1])
    labels_all = [str(lab) for lab in labels]

    c_all, j_all = val_jac(np.asarray(xstart, dtype=np.float64))
    c_all = np.asarray(c_all, dtype=np.float64).reshape(-1)
    j_all = np.atleast_2d(np.asarray(j_all, dtype=np.float64))
    if not (c_all.shape == lb_all.shape == ub_all.shape and len(labels_all) == len(lb_all)):
        raise ValueError(
            f"constraints returned {c_all.shape} values for {lb_all.shape} lower "
            f"bounds, {ub_all.shape} upper bounds and {len(labels_all)} labels"
        )
    m = len(lb_all)
    live = np.abs(j_all).sum(axis=1) > 0
    if not live.all():
        dead_bad = int(
            np.sum((~live) & ((c_all < lb_all - 1e-12) | (c_all > ub_all + 1e-12)))
        )
        if dead_bad:
            raise ValueError(
                f"{dead_bad} constraint(s) depending only on frozen parameters "
                "are VIOLATED at the start; the fit cannot satisfy them."
            )
        logger.info(
            f"[minimize] {int((~live).sum())} constraint(s) depend only on frozen "
            "parameters and are satisfied; dropped"
        )
    info: dict[str, Any] = {"live": live}
    if not live.any():
        return [], info

    lb, ub, c0 = lb_all[live], ub_all[live], c_all[live]
    live_labels = [lab for lab, keep in zip(labels_all, live) if keep]

    finite_abs = np.maximum(
        np.abs(np.where(np.isfinite(lb), lb, 0.0)),
        np.abs(np.where(np.isfinite(ub), ub, 0.0)),
    )
    atol = 64.0 * np.finfo(np.float64).eps * np.maximum(1.0, finite_abs)
    viol = _constraint_violation(c0, lb, ub)
    if not hold_feasible:
        keep = np.zeros(len(lb), dtype=bool)
    elif np.any(viol > atol):
        keep = np.zeros(len(lb), dtype=bool)
        logger.warning(
            f"[minimize] starting point violates {int(np.sum(viol > atol))}/"
            f"{len(lb)} constraint(s) (worst by {float(np.max(viol)):.3g}); "
            "keep_feasible=False so the minimizer can walk INTO the allowed region."
        )
    else:
        on_bound = (np.abs(c0 - lb) <= atol) | (np.abs(ub - c0) <= atol)
        keep = ~on_bound
    info.update(lower=lb, upper=ub, labels=live_labels, keep_feasible=keep, start_values=c0)

    cache: dict[str, Any] = {"key": None, "val": None, "jac": None}

    def cached(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(to_physical(y), dtype=np.float64)
        key = x.tobytes()
        if cache["key"] != key:
            c, j = val_jac(x)
            cache.update(key=key, val=c[live], jac=j[live])
        return cache["val"], cache["jac"]

    def hess(y: np.ndarray, v: np.ndarray) -> scipy.sparse.linalg.LinearOperator:
        vfull = np.zeros(m, dtype=np.float64)
        vfull[live] = np.asarray(v, dtype=np.float64)
        op = hvp(np.asarray(to_physical(y), dtype=np.float64), vfull)
        if hessp_to_internal is None:
            return op

        def matvec(p: np.ndarray) -> np.ndarray:
            return hessp_to_internal(np.ravel(p), op.matvec)

        return scipy.sparse.linalg.LinearOperator(
            op.shape, matvec=matvec, rmatvec=matvec, dtype=np.float64
        )

    return [
        scipy.optimize.NonlinearConstraint(
            fun=lambda y: cached(y)[0],
            lb=lb,
            ub=ub,
            jac=lambda y: jac_to_internal(cached(y)[1]),
            hess=hess,
            keep_feasible=keep,
        )
    ], info


# =============================================================================
# Post-fit KKT algebra (1:1 with rabbit/constraints/postfit.py)
# =============================================================================


def _chol_inv(M: np.ndarray) -> np.ndarray | None:
    """Inverse of a symmetric matrix via Cholesky; None if not positive definite."""
    M = np.asarray(M, dtype=np.float64)
    if M.shape == (0, 0):
        return np.zeros((0, 0), dtype=np.float64)
    try:
        L = np.linalg.cholesky(0.5 * (M + M.T))
    except np.linalg.LinAlgError:
        return None
    Li = np.linalg.inv(L)
    return Li.T @ Li


def face_tangent_basis(A: np.ndarray) -> np.ndarray:
    """Orthonormal basis ``Z [n, k]`` of the directions along the faces, ``A d = 0``.

    A coordinate pinned by a row with a single non-zero entry gets an EXACTLY
    zero row in ``Z`` so a parameter held on a bound has exactly zero variance
    and covariance, just as a frozen one does.
    """
    A = np.atleast_2d(np.asarray(A, dtype=np.float64))
    m, n = A.shape
    free = np.ones(n, dtype=bool)
    rows = np.ones(m, dtype=bool)
    changed = True
    while changed:
        changed = False
        for i in np.flatnonzero(rows):
            support = np.flatnonzero((A[i] != 0) & free)
            if len(support) <= 1:
                rows[i] = False
                if len(support) == 1:
                    free[support[0]] = False
                    changed = True
    idx = np.flatnonzero(free)
    if rows.any():
        Zf = scipy.linalg.null_space(A[np.ix_(rows, idx)])
    else:
        Zf = np.eye(len(idx), dtype=np.float64)
    Z = np.zeros((n, Zf.shape[1]), dtype=np.float64)
    Z[idx] = Zf
    return Z


def face_held_inverse(
    W: np.ndarray,
    A: np.ndarray,
    idx: Sequence[int] | np.ndarray,
    n: int | None = None,
) -> np.ndarray:
    """``Z (Z^T W Z)^-1 Z^T`` on coordinates ``idx``, embedded in ``[n, n]``."""
    W = np.asarray(W, dtype=np.float64)
    n = W.shape[0] if n is None else int(n)
    idx_arr = np.asarray(idx, dtype=int)
    A_arr = np.atleast_2d(np.asarray(A, dtype=np.float64))
    if A_arr.size == 0:
        A_sub = np.zeros((0, len(idx_arr)), dtype=np.float64)
    else:
        A_sub = A_arr[:, idx_arr]
    Z = face_tangent_basis(A_sub)
    T = _chol_inv(Z.T @ W[np.ix_(idx_arr, idx_arr)] @ Z)
    if T is None:
        raise ValueError(
            "face_held_inverse: the Hessian of the Lagrangian is not positive "
            "definite along the held faces on this block."
        )
    out = np.zeros((n, n), dtype=np.float64)
    CI = Z @ T @ Z.T
    out[np.ix_(idx_arr, idx_arr)] = 0.5 * (CI + CI.T)
    return out


def held_directions_in_group(
    A: np.ndarray,
    floating: Sequence[int] | np.ndarray,
    group: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Basis ``[len(group), r]`` of the held directions that lie inside ``group``."""
    A = np.atleast_2d(np.asarray(A, dtype=np.float64))
    group_arr = np.asarray(group, dtype=int)
    if A.shape[0] == 0 or len(group_arr) == 0:
        return np.zeros((len(group_arr), 0), dtype=np.float64)
    others = np.setdiff1d(np.asarray(floating, dtype=int), group_arr)
    Nw = (
        scipy.linalg.null_space(A[:, others].T)
        if len(others)
        else np.eye(A.shape[0], dtype=np.float64)
    )
    if Nw.shape[1] == 0:
        return np.zeros((len(group_arr), 0), dtype=np.float64)
    U = A[:, group_arr].T @ Nw
    if not np.any(U):
        return np.zeros((len(group_arr), 0), dtype=np.float64)
    return scipy.linalg.orth(U)


def face_held_group_impact(
    cov: np.ndarray,
    v: np.ndarray,
    group: Sequence[int] | np.ndarray,
    A: np.ndarray,
    floating: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Grouped conditional-uncertainty impact with active faces held."""
    C = np.asarray(cov, dtype=np.float64)
    v_arr = np.atleast_2d(np.asarray(v, dtype=np.float64))
    group_arr = np.asarray(group, dtype=int)
    vg = v_arr[:, group_arr]
    Cgg = C[np.ix_(group_arr, group_arr)]
    U = held_directions_in_group(A, floating, group_arr)
    if U.shape[1]:
        Q = scipy.linalg.null_space(U.T)
        vg = vg @ Q
        Cgg = Q.T @ Cgg @ Q
    if Cgg.shape[0] == 0:
        return np.zeros(v_arr.shape[0], dtype=np.float64)
    sol = np.linalg.solve(Cgg, vg.T).T
    return np.asarray(_vk.group_impact_from_solve(_vk_f64(vg), _vk_f64(sol)), dtype=np.float64)


def active_faces(
    grad: np.ndarray,
    cval: np.ndarray,
    jac: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    floating: np.ndarray | Sequence[int] | Sequence[bool],
    active_tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify active rows at a point, their multipliers ``mu``, and sides."""
    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    J = np.atleast_2d(np.asarray(jac, dtype=np.float64))
    c = np.asarray(cval, dtype=np.float64).reshape(-1)
    lb = np.asarray(lower, dtype=np.float64).reshape(-1)
    ub = np.asarray(upper, dtype=np.float64).reshape(-1)
    F = _normalize_floating_indices(len(g), floating)
    if len(c) == 0 or len(F) == 0:
        return (
            np.zeros(0, dtype=int),
            np.zeros(0, dtype=np.float64),
            np.zeros(len(c), dtype=int),
        )
    live = np.abs(J[:, F]).sum(axis=1) > 0
    near_lo = np.isfinite(lb) & (np.abs(c - lb) <= active_tol)
    near_up = np.isfinite(ub) & (np.abs(c - ub) <= active_tol)
    side = np.where(near_lo & near_up, 0, np.where(near_lo, 1, -1))
    active = np.flatnonzero((near_lo | near_up) & live)
    mu = np.zeros(0, dtype=np.float64)
    while len(active):
        mu = np.linalg.lstsq(J[np.ix_(active, F)].T, g[F], rcond=None)[0]
        wrong = ((side[active] == 1) & (mu < 0)) | ((side[active] == -1) & (mu > 0))
        if not wrong.any():
            break
        active = active[~wrong]
    if not len(active):
        mu = np.zeros(0, dtype=np.float64)
    return active, mu, side


def face_held_covariance(
    grad: np.ndarray,
    hess: np.ndarray,
    cval: np.ndarray,
    jac: np.ndarray,
    *args: Any,
    constraint_hessian: Callable[[np.ndarray], np.ndarray] | np.ndarray | None = None,
    lb: Sequence[float] | np.ndarray | None = None,
    ub: Sequence[float] | np.ndarray | None = None,
    lower: Sequence[float] | np.ndarray | None = None,
    upper: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    floating: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    cov_base: np.ndarray | None = None,
    active_tol: float = 1e-6,
) -> dict[str, Any]:
    """Face-held and released covariance, EDMs, and active-face KKT summary.

    Supports both calling conventions cleanly:
    1. ``face_held_covariance(grad, hess, cval, jac, constraint_hessian, lb, ub, labels, floating_mask=None, active_tol=1e-6)``
    2. Upstream ``face_held_covariance(grad, hess, cval, jac, lower, upper, labels, constraint_hessian, floating=None, cov_base=None, active_tol=1e-5)``
    and keyword arguments with either ``lb``/``ub`` or ``lower``/``upper``, and
    ``floating_mask`` or ``floating``.
    """
    # Resolve positional arguments cleanly across both signatures
    if args:
        first = args[0]
        is_ch_first = callable(first) or (
            isinstance(first, np.ndarray) and first.ndim == 2
        )
        if is_ch_first:
            # Signature (1): (constraint_hessian, lb, ub, labels[, floating_mask[, active_tol]])
            if constraint_hessian is None:
                constraint_hessian = args[0]
            if len(args) > 1 and lb is None and lower is None:
                lb = args[1]
            if len(args) > 2 and ub is None and upper is None:
                ub = args[2]
            if len(args) > 3 and labels is None:
                labels = args[3]
            if len(args) > 4 and floating_mask is None and floating is None:
                floating_mask = args[4]
            if len(args) > 5:
                active_tol = float(args[5])
        else:
            # Signature (2) upstream: (lower, upper, labels, constraint_hessian[, floating[, cov_base[, active_tol]]])
            if lb is None and lower is None:
                lower = args[0]
            if len(args) > 1 and ub is None and upper is None:
                upper = args[1]
            if len(args) > 2 and labels is None:
                labels = args[2]
            if len(args) > 3 and constraint_hessian is None:
                constraint_hessian = args[3]
            if len(args) > 4 and floating is None and floating_mask is None:
                floating = args[4]
            if len(args) > 5 and cov_base is None:
                cov_base = args[5]
            if len(args) > 6:
                active_tol = float(args[6])

    lo_val = lb if lb is not None else lower
    up_val = ub if ub is not None else upper
    fl_val = floating_mask if floating_mask is not None else floating

    if lo_val is None or up_val is None:
        raise TypeError("face_held_covariance requires lower/lb and upper/ub bounds")

    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    H = np.asarray(hess, dtype=np.float64)
    n = g.shape[0]
    c = np.asarray(cval, dtype=np.float64).reshape(-1)
    m = c.shape[0]
    J = (
        np.zeros((0, n), dtype=np.float64)
        if m == 0
        else np.asarray(jac, dtype=np.float64).reshape(m, n)
    )
    lo = np.asarray(lo_val, dtype=np.float64).reshape(-1)
    up = np.asarray(up_val, dtype=np.float64).reshape(-1)
    lab_list = (
        [f"c{i}" for i in range(m)] if labels is None else [str(lab) for lab in labels]
    )

    F = _normalize_floating_indices(n, fl_val)
    base = np.zeros((n, n), dtype=np.float64) if cov_base is None else np.asarray(cov_base, dtype=np.float64)

    def embed(CF: np.ndarray) -> np.ndarray:
        C = np.array(base, dtype=np.float64, copy=True)
        C[np.ix_(F, F)] = CF
        return C

    active, mu, side = active_faces(g, c, J, lo, up, F, active_tol)

    gF = g[F]
    Hi = _chol_inv(H[np.ix_(F, F)])
    out: dict[str, Any] = {
        "cov_released": None if Hi is None else embed(Hi),
        "edm_released": None if Hi is None else _edm_quad(gF, Hi),
    }

    if not len(active):
        if Hi is None:
            raise ValueError(
                "face_held_covariance: no constraint is active and the loss "
                "Hessian is not positive definite on the floating parameters: "
                "this is not a minimum."
            )
        out.update(
            cov_held=out["cov_released"],
            edm_tangent=out["edm_released"],
            hess_lagrangian=H,
            jacobian_active=np.zeros((0, n), dtype=np.float64),
            hess_constraints=None,
            active=[],
            release_dnll_joint=0.0,
        )
        return out

    vfull = np.zeros(m, dtype=np.float64)
    vfull[active] = mu
    if constraint_hessian is None:
        Hc = np.zeros((n, n), dtype=np.float64)
    elif callable(constraint_hessian):
        Hc = np.asarray(constraint_hessian(vfull), dtype=np.float64).reshape(n, n)
    else:
        Hc = np.asarray(constraint_hessian, dtype=np.float64).reshape(n, n)

    W = H - Hc
    WF = W[np.ix_(F, F)]
    A = J[np.ix_(active, F)]

    Z = face_tangent_basis(A)
    T = _chol_inv(Z.T @ WF @ Z)
    if T is None:
        raise ValueError(
            "face_held_covariance: the Hessian of the Lagrangian is not positive "
            "definite along the active faces, so this is not a constrained "
            "minimum (or a direction along a face is flat)."
        )
    Chel = Z @ T @ Z.T
    Chel = 0.5 * (Chel + Chel.T)
    edm_tangent = _edm_quad(gF, Chel)

    # Bordered Schur update for per-face release_dnll
    r = Z.T @ gF
    gains: list[float] = []
    for k in range(len(active)):
        a = A[k].copy()
        others = np.delete(A, k, axis=0)
        if len(others):
            Q = scipy.linalg.orth(others.T)
            a = a - Q @ (Q.T @ a)
        anorm = np.linalg.norm(a)
        if anorm <= 0.0:
            gains.append(0.0)
            continue
        z = a / anorm
        u = Z.T @ (WF @ z)
        s = float(_vk.schur_face_release_curvature(_vk_f64(z), _vk_f64(WF), _vk_f64(u), _vk_f64(T)))
        q = float(z @ gF - u @ T @ r)
        gains.append(float(_vk.quad_ratio_half(_vk_f64(q), _vk_f64(s))) if s > 0 else np.inf)

    Wi = _chol_inv(WF)
    gain_joint = np.inf if Wi is None else _edm_quad(gF, Wi) - edm_tangent

    bound = np.where(side[active] == -1, up[active], lo[active])
    out.update(
        cov_held=embed(Chel),
        edm_tangent=edm_tangent,
        hess_lagrangian=W,
        jacobian_active=J[active],
        hess_constraints=Hc,
        active=[
            {
                "label": lab_list[int(i)],
                "value": float(c[int(i)]),
                "bound": float(b),
                "distance": float(c[int(i)] - b),
                "multiplier": float(m_val),
                "release_dnll": float(gn),
                "weakly_binding": bool(gn < WEAKLY_BINDING_DNLL),
            }
            for i, b, m_val, gn in zip(active, bound, mu, gains)
        ],
        release_dnll_joint=float(gain_joint),
    )
    return out


# =============================================================================
# Face-held impacts (traditional, grouped, global)
# =============================================================================


def face_held_impacts(
    hess: np.ndarray,
    cov_held: np.ndarray,
    jacobian_active: np.ndarray | None = None,
    hess_constraints: np.ndarray | None = None,
    *,
    hess_no_bbb: np.ndarray | None = None,
    npoi: int = 1,
    npou: int = 0,
    nsystnoconstraint: int = 0,
    noiidxs: Sequence[int] = (),
    systgroupidxs: Sequence[Sequence[int]] = (),
    param_groupidxs: Sequence[Sequence[int]] | None = None,
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    cw: np.ndarray | None = None,
    var_beta0: np.ndarray | None = None,
    mcstat_extra_var: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Traditional, grouped, and global impacts with active constraint faces held.

    Matches upstream ``Fitter._face_held_impacts_parms`` and
    ``Fitter.global_impacts_parms`` (tested in ``test_face_held_impacts.py``):
    - Every covariance entering traditional impacts is face-held (full ``cov_held``,
      stat block ``Z (Z^T W_stat Z)^-1 Z^T`` with ``W = H - Hc``, and per-group
      ``face_held_group_impact``).
    - Global impacts propagate global observables through ``cov_held``:
      ``impact_global[i, j] = cov_held[target_i, j] * sqrt(cw[j])`` with data-stat
      remainder ``sqrt(max(0, diag(C) - sum_j impact_global^2 - var_beta0))``.
    """
    H = np.asarray(hess, dtype=np.float64)
    C = np.asarray(cov_held, dtype=np.float64)
    n = H.shape[0]
    nmodel = npoi + npou
    nstat = nmodel + nsystnoconstraint
    floating = _normalize_floating_indices(n, floating_mask)
    stat_floating = floating[floating < nstat]

    has_faces = (
        jacobian_active is not None
        and np.asarray(jacobian_active).size > 0
        and np.asarray(jacobian_active).shape[0] > 0
    )
    A = (
        np.asarray(jacobian_active, dtype=np.float64).reshape(-1, n)
        if has_faces
        else np.zeros((0, n), dtype=np.float64)
    )
    Hc = (
        np.zeros((n, n), dtype=np.float64)
        if hess_constraints is None
        else np.asarray(hess_constraints, dtype=np.float64).reshape(n, n)
    )

    # Target rows: POIs followed by valid NOIs
    noi_arr = np.asarray(list(noiidxs), dtype=int)
    nsyst = n - nmodel
    valid_noi = (noi_arr >= 0) & (noi_arr < nsyst)
    target_indices = list(range(npoi)) + [
        nmodel + int(idx) for idx, ok in zip(noi_arr, valid_noi) if ok
    ]

    def gather_targets(arr: np.ndarray) -> np.ndarray:
        v_poi = arr[:npoi]
        if len(noi_arr) == 0:
            return v_poi
        safe = np.where(valid_noi, noi_arr, 0)
        v_noi = arr[nmodel:][safe]
        mask = valid_noi.astype(np.float64).reshape(
            (len(noi_arr),) + (1,) * (arr.ndim - 1)
        )
        return np.concatenate([v_poi, v_noi * mask], axis=0)

    # Traditional per-parameter impacts: C_ij / sqrt(C_jj) (Verus-verified kernel)
    v = gather_targets(C)
    impacts = np.asarray(_vk.constraint_traditional_impacts(_vk_f64(v), _vk_f64(np.diag(C))), dtype=np.float64)

    # Stat-block face-held covariances (with and without bin-by-bin stat)
    def _cov_stat(H_mat: np.ndarray | None) -> np.ndarray | None:
        if H_mat is None:
            return None
        if nstat == 0:
            return np.zeros((0, 0), dtype=np.float64)
        W_stat = np.asarray(H_mat, dtype=np.float64)[:nstat, :nstat] - Hc[:nstat, :nstat]
        if has_faces:
            return face_held_inverse(W_stat, A[:, :nstat], stat_floating, n=nstat)
        out_s = np.zeros((nstat, nstat), dtype=np.float64)
        inv_s = _chol_inv(W_stat[np.ix_(stat_floating, stat_floating)])
        if inv_s is None:
            raise ValueError("face_held_impacts: stat-block Hessian is not positive definite")
        out_s[np.ix_(stat_floating, stat_floating)] = inv_s
        return out_s

    cov_stat = _cov_stat(H)
    cov_stat_no_bbb = _cov_stat(hess_no_bbb)

    def _gather_stat_diag(mat: np.ndarray) -> np.ndarray:
        full_diag = np.zeros(n, dtype=np.float64)
        full_diag[: mat.shape[0]] = np.diag(mat)
        return gather_targets(full_diag)

    impacts_bbb_sq = None
    if cov_stat_no_bbb is not None and cov_stat is not None:
        impacts_data_stat = np.sqrt(np.maximum(_gather_stat_diag(cov_stat_no_bbb), 0.0))[:, None]
        impacts_bbb_sq = _gather_stat_diag(cov_stat - cov_stat_no_bbb)
        impacts_bbb = np.sqrt(np.maximum(impacts_bbb_sq, 0.0))[:, None]
        grouped_parts = [impacts_data_stat, impacts_bbb]
    else:
        impacts_data_stat = np.sqrt(np.maximum(_gather_stat_diag(cov_stat), 0.0))[:, None]  # type: ignore[arg-type]
        grouped_parts = [impacts_data_stat]

    def _group_impact(idxs: Sequence[int]) -> np.ndarray:
        g_idx = np.asarray(idxs, dtype=int)
        if len(g_idx) == 0:
            return np.zeros(v.shape[0], dtype=np.float64)
        if has_faces:
            return face_held_group_impact(C, v, g_idx, A, floating)
        vg = v[:, g_idx]
        Cgg = C[np.ix_(g_idx, g_idx)]
        sol = np.linalg.solve(Cgg, vg.T).T
        return np.asarray(_vk.group_impact_from_solve(_vk_f64(vg), _vk_f64(sol)), dtype=np.float64)

    if len(systgroupidxs):
        syst_cols = np.stack(
            [_group_impact([nmodel + int(i) for i in grp]) for grp in systgroupidxs],
            axis=1,
        )
        grouped_parts = [syst_cols] + grouped_parts

    if param_groupidxs:
        param_cols = [
            _group_impact([int(i) for i in grp])[:, None] for grp in param_groupidxs
        ]
        grouped_parts.extend(param_cols)

    if mcstat_extra_var is not None:
        var_debias = np.maximum(
            gather_targets(np.asarray(mcstat_extra_var, dtype=np.float64)), 0.0
        )
        bbb_var = impacts_bbb_sq if impacts_bbb_sq is not None else np.zeros_like(var_debias)
        sigma_mcstat = np.asarray(
            _vk.quadrature_sum_sigma(_vk_f64(var_debias), _vk_f64(bbb_var)),
            dtype=np.float64,
        )
        grouped_parts.append(np.sqrt(var_debias)[:, None])
        grouped_parts.append(sigma_mcstat[:, None])

    grouped = np.concatenate(grouped_parts, axis=1)

    result: dict[str, np.ndarray] = {
        "impacts": impacts,
        "grouped": grouped,
    }

    # Global impacts (when prior precision vector cw is provided; Verus-verified kernels)
    if cw is not None:
        cw_arr = np.asarray(cw, dtype=np.float64).reshape(n)
        v_j, cw_j = _vk_f64(v), _vk_f64(cw_arr)
        global_imp = np.asarray(_vk.global_impacts_x0(v_j, cw_j), dtype=np.float64)
        global_sq = np.square(global_imp)
        var_tot = gather_targets(np.diag(C))
        var_b0 = (
            np.zeros_like(var_tot)
            if var_beta0 is None
            else np.asarray(var_beta0, dtype=np.float64).reshape(var_tot.shape)
        )
        impacts_nobs = np.asarray(_vk.global_impacts_data_stat_rem(_vk_f64(var_tot), v_j, cw_j, _vk_f64(var_b0)), dtype=np.float64)[:, None]

        g_parts: list[np.ndarray] = []
        if len(systgroupidxs):
            s_cols = np.stack(
                [
                    np.asarray(
                        _vk.grouped_quadrature_impact(
                            _vk_f64(global_imp[:, [nmodel + int(i) for i in grp]])
                        ),
                        dtype=np.float64,
                    )
                    for grp in systgroupidxs
                ],
                axis=1,
            )
            g_parts.append(s_cols)
        g_parts.append(impacts_nobs)
        if var_beta0 is not None:
            g_parts.append(np.sqrt(np.maximum(var_b0, 0.0))[:, None])
        if param_groupidxs:
            for grp in param_groupidxs:
                g_parts.append(
                    np.asarray(
                        _vk.grouped_quadrature_impact(
                            _vk_f64(global_imp[:, [int(i) for i in grp]])
                        ),
                        dtype=np.float64,
                    )[:, None]
                )
        if mcstat_extra_var is not None:
            var_debias = np.maximum(
                gather_targets(np.asarray(mcstat_extra_var, dtype=np.float64)), 0.0
            )
            sigma_mcstat_g = np.asarray(
                _vk.quadrature_sum_sigma(
                    _vk_f64(var_debias),
                    _vk_f64(var_b0 if var_beta0 is not None else np.zeros_like(var_debias)),
                ),
                dtype=np.float64,
            )
            g_parts.append(np.sqrt(var_debias)[:, None])
            g_parts.append(sigma_mcstat_g[:, None])

        result["global"] = global_imp
        result["global_grouped"] = np.concatenate(g_parts, axis=1)

    return result


# =============================================================================
# Constrained trust-constr solver with warm-start & regularizer preservation
# =============================================================================


def solve_trust_constr(
    loss_fn: Callable[[jnp.ndarray], jnp.ndarray],
    x0: np.ndarray | Sequence[float],
    constraints: Constraint | Sequence[Constraint] | None = None,
    *,
    regularizers: Sequence[Callable[[jnp.ndarray], jnp.ndarray]] | None = None,
    method: str = "trust-constr",
    floating_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    to_physical: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    parms: Sequence[str] | None = None,
    warm_start: bool = False,
    warm_start_mode: str = "auto",
    gtol: float = 1e-10,
    xtol: float = 1e-10,
    barrier_tol: float = 1e-10,
    maxiter: int = 1000,
    initial_barrier_parameter: float | None = None,
    initial_barrier_tolerance: float | None = None,
    initial_tr_radius: float | None = None,
    max_release_rounds: int = WARM_RELEASE_ROUNDS,
    active_tol: float = 1e-5,
    compute_postfit: bool = True,
    compute_hessian: bool | None = None,
) -> dict[str, Any]:
    """Solve a constrained minimization problem with SciPy ``trust-constr`` and JAX AD.

    Features matching upstream ``rabbit`` 1:1:
    - Rejects non-constrained minimizers when hard constraints are supplied.
    - Preserves all ``regularizers`` in the objective alongside hard constraints.
    - Exact JAX ``value_and_grad``, ``hessp`` (forward-over-reverse HVP), constraint
      Jacobians, and weighted constraint Hessian-vector products.
    - Handles non-finite trial steps by returning ``(+inf, zeros)`` so the trust
      radius shrinks instead of NaN-stalling.
    - Warm-start mode (``warm_start=True`` under ``warm_start_mode="auto"`` or
      ``"on"``): sets consistent initial slacks, centres the initial barrier
      parameter on ``max_i mu_i * s_i``, detects releasing faces after a warm
      leg, takes a Newton release step along :func:`release_direction` with
      backtracking, and falls back to a cold release leg only if needed.
    """
    x_init = np.asarray(x0, dtype=np.float64).reshape(-1).copy()
    n = x_init.shape[0]
    fmask = _floating_bool_mask(n, floating_mask)
    fmask_jax = jnp.asarray(fmask)
    floating_idx = np.flatnonzero(fmask).astype(int)

    # Normalize constraints into a single CompositeConstraint (or None)
    if constraints is None:
        comp: CompositeConstraint | None = None
    elif isinstance(constraints, Constraint):
        comp = (
            constraints
            if isinstance(constraints, CompositeConstraint)
            else CompositeConstraint([constraints])
        )
    else:
        clist = list(constraints)
        comp = CompositeConstraint(clist) if clist else None

    has_constraints = comp is not None and len(comp.constraints) > 0
    validate_minimizer_method(method, has_constraints)

    if comp is not None and parms is not None:
        comp.set_layout(parms)

    reg_list = list(regularizers) if regularizers is not None else []
    phys_map = (lambda xv: xv) if to_physical is None else to_physical

    def total_loss_jax(x_raw: jnp.ndarray) -> jnp.ndarray:
        x_eff = jnp.where(fmask_jax, x_raw, jax.lax.stop_gradient(x_raw))
        val = jnp.asarray(loss_fn(x_eff), dtype=jnp.float64)
        if reg_list:
            x_phys = phys_map(x_eff)
            for reg in reg_list:
                val = val + jnp.asarray(reg(x_phys), dtype=jnp.float64)
        return val

    val_and_grad_jit = jax.jit(jax.value_and_grad(total_loss_jax))
    grad_fn = jax.grad(total_loss_jax)

    @jax.jit
    def hvp_jit(x_raw: jnp.ndarray, p_raw: jnp.ndarray) -> jnp.ndarray:
        p_eff = jnp.where(fmask_jax, p_raw, 0.0)
        _, hv = jax.jvp(grad_fn, (x_raw,), (p_eff,))
        return jnp.where(fmask_jax, hv, 0.0)

    def eval_loss_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = val_and_grad_jit(jnp.asarray(x_np, dtype=jnp.float64))
        vf = float(v)
        gnp = np.array(g, dtype=np.float64, copy=True).reshape(n)
        if not np.isfinite(vf) or not np.all(np.isfinite(gnp)):
            return float(np.inf), np.zeros(n, dtype=np.float64)
        gnp[~fmask] = 0.0
        return vf, gnp

    def eval_hessp(x_np: np.ndarray, p_np: np.ndarray) -> np.ndarray:
        hv = hvp_jit(
            jnp.asarray(x_np, dtype=jnp.float64),
            jnp.asarray(p_np, dtype=jnp.float64),
        )
        out = np.array(hv, dtype=np.float64, copy=True).reshape(n)
        out[~fmask] = 0.0
        return out

    # Constraint evaluators in raw coordinates (applying to_physical via JAX chain rule)
    def constr_values_raw(x_raw: jnp.ndarray) -> jnp.ndarray:
        assert comp is not None
        x_eff = jnp.where(fmask_jax, x_raw, jax.lax.stop_gradient(x_raw))
        return comp.values(phys_map(x_eff))

    if has_constraints and comp is not None:
        c_val_jit = jax.jit(constr_values_raw)
        c_jac_jit = jax.jit(jax.jacrev(constr_values_raw))

        @jax.jit
        def c_hvp_jit(
            x_raw: jnp.ndarray, v_raw: jnp.ndarray, p_raw: jnp.ndarray
        ) -> jnp.ndarray:
            p_eff = jnp.where(fmask_jax, p_raw, 0.0)
            g_wc = jax.grad(lambda xr: jnp.dot(v_raw, constr_values_raw(xr)))
            _, hv = jax.jvp(g_wc, (x_raw,), (p_eff,))
            return jnp.where(fmask_jax, hv, 0.0)

        def eval_c_val_jac(x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            xj = jnp.asarray(x_np, dtype=jnp.float64)
            cv = np.asarray(c_val_jit(xj), dtype=np.float64).reshape(-1)
            cj = np.array(c_jac_jit(xj), dtype=np.float64, copy=True).reshape(len(cv), n)
            cj[:, ~fmask] = 0.0
            return cv, cj

        def eval_c_hvp(
            x_np: np.ndarray, v_np: np.ndarray
        ) -> scipy.sparse.linalg.LinearOperator:
            xj = jnp.asarray(x_np, dtype=jnp.float64)
            vj = jnp.asarray(v_np, dtype=jnp.float64).reshape(-1)

            def mv(p: np.ndarray) -> np.ndarray:
                pj = jnp.asarray(np.asarray(p, dtype=np.float64).reshape(n), dtype=jnp.float64)
                out = np.array(c_hvp_jit(xj, vj, pj), dtype=np.float64, copy=True).reshape(n)
                out[~fmask] = 0.0
                return out

            return scipy.sparse.linalg.LinearOperator(
                (n, n), matvec=mv, rmatvec=mv, dtype=np.float64
            )

        def eval_c_hess(x_np: np.ndarray, v_np: np.ndarray) -> np.ndarray:
            if not np.any(v_np != 0.0):
                return np.zeros((n, n), dtype=np.float64)
            xj = jnp.asarray(x_np, dtype=jnp.float64)
            vj = jnp.asarray(v_np, dtype=jnp.float64).reshape(-1)
            H_c = np.array(
                jax.hessian(lambda xr: jnp.dot(vj, constr_values_raw(xr)))(xj),
                dtype=np.float64,
                copy=True,
            ).reshape(n, n)
            H_c = 0.5 * (H_c + H_c.T)
            H_c[~fmask, :] = 0.0
            H_c[:, ~fmask] = 0.0
            return H_c
    else:
        eval_c_val_jac = None  # type: ignore[assignment]
        eval_c_hvp = None  # type: ignore[assignment]
        eval_c_hess = None  # type: ignore[assignment]

    # Decide warm-start usage
    use_warm = False
    if has_constraints and warm_start_mode != "off":
        if warm_start_mode == "on" or (warm_start_mode == "auto" and warm_start):
            ok_ws, why_ws = scipy_supports_slack_override()
            if ok_ws:
                use_warm = True
            else:
                logger.warning(
                    f"[minimize] trust-constr warm start unavailable ({why_ws}); "
                    "starting from scipy's default interior-point start instead"
                )

    loss_history: list[float] = []
    total_nit = 0
    total_nfev = 0
    total_njev = 0
    total_nhev = 0
    last_res: Any = None
    last_live: np.ndarray | None = None
    x_curr = x_init.copy()

    def _run_leg(tc_start: str, warm_barrier: float | None = None) -> Any:
        nonlocal x_curr, total_nit, total_nfev, total_njev, total_nhev, last_res, last_live
        scipy_cons = []
        if has_constraints and comp is not None:
            scipy_cons, c_info = build_nonlinear_constraints(
                eval_c_val_jac,
                eval_c_hvp,
                x_curr,
                comp.lower,
                comp.upper,
                comp.labels,
                hold_feasible=(tc_start == "cold"),
            )
            last_live = c_info.get("live")

        opts: dict[str, Any] = {
            "gtol": float(gtol),
            "xtol": float(xtol),
            "barrier_tol": float(barrier_tol),
            "maxiter": int(maxiter),
        }
        if initial_barrier_parameter is not None:
            opts["initial_barrier_parameter"] = float(initial_barrier_parameter)
        if initial_barrier_tolerance is not None:
            opts["initial_barrier_tolerance"] = float(initial_barrier_tolerance)
        if initial_tr_radius is not None:
            opts["initial_tr_radius"] = float(initial_tr_radius)
        if tc_start == "warm" and warm_barrier is not None:
            opts.setdefault("initial_barrier_parameter", float(warm_barrier))
            opts.setdefault("initial_barrier_tolerance", float(warm_barrier))

        def cb(xk: np.ndarray, state: Any = None) -> None:
            if state is not None and hasattr(state, "fun"):
                loss_history.append(float(state.fun))
            else:
                v, _ = eval_loss_grad(xk)
                loss_history.append(v)

        ctx = (
            consistent_slacks(WARM_SLACK_FLOOR_REL * opts["initial_barrier_parameter"])
            if (tc_start == "warm" and len(scipy_cons) > 0)
            else contextlib.nullcontext()
        )
        with ctx:
            res = scipy.optimize.minimize(
                eval_loss_grad,
                x_curr,
                method=method,
                jac=True,
                hessp=eval_hessp,
                constraints=scipy_cons,
                options=opts,
                callback=cb,
            )
        x_curr = np.asarray(res.x, dtype=np.float64).copy()
        x_curr[~fmask] = x_init[~fmask]
        total_nit += int(getattr(res, "nit", 0) or 0)
        total_nfev += int(getattr(res, "nfev", 0) or 0)
        total_njev += int(getattr(res, "njev", 0) or 0)
        total_nhev += int(getattr(res, "nhev", 0) or 0)
        last_res = res
        return res

    def _release_step(max_halvings: int = 40) -> bool:
        nonlocal x_curr
        assert comp is not None and eval_c_val_jac is not None
        f0, g = eval_loss_grad(x_curr)
        c, J = eval_c_val_jac(x_curr)
        rows, side, _, _, bad = classify_near_rows(
            g, c, J, comp.lower, comp.upper, floating=floating_idx
        )
        if not np.any(bad):
            return False
        d = release_direction(J, rows[bad], side[bad], rows[~bad], floating=floating_idx)
        if d is None:
            return False
        slope = float(g @ d)
        if not slope < 0.0:
            return False
        hd = eval_hessp(x_curr, d)
        curv = float(np.dot(d, hd))
        t = float(
            _vk.constraint_release_step_size(
                _vk_f64(slope),
                _vk_f64(curv),
                _vk_f64(float(J[rows[bad][0]] @ d)),
            )
        )

        def violation(cv: np.ndarray) -> float:
            return float(np.max(_constraint_violation(cv, comp.lower, comp.upper)))

        v0 = violation(c)
        x_base = x_curr.copy()
        for _ in range(max_halvings):
            cand = x_base + t * d
            cand[~fmask] = x_init[~fmask]
            ft, _ = eval_loss_grad(cand)
            ct = np.asarray(c_val_jit(jnp.asarray(cand, dtype=jnp.float64)), dtype=np.float64).reshape(-1)
            if ft < f0 and violation(ct) <= v0:
                x_curr = cand
                loss_history.append(ft)
                return True
            t *= 0.5
        x_curr = x_base
        return False

    warm_info: dict[str, Any] | None = None
    if not use_warm:
        _run_leg("cold")
    else:
        assert comp is not None and eval_c_val_jac is not None
        warm_info = {"legs": [], "releasing": [], "barrier": None}
        for rnd in range(max_release_rounds + 1):
            _, g = eval_loss_grad(x_curr)
            c, J = eval_c_val_jac(x_curr)
            wb = centred_barrier(g, c, J, comp.lower, comp.upper, floating=floating_idx)
            if warm_info["barrier"] is None:
                warm_info["barrier"] = wb
            _run_leg("warm", warm_barrier=wb)
            warm_info["legs"].append("warm")
            _, g_after = eval_loss_grad(x_curr)
            c_after, J_after = eval_c_val_jac(x_curr)
            bad = releasing_rows(
                g_after, c_after, J_after, comp.lower, comp.upper, comp.labels,
                floating=floating_idx,
            )
            if not bad:
                break
            warm_info["releasing"].extend(lab for lab, _, _ in bad)
            if rnd == max_release_rounds or not _release_step():
                _run_leg("release")
                warm_info["legs"].append("release")
                break
            warm_info["legs"].append("release-step")

    # Final loss, gradient, optional dense Hessian, and optional postfit KKT analysis
    eff_compute_hessian = (
        bool(compute_postfit) if compute_hessian is None else bool(compute_hessian)
    )
    eff_compute_postfit = bool(compute_postfit) and eff_compute_hessian

    f_final, g_final = eval_loss_grad(x_curr)
    H_final: np.ndarray | None = None
    if eff_compute_hessian:
        H_final = np.array(
            jax.hessian(total_loss_jax)(jnp.asarray(x_curr, dtype=jnp.float64)),
            dtype=np.float64,
            copy=True,
        ).reshape(n, n)
        H_final = 0.5 * (H_final + H_final.T)
        H_final[~fmask, :] = 0.0
        H_final[:, ~fmask] = 0.0

    raw_opt = getattr(last_res, "optimality", None)
    optimality = (
        float(raw_opt)
        if raw_opt is not None
        else (float(np.max(np.abs(g_final))) if g_final.size else 0.0)
    )
    raw_bp = getattr(last_res, "barrier_parameter", None)
    barrier_parameter = float(raw_bp) if raw_bp is not None else float("nan")
    raw_bt = getattr(last_res, "barrier_tolerance", None)
    barrier_tolerance = float(raw_bt) if raw_bt is not None else float("nan")
    raw_tr = getattr(last_res, "tr_radius", None)
    tr_radius = float(raw_tr) if raw_tr is not None else float("nan")

    raw_v = getattr(last_res, "v", None)
    if raw_v is not None and len(raw_v) > 0:
        v_live = np.concatenate(
            [np.asarray(vi, dtype=np.float64).reshape(-1) for vi in raw_v]
        )
        if last_live is not None and v_live.size == int(np.count_nonzero(last_live)):
            multipliers = np.zeros(len(last_live), dtype=np.float64)
            multipliers[last_live] = v_live
        else:
            multipliers = v_live
    elif has_constraints and comp is not None:
        multipliers = np.zeros(len(comp.lower), dtype=np.float64)
    else:
        multipliers = np.zeros(0, dtype=np.float64)

    out: dict[str, Any] = {
        "method": str(method),
        "x": x_curr,
        "fun": f_final,
        "grad": g_final,
        "hess": H_final,
        "success": bool(getattr(last_res, "success", False)),
        "status": int(getattr(last_res, "status", -1)),
        "message": str(getattr(last_res, "message", "")),
        "nit": total_nit,
        "nfev": total_nfev,
        "njev": total_njev,
        "nhev": total_nhev,
        "optimality": optimality,
        "barrier_parameter": barrier_parameter,
        "barrier_tolerance": barrier_tolerance,
        "tr_radius": tr_radius,
        "multipliers": multipliers,
        "v": multipliers,
        "loss_history": loss_history,
        "constr_violation": float(getattr(last_res, "constr_violation", 0.0)),
    }
    if warm_info is not None:
        out["warm_start_legs"] = list(warm_info["legs"])
        out["warm_start_releasing"] = list(warm_info["releasing"])
        out["warm_start_barrier"] = float(warm_info["barrier"])

    if has_constraints and comp is not None and eval_c_val_jac is not None:
        c_final, J_final = eval_c_val_jac(x_curr)
        viol_final = float(np.max(_constraint_violation(c_final, comp.lower, comp.upper))) if len(c_final) else 0.0
        out.update(
            constr_violation=viol_final,
            constraint_values=c_final,
            constraint_jacobian=J_final,
            constraint_lower_bounds=comp.lower.copy(),
            constraint_upper_bounds=comp.upper.copy(),
            constraint_labels=list(comp.labels),
        )
        if eff_compute_postfit and H_final is not None:
            out["postfit"] = face_held_covariance(
                g_final,
                H_final,
                c_final,
                J_final,
                lambda v: eval_c_hess(x_curr, v),
                comp.lower,
                comp.upper,
                comp.labels,
                floating_mask=fmask,
                active_tol=active_tol,
            )

    return out


__all__ = [
    "CONSTRAINED_METHODS",
    "WEAKLY_BINDING_DNLL",
    "WARM_INITIAL_BARRIER",
    "WARM_BARRIER_RANGE",
    "WARM_SLACK_FLOOR_REL",
    "WARM_RELEASE_ROUNDS",
    "Constraint",
    "Constraints",
    "BoundsConstraint",
    "Bounds",
    "LinearConstraint",
    "NonlinearConstraint",
    "CompositeConstraint",
    "scipy_supports_slack_override",
    "consistent_slacks",
    "centred_barrier",
    "release_direction",
    "classify_near_rows",
    "releasing_rows",
    "validate_minimizer_method",
    "build_nonlinear_constraints",
    "face_tangent_basis",
    "face_held_inverse",
    "held_directions_in_group",
    "face_held_group_impact",
    "active_faces",
    "face_held_covariance",
    "face_held_impacts",
    "solve_trust_constr",
]
