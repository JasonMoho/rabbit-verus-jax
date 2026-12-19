"""AUTO-GENERATED FROM VERUS-VERIFIED DISPATCH & VRAM BUDGET PROOFS — DO NOT EDIT BY HAND.

Generated deterministically by `verus_jax` (`emit_rabbit_jax --out-dispatch`).
1-to-1 mirror of Verus-verified modules:
  - `verus/src/dispatch.rs`: Typed CLI / Fit-Plan Dispatch State Machine (Zero Silent Fallbacks)
  - `verus/src/vram_budget.rs`: GPU VRAM Working-Set Budget Proofs & Chunk-Size Calculators
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CovMode(str, Enum):
    OBSERVED = "observed"
    FISHER = "fisher"
    SANDWICH = "sandwich"


class DebiasMode(str, Enum):
    NONE = "none"
    CONTINUOUS_M = "continuousM"
    KFOLD = "kfold"


class DebiasCovMode(str, Enum):
    CURVATURE = "curvature"
    SANDWICH = "sandwich"
    DATA_PROPAGATED = "dataPropagated"


class GlobalImpactsOutcome(str, Enum):
    DISABLED = "disabled"
    COMPUTED = "computed"
    HARD_ERROR = "hard_error"


class SnapshotRestoreMode(str, Enum):
    NONE = "none"
    PARAMS_ONLY_RECOMPUTE_COV = "params_only_recompute_cov"
    PARAMS_AND_COV_REUSE = "params_and_cov_reuse"


@dataclass(frozen=True)
class FitDispatchRequest:
    cov_mode: CovMode
    debias_mode: DebiasMode
    debias_cov_mode: DebiasCovMode
    has_folds: bool
    has_mcstat_m: bool
    want_global_impacts: bool
    global_impacts_ok: bool
    has_external_postfit: bool
    external_has_cov: bool
    no_fit: bool
    prefit_only: bool
    no_hessian: bool
    no_edm: bool
    is_asimov: bool


@dataclass(frozen=True)
class FitDispatchPlan:
    effective_cov_mode: CovMode
    use_kfold_objective: bool
    debias_active: bool
    use_sandwich_cov: bool
    run_minimize: bool
    restore_snapshot: SnapshotRestoreMode
    recompute_cov: bool
    global_impacts_outcome: GlobalImpactsOutcome
    abort_on_global_impacts_failure: bool


def build_fit_dispatch_plan(req: FitDispatchRequest) -> FitDispatchPlan:
    """Verus-verified fit dispatch planner enforcing zero silent fallbacks."""
    use_kfold_objective = (req.debias_mode == DebiasMode.KFOLD) and bool(req.has_folds)
    use_cont_m = (req.debias_mode == DebiasMode.CONTINUOUS_M) and bool(req.has_mcstat_m)
    debias_active = use_kfold_objective or use_cont_m

    is_sandwich_cov_mode = req.cov_mode == CovMode.SANDWICH
    if is_sandwich_cov_mode:
        effective_cov_mode = CovMode.SANDWICH
    elif req.is_asimov and debias_active:
        effective_cov_mode = CovMode.FISHER
    else:
        effective_cov_mode = req.cov_mode

    use_sandwich_cov = is_sandwich_cov_mode or (
        debias_active and (req.debias_cov_mode == DebiasCovMode.SANDWICH)
    )

    run_minimize = (not req.prefit_only) and (not req.no_fit)

    if not req.has_external_postfit:
        restore_snapshot = SnapshotRestoreMode.NONE
    elif req.external_has_cov:
        restore_snapshot = SnapshotRestoreMode.PARAMS_AND_COV_REUSE
    else:
        restore_snapshot = SnapshotRestoreMode.PARAMS_ONLY_RECOMPUTE_COV

    if req.prefit_only or req.no_hessian or req.no_edm:
        recompute_cov = False
    elif not req.no_fit:
        recompute_cov = True
    else:
        recompute_cov = (not req.has_external_postfit) or (not req.external_has_cov)

    if not req.want_global_impacts:
        global_impacts_outcome = GlobalImpactsOutcome.DISABLED
        abort_on_global_impacts_failure = False
    elif req.global_impacts_ok:
        global_impacts_outcome = GlobalImpactsOutcome.COMPUTED
        abort_on_global_impacts_failure = False
    else:
        global_impacts_outcome = GlobalImpactsOutcome.HARD_ERROR
        abort_on_global_impacts_failure = True

    return FitDispatchPlan(
        effective_cov_mode=effective_cov_mode,
        use_kfold_objective=use_kfold_objective,
        debias_active=debias_active,
        use_sandwich_cov=use_sandwich_cov,
        run_minimize=run_minimize,
        restore_snapshot=restore_snapshot,
        recompute_cov=recompute_cov,
        global_impacts_outcome=global_impacts_outcome,
        abort_on_global_impacts_failure=abort_on_global_impacts_failure,
    )


def _choose_chunk_within_budget(
    n_items: int,
    bytes_per_item: int,
    vram_budget_bytes: int,
    max_chunk: int,
) -> int:
    n_i = int(n_items)
    bpi = int(bytes_per_item)
    bud = int(vram_budget_bytes)
    mc = int(max_chunk)
    if n_i <= 0 or bpi <= 0 or mc <= 0:
        raise ValueError(f"Invalid budget arguments: n_items={n_i}, bytes_per_item={bpi}, max_chunk={mc}")
    if bud < bpi:
        raise ValueError(f"vram_budget_bytes ({bud}) < bytes_per_item ({bpi})")
    q = bud // bpi
    lim = n_i if n_i <= mc else mc
    return q if q <= lim else lim


def choose_fold_chunk_size(
    total_bins: int,
    bytes_per_bin: int,
    vram_budget_bytes: int,
    max_chunk: int,
) -> int:
    """Verus-verified chunk size for fold template processing (`chunk * bytes_per_bin <= budget`)."""
    return _choose_chunk_within_budget(total_bins, bytes_per_bin, vram_budget_bytes, max_chunk)


def choose_fold_chunk_size_safe(
    total_bins: int,
    bytes_per_bin: int,
    vram_budget_bytes: int,
    max_chunk: int,
) -> int:
    """Total wrapper degrading to 1 if `vram_budget_bytes < bytes_per_bin`."""
    if int(vram_budget_bytes) < int(bytes_per_bin):
        return 1
    return choose_fold_chunk_size(total_bins, bytes_per_bin, vram_budget_bytes, max_chunk)


def choose_hessian_batch_size(
    n_active: int,
    bytes_per_dir: int,
    vram_budget_bytes: int,
    cap: int,
) -> int:
    """Verus-verified HVP Hessian batch size (`batch * bytes_per_dir <= vram_budget_bytes`)."""
    return _choose_chunk_within_budget(n_active, bytes_per_dir, vram_budget_bytes, cap)


def choose_hessian_batch_size_safe(
    n_active: int,
    bytes_per_dir: int,
    vram_budget_bytes: int,
    cap: int,
) -> int:
    """Total wrapper degrading to 1 if `vram_budget_bytes < bytes_per_dir`."""
    if int(vram_budget_bytes) < int(bytes_per_dir):
        return 1
    return choose_hessian_batch_size(n_active, bytes_per_dir, vram_budget_bytes, cap)


def choose_global_impacts_chunk_size(
    n_targets: int,
    bytes_per_target: int,
    vram_budget_bytes: int,
    max_chunk: int,
) -> int:
    """Verus-verified JVP global-impacts chunk size (`chunk * bytes_per_target <= budget`)."""
    return _choose_chunk_within_budget(n_targets, bytes_per_target, vram_budget_bytes, max_chunk)


def choose_global_impacts_chunk_size_safe(
    n_targets: int,
    bytes_per_target: int,
    vram_budget_bytes: int,
    max_chunk: int,
) -> int:
    """Total wrapper degrading to 1 if `vram_budget_bytes < bytes_per_target`."""
    if int(vram_budget_bytes) < int(bytes_per_target):
        return 1
    return choose_global_impacts_chunk_size(n_targets, bytes_per_target, vram_budget_bytes, max_chunk)


class CovInversionMethod(str, Enum):
    CHOLESKY = "cholesky"
    LU_FALLBACK = "lu_fallback"
    PINV_FALLBACK = "pinv_fallback"


def select_cov_inversion(
    is_symmetric_pd_candidate: bool,
    cholesky_ok: bool,
    lu_ok: bool,
) -> CovInversionMethod:
    """Verus-verified Cholesky-first symmetric-PD covariance inversion dispatch."""
    if bool(is_symmetric_pd_candidate) and bool(cholesky_ok):
        return CovInversionMethod.CHOLESKY
    if bool(lu_ok):
        return CovInversionMethod.LU_FALLBACK
    return CovInversionMethod.PINV_FALLBACK


class ColKind(str, Enum):
    ZERO = "zero"
    SPARSE = "sparse"
    DENSE = "dense"


def classify_column(
    col_nnz: int,
    n_rows: int,
    thresh_num: int = 1,
    thresh_den: int = 4,
) -> ColKind:
    """Verus-verified column tri-partition classifier (Zero / Sparse / Dense)."""
    nnz = int(col_nnz)
    nr = int(n_rows)
    tn = int(thresh_num)
    td = int(thresh_den)
    if nr <= 0 or td <= 0 or tn < 0 or tn > td:
        raise ValueError(f"Invalid classify_column args: n_rows={nr}, thresh={tn}/{td}")
    if nnz <= 0:
        return ColKind.ZERO
    if nnz * td > nr * tn:
        return ColKind.DENSE
    return ColKind.SPARSE


def partition_columns(
    col_nnz: list[int] | tuple[int, ...],
    n_rows: int,
    thresh_num: int = 1,
    thresh_den: int = 4,
) -> tuple[list[int], list[int], int]:
    """Verus-verified strictly-sorted, pairwise-disjoint column tri-partition."""
    dense_cols: list[int] = []
    sparse_cols: list[int] = []
    zero_count = 0
    for j, nnz in enumerate(col_nnz):
        kind = classify_column(int(nnz), n_rows, thresh_num, thresh_den)
        if kind == ColKind.ZERO:
            zero_count += 1
        elif kind == ColKind.DENSE:
            dense_cols.append(j)
        else:
            sparse_cols.append(j)
    return dense_cols, sparse_cols, zero_count


def should_use_hybrid_logk(
    dense_bytes: int,
    hybrid_bytes: int,
    min_dense_bytes: int = 2 * 1024 * 1024,
    savings_num: int = 3,
    savings_den: int = 4,
) -> bool:
    """Verus-verified memory-savings gate for hybrid dense+sparse `logk` compression."""
    db = int(dense_bytes)
    hb = int(hybrid_bytes)
    mb = int(min_dense_bytes)
    sn = int(savings_num)
    sd = int(savings_den)
    if sd <= 0 or sn < 0 or sn > sd:
        raise ValueError(f"Invalid savings ratio: {sn}/{sd}")
    if db < mb:
        return False
    return hb * sd <= db * sn


__all__ = [
    "CovMode",
    "DebiasMode",
    "DebiasCovMode",
    "GlobalImpactsOutcome",
    "SnapshotRestoreMode",
    "CovInversionMethod",
    "ColKind",
    "FitDispatchRequest",
    "FitDispatchPlan",
    "build_fit_dispatch_plan",
    "select_cov_inversion",
    "classify_column",
    "partition_columns",
    "should_use_hybrid_logk",
    "choose_fold_chunk_size",
    "choose_fold_chunk_size_safe",
    "choose_hessian_batch_size",
    "choose_hessian_batch_size_safe",
    "choose_global_impacts_chunk_size",
    "choose_global_impacts_chunk_size_safe",
]
