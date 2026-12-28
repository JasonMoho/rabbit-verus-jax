"""Deterministic base-vs-head numerical delta (`hepqual delta`) for physicist PR reviews."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .contracts import CheckResult, FrameworkSpec, MissingArtifactError, Target
from .hardware import detect_hardware_fingerprint, target_matches_runtime
from .paths import framework_root, repo_root
from .receipts import _canonical_json, _git_out, combine_verdicts, compute_source_identity


def _format_query_point(q: Any, step_idx: int) -> str:
    """Format a trajectory query as a readable physical coordinate string."""
    if isinstance(q, Mapping):
        if "p" in q:
            arr = np.asarray(q["p"], dtype=np.float64).ravel()
            shown = ", ".join(f"{float(v):.3g}" for v in arr[:4])
            tail = ", …" if arr.size > 4 else ""
            return f"p=[{shown}{tail}]"
        if "seed" in q:
            return f"seed={q['seed']}"
        if "x" in q:
            return f"n_events={int(np.asarray(q['x']).size)}"
    return f"step={step_idx}"


def _query_digest(q: Any) -> str:
    """Return a stable short hash of a trajectory query so base/head query identity is verifiable."""
    if isinstance(q, Mapping):
        norm = {}
        for k, v in sorted(q.items()):
            if isinstance(v, np.ndarray):
                norm[str(k)] = {"shape": list(v.shape), "dtype": str(v.dtype), "values": v.ravel().tolist()}
            else:
                norm[str(k)] = v
        return hashlib.sha256(_canonical_json(norm)).hexdigest()[:16]
    return hashlib.sha256(_canonical_json(q)).hexdigest()[:16]


def capture_scenario_snapshot(
    spec: FrameworkSpec,
    target: Target,
    *,
    seed: int = 101,
    n_steps: int = 4,
    size: str = "small",
) -> Dict[str, Any]:
    """Run a pinned deterministic reference scenario for `spec` and return raw observable arrays."""
    hw = detect_hardware_fingerprint()
    ok_hw, hw_msg = target_matches_runtime(target, hw)
    if not ok_hw:
        raise MissingArtifactError(hw_msg)

    rng = np.random.default_rng(int(seed))
    case = spec.gen_case(rng, size)
    cfgs = list(spec.config_space(target))
    cfg = dict(cfgs[0]) if cfgs else {}
    traj = list(spec.gen_trajectory(rng, case, max(2, int(n_steps))))

    sys_obj = spec.build(cfg, case)
    try:
        step_outputs: List[Dict[str, List[float]]] = []
        step_shapes: List[Dict[str, List[int]]] = []
        step_dtypes: List[Dict[str, str]] = []
        step_points: List[str] = []
        step_query_digests: List[str] = []
        executed_step_commands: int = 0
        obs_idx = 0
        for item in traj:
            if isinstance(item, tuple) and len(item) == 2 and item[0] == "step":
                sys_obj.step(item[1])
                executed_step_commands += 1
                continue
            if obs_idx >= int(n_steps):
                break
            obs = sys_obj.observe(item)
            row: Dict[str, List[float]] = {}
            row_shapes: Dict[str, List[int]] = {}
            row_dtypes: Dict[str, str] = {}
            for k, v in sorted(obs.outputs.items()):
                raw_arr = np.asarray(v)
                row_shapes[str(k)] = [int(d) for d in raw_arr.shape]
                row_dtypes[str(k)] = str(raw_arr.dtype)
                arr_f64 = np.asarray(raw_arr, dtype=np.float64).ravel()
                row[str(k)] = [float(x) for x in arr_f64.tolist()]
            step_outputs.append(row)
            step_shapes.append(row_shapes)
            step_dtypes.append(row_dtypes)
            step_points.append(_format_query_point(item, obs_idx))
            step_query_digests.append(_query_digest(item))
            obs_idx += 1
        eff_cfg = dict(sys_obj.effective_config())
    finally:
        sys_obj.close()

    root = repo_root()
    fw_path = framework_root(spec.name, root=root)
    rev, _, _, worktree_dirty = compute_source_identity(root, fw_path)
    return {
        "schema": 2,
        "framework": spec.name,
        "target": target.name,
        "size": size,
        "seed": int(seed),
        "n_steps": len(step_outputs),
        "executed_step_commands": executed_step_commands,
        "git_revision": rev,
        "worktree_dirty": worktree_dirty,
        "config": eff_cfg,
        "step_points": step_points,
        "step_query_digests": step_query_digests,
        "step_shapes": step_shapes,
        "step_dtypes": step_dtypes,
        "steps": step_outputs,
    }


def _extract_step_shape_dtype(
    snap: Mapping[str, Any],
    step_idx: int,
    obs_key: str,
    raw_arr: np.ndarray,
) -> tuple[tuple[int, ...], str]:
    shapes_list = snap.get("step_shapes")
    dtypes_list = snap.get("step_dtypes")
    shape = tuple(int(d) for d in raw_arr.shape)
    dtype = str(raw_arr.dtype)
    if isinstance(shapes_list, list) and step_idx < len(shapes_list):
        sm = shapes_list[step_idx]
        if isinstance(sm, Mapping) and obs_key in sm:
            shape = tuple(int(d) for d in sm[obs_key])
    if isinstance(dtypes_list, list) and step_idx < len(dtypes_list):
        dm = dtypes_list[step_idx]
        if isinstance(dm, Mapping) and obs_key in dm:
            dtype = str(dm[obs_key])
    return shape, dtype


def compare_snapshots(
    base_snap: Mapping[str, Any],
    head_snap: Mapping[str, Any],
    *,
    framework: Optional[str] = None,
    base_rev: str = "",
    head_rev: str = "",
    worktree_dirty: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compute signed max absolute and safe relative observable shifts between base and head snapshots."""
    fw = framework or str(head_snap.get("framework") or base_snap.get("framework") or "")
    b_steps = list(base_snap.get("steps", []))
    h_steps = list(head_snap.get("steps", []))
    b_points = list(base_snap.get("step_points", []))
    h_points = list(head_snap.get("step_points", []))
    b_qdigs = list(base_snap.get("step_query_digests", []))
    h_qdigs = list(head_snap.get("step_query_digests", []))

    per_obs: Dict[str, Dict[str, Any]] = {}
    checks: List[CheckResult] = []

    # Verify effective configuration and scenario identity match between base and head
    if "config" in base_snap and "config" in head_snap:
        if base_snap.get("config") != head_snap.get("config"):
            checks.append(
                CheckResult(
                    "delta_config",
                    "FAIL",
                    f"Effective config mismatch: base={base_snap.get('config')!r} != head={head_snap.get('config')!r}",
                )
            )
    for meta_k in ("seed", "size", "target"):
        if meta_k in base_snap and meta_k in head_snap and base_snap.get(meta_k) != head_snap.get(meta_k):
            checks.append(
                CheckResult(
                    f"delta_meta:{meta_k}",
                    "FAIL",
                    f"Snapshot {meta_k} mismatch: base={base_snap.get(meta_k)!r} != head={head_snap.get(meta_k)!r}",
                )
            )

    if len(b_steps) == 0 and len(h_steps) == 0:
        checks.append(CheckResult("delta_steps", "MISSING_EVIDENCE", "No comparable scenario steps found"))
    elif len(b_steps) != len(h_steps):
        checks.append(
            CheckResult(
                "delta_steps",
                "FAIL",
                f"Trace length mismatch: base has {len(b_steps)} step(s), head has {len(h_steps)} step(s)",
                {"base_steps": len(b_steps), "head_steps": len(h_steps)},
            )
        )
    else:
        n_steps = len(b_steps)
        # Verify query identity across all steps when provided
        if b_points and h_points and b_points != h_points:
            checks.append(
                CheckResult(
                    "delta_queries",
                    "FAIL",
                    f"Query point mismatch between base and head snapshots: base={b_points!r} != head={h_points!r}",
                )
            )
        if b_qdigs and h_qdigs and b_qdigs != h_qdigs:
            checks.append(
                CheckResult(
                    "delta_query_digests",
                    "FAIL",
                    "Trajectory query digest mismatch between base and head snapshots",
                )
            )

        # Check exact observable key sets at EVERY step (not just step 0!)
        step_key_mismatches: List[str] = []
        all_obs_keys: set[str] = set()
        for si in range(n_steps):
            bk = set(b_steps[si].keys()) if isinstance(b_steps[si], Mapping) else set()
            hk = set(h_steps[si].keys()) if isinstance(h_steps[si], Mapping) else set()
            all_obs_keys |= bk | hk
            if bk != hk:
                missing_in_head = sorted(bk - hk)
                extra_in_head = sorted(hk - bk)
                step_key_mismatches.append(
                    f"step={si}(missing={missing_in_head}, extra={extra_in_head})"
                )

        if step_key_mismatches:
            checks.append(
                CheckResult(
                    "delta_observable_keys",
                    "FAIL",
                    f"Observable key mismatch across steps: {'; '.join(step_key_mismatches)}",
                    {"mismatches": step_key_mismatches},
                )
            )

        if not all_obs_keys:
            checks.append(
                CheckResult(
                    "delta_observables",
                    "FAIL",
                    f"Snapshot steps ({n_steps}) contain 0 observable keys (empty snapshot)",
                )
            )

        for ok in sorted(all_obs_keys):
            best_rel = 0.0
            best_rel_signed = 0.0
            best_rel_loc = "step=0,idx=0"
            best_rel_pt = h_points[0] if h_points else "step=0"
            seen_rel = False

            best_abs = 0.0
            best_abs_signed = 0.0
            best_abs_loc = "step=0,idx=0"
            best_abs_pt = h_points[0] if h_points else "step=0"
            seen_abs = False

            shape_mismatch = False
            dtype_mismatch = False
            key_missing = False
            non_finite = False
            empty_steps: List[int] = []
            elements_compared = 0

            for si in range(n_steps):
                in_b = isinstance(b_steps[si], Mapping) and ok in b_steps[si]
                in_h = isinstance(h_steps[si], Mapping) and ok in h_steps[si]
                if not (in_b and in_h):
                    key_missing = True
                    continue

                ba_raw = np.asarray(b_steps[si][ok])
                ha_raw = np.asarray(h_steps[si][ok])
                b_shape, b_dtype = _extract_step_shape_dtype(base_snap, si, ok, ba_raw)
                h_shape, h_dtype = _extract_step_shape_dtype(head_snap, si, ok, ha_raw)

                if ba_raw.shape != ha_raw.shape or b_shape != h_shape:
                    shape_mismatch = True
                    continue
                if b_dtype != h_dtype:
                    dtype_mismatch = True
                    continue

                ba = np.asarray(ba_raw, dtype=np.float64).ravel()
                ha = np.asarray(ha_raw, dtype=np.float64).ravel()
                if ba.size == 0:
                    empty_steps.append(si)
                    continue
                if not (np.all(np.isfinite(ba)) and np.all(np.isfinite(ha))):
                    non_finite = True
                    continue

                elements_compared += int(ba.size)
                diff = ha - ba
                abs_d = np.abs(diff)
                denom = np.maximum(np.abs(ba), 1e-12)
                rel_d = abs_d / denom

                idx_r = int(np.argmax(rel_d))
                val_r = float(rel_d[idx_r])
                if (not seen_rel) or val_r > best_rel:
                    seen_rel = True
                    best_rel = val_r
                    best_rel_signed = float(diff[idx_r])
                    best_rel_loc = f"step={si},idx={idx_r}"
                    best_rel_pt = h_points[si] if si < len(h_points) else f"step={si}"

                idx_a = int(np.argmax(abs_d))
                val_a = float(abs_d[idx_a])
                if (not seen_abs) or val_a > best_abs:
                    seen_abs = True
                    best_abs = val_a
                    best_abs_signed = float(diff[idx_a])
                    best_abs_loc = f"step={si},idx={idx_a}"
                    best_abs_pt = h_points[si] if si < len(h_points) else f"step={si}"

            empty_coverage = elements_compared == 0 and not (shape_mismatch or dtype_mismatch or key_missing or non_finite)
            is_identical = bool(
                elements_compared > 0
                and best_abs == 0.0
                and not shape_mismatch
                and not dtype_mismatch
                and not key_missing
                and not non_finite
            )
            per_obs[ok] = {
                "max_rel": best_rel,
                "max_abs": best_abs,
                "signed_at_max": best_rel_signed,
                "signed_at_max_abs": best_abs_signed,
                "location": best_rel_loc,
                "point": best_rel_pt,
                "max_abs_location": best_abs_loc,
                "max_abs_point": best_abs_pt,
                "identical": is_identical,
                "elements_compared": elements_compared,
                "empty_steps": empty_steps,
                "empty_coverage": empty_coverage,
                "shape_mismatch": shape_mismatch,
                "dtype_mismatch": dtype_mismatch,
                "key_missing": key_missing,
                "non_finite": non_finite,
            }
            if non_finite or shape_mismatch or dtype_mismatch or key_missing or empty_coverage:
                checks.append(
                    CheckResult(
                        f"delta:{ok}",
                        "FAIL",
                        (
                            f"Observable '{ok}' shape_mismatch={shape_mismatch}, dtype_mismatch={dtype_mismatch}, "
                            f"key_missing={key_missing}, non_finite={non_finite}, empty_coverage={empty_coverage}"
                        ),
                        per_obs[ok],
                    )
                )
            else:
                checks.append(
                    CheckResult(
                        f"delta:{ok}",
                        "PASS",
                        (
                            f"max_rel={best_rel:.2e} ({best_rel_signed:+.2e} at {best_rel_loc}), "
                            f"max_abs={best_abs:.2e} ({best_abs_signed:+.2e} at {best_abs_loc})"
                        ),
                        per_obs[ok],
                    )
                )

    verdict = combine_verdicts(checks)
    overall_rel = max((v["max_rel"] for v in per_obs.values()), default=0.0)
    overall_abs = max((v["max_abs"] for v in per_obs.values()), default=0.0)
    overall_identical = bool(per_obs) and verdict == "PASS" and all(v["identical"] for v in per_obs.values())

    if worktree_dirty is not None:
        eff_dirty = bool(worktree_dirty)
    elif isinstance(head_snap.get("worktree_dirty"), bool):
        eff_dirty = bool(head_snap["worktree_dirty"])
    else:
        root = repo_root()
        fw_path = framework_root(fw, root=root) if fw else None
        _, _, _, eff_dirty = compute_source_identity(root, fw_path)

    core_payload = {
        "schema": 2,
        "kind": "delta",
        "framework": fw,
        "target": str(head_snap.get("target", "cpu")),
        "base_revision": base_rev or str(base_snap.get("git_revision", "unknown")),
        "git_revision": head_rev or str(head_snap.get("git_revision", "unknown")),
        "worktree_dirty": eff_dirty,
        "verdict": verdict,
        "identical": overall_identical,
        "max_rel_shift": float(overall_rel),
        "max_abs_shift": float(overall_abs),
        "observables": per_obs,
        "checks": [c.to_dict() for c in checks],
        "limitations": [
            "Bounded synthetic scenario snapshot (not an end-to-end CMS W-mass fit)."
        ],
    }
    digest = hashlib.sha256(_canonical_json(core_payload)).hexdigest()
    return {**core_payload, "receipt_sha256": digest}


def run_git_delta(
    spec: FrameworkSpec,
    target: Target,
    *,
    base_rev: str,
    head_rev: str = "WORKTREE",
    seed: int = 101,
    n_steps: int = 4,
    size: str = "small",
) -> Dict[str, Any]:
    """Run pinned scenario on `base_rev` (via ephemeral git worktree) and `head_rev` and compute delta."""
    root = repo_root()
    actual_head_sha = _git_out(["rev-parse", "--verify", "HEAD^{commit}"], cwd=root)
    base_sha = _git_out(["rev-parse", "--verify", f"{base_rev}^{{commit}}"], cwd=root)
    if base_sha == "unknown":
        raise ValueError(f"Invalid base_rev '{base_rev}' in repository {root}")

    if head_rev == "WORKTREE":
        head_sha = actual_head_sha
    else:
        head_sha = _git_out(["rev-parse", "--verify", f"{head_rev}^{{commit}}"], cwd=root)
        if head_sha == "unknown":
            raise ValueError(f"Invalid head_rev '{head_rev}' in repository {root}")
        if head_sha != actual_head_sha:
            raise ValueError(
                f"Requested head_rev '{head_rev}' ({head_sha[:8]}) does not match checked-out HEAD "
                f"({actual_head_sha[:8]}); check out '{head_rev}' or use head_rev='WORKTREE'."
            )

    # Capture head snapshot directly from current checkout when head_rev == WORKTREE or matches HEAD
    head_snap = capture_scenario_snapshot(spec, target, seed=seed, n_steps=n_steps, size=size)

    head_dirty = bool(head_snap.get("worktree_dirty", True))

    if base_sha == head_sha and head_rev != "WORKTREE":
        return compare_snapshots(
            head_snap,
            head_snap,
            framework=spec.name,
            base_rev=base_sha,
            head_rev=head_sha,
            worktree_dirty=head_dirty,
        )

    with tempfile.TemporaryDirectory(prefix="hepqual_delta_base_") as td:
        wt = Path(td) / "base_wt"
        snap_out = Path(td) / "base_snap.json"
        add = subprocess.run(
            ["git", "-C", str(root), "worktree", "add", "--detach", str(wt), base_sha],
            capture_output=True,
            text=True,
            check=False,
        )
        if add.returncode != 0:
            raise RuntimeError(f"git worktree add failed for {base_rev}: {add.stderr.strip()}")
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "hepqual",
                    "delta",
                    spec.name,
                    "--target",
                    target.name,
                    "--snapshot-out",
                    str(snap_out),
                    "--seed",
                    str(seed),
                    "--steps",
                    str(n_steps),
                    "--size",
                    size,
                ],
                cwd=str(wt),
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if proc.returncode != 0 or not snap_out.is_file():
                # Fallback: if base revision predates `hepqual delta`, report honest MISSING_EVIDENCE
                chk = CheckResult(
                    "base_snapshot",
                    "MISSING_EVIDENCE",
                    f"Base revision {base_sha[:8]} could not produce a delta snapshot ({proc.stderr.strip()[:160]})",
                )
                core_payload = {
                    "schema": 1,
                    "kind": "delta",
                    "framework": spec.name,
                    "target": target.name,
                    "base_revision": base_sha,
                    "git_revision": head_sha,
                    "worktree_dirty": head_dirty,
                    "verdict": "MISSING_EVIDENCE",
                    "identical": False,
                    "max_rel_shift": None,
                    "observables": {},
                    "checks": [chk.to_dict()],
                    "limitations": [chk.detail],
                }
                digest = hashlib.sha256(_canonical_json(core_payload)).hexdigest()
                return {**core_payload, "receipt_sha256": digest}
            base_snap = json.loads(snap_out.read_text(encoding="utf-8"))
        finally:
            subprocess.run(
                ["git", "-C", str(root), "worktree", "remove", "--force", str(wt)],
                capture_output=True,
                check=False,
            )

    return compare_snapshots(
        base_snap,
        head_snap,
        framework=spec.name,
        base_rev=base_sha,
        head_rev=head_sha,
        worktree_dirty=head_dirty,
    )
