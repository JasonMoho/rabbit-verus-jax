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
from .paths import repo_root
from .receipts import _canonical_json, _git_out, combine_verdicts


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


def capture_scenario_snapshot(
    spec: FrameworkSpec,
    target: Target,
    *,
    seed: int = 2026,
    n_steps: int = 3,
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
    traj = [q for q in spec.gen_trajectory(rng, case, max(2, int(n_steps))) if not (isinstance(q, tuple) and q[0] == "step")]

    sys_obj = spec.build(cfg, case)
    try:
        step_outputs: List[Dict[str, List[float]]] = []
        step_points: List[str] = []
        for si, q in enumerate(traj[:n_steps]):
            obs = sys_obj.observe(q)
            row: Dict[str, List[float]] = {}
            for k, v in sorted(obs.outputs.items()):
                arr = np.asarray(v, dtype=np.float64).ravel()
                row[str(k)] = [float(x) for x in arr.tolist()]
            step_outputs.append(row)
            step_points.append(_format_query_point(q, si))
        eff_cfg = dict(sys_obj.effective_config())
    finally:
        sys_obj.close()

    root = repo_root()
    return {
        "schema": 1,
        "framework": spec.name,
        "target": target.name,
        "size": size,
        "seed": int(seed),
        "n_steps": len(step_outputs),
        "git_revision": _git_out(["rev-parse", "HEAD"], cwd=root),
        "config": eff_cfg,
        "step_points": step_points,
        "steps": step_outputs,
    }


def compare_snapshots(
    base_snap: Mapping[str, Any],
    head_snap: Mapping[str, Any],
    *,
    framework: Optional[str] = None,
    base_rev: str = "",
    head_rev: str = "",
) -> Dict[str, Any]:
    """Compute signed max absolute and safe relative observable shifts between base and head snapshots."""
    fw = framework or str(head_snap.get("framework") or base_snap.get("framework") or "")
    b_steps = list(base_snap.get("steps", []))
    h_steps = list(head_snap.get("steps", []))
    h_points = list(head_snap.get("step_points", []))
    n_steps = min(len(b_steps), len(h_steps))

    per_obs: Dict[str, Dict[str, Any]] = {}
    checks: List[CheckResult] = []

    if n_steps == 0:
        checks.append(CheckResult("delta_steps", "MISSING_EVIDENCE", "No comparable scenario steps found"))
    else:
        obs_keys = sorted(set(b_steps[0].keys()) | set(h_steps[0].keys()))
        for ok in obs_keys:
            best_rel = 0.0
            best_abs = 0.0
            best_signed = 0.0
            best_loc = "step=0,idx=0"
            best_pt = h_points[0] if h_points else "step=0"
            shape_mismatch = False
            non_finite = False

            for si in range(n_steps):
                ba = np.asarray(b_steps[si].get(ok, []), dtype=np.float64)
                ha = np.asarray(h_steps[si].get(ok, []), dtype=np.float64)
                if ba.shape != ha.shape:
                    shape_mismatch = True
                    continue
                if ba.size == 0:
                    continue
                if not (np.all(np.isfinite(ba)) and np.all(np.isfinite(ha))):
                    non_finite = True
                    continue
                diff = ha - ba
                abs_d = np.abs(diff)
                denom = np.maximum(np.abs(ba), 1e-12)
                rel_d = abs_d / denom
                idx_r = int(np.argmax(rel_d))
                if float(rel_d[idx_r]) >= best_rel:
                    best_rel = float(rel_d[idx_r])
                    best_abs = float(abs_d[idx_r])
                    best_signed = float(diff[idx_r])
                    best_loc = f"step={si},idx={idx_r}"
                    best_pt = h_points[si] if si < len(h_points) else f"step={si}"

            per_obs[ok] = {
                "max_rel": best_rel,
                "max_abs": best_abs,
                "signed_at_max": best_signed,
                "location": best_loc,
                "point": best_pt,
                "identical": bool(best_abs == 0.0 and not shape_mismatch and not non_finite),
                "shape_mismatch": shape_mismatch,
                "non_finite": non_finite,
            }
            if non_finite or shape_mismatch:
                checks.append(
                    CheckResult(
                        f"delta:{ok}",
                        "FAIL",
                        f"Observable '{ok}' shape_mismatch={shape_mismatch}, non_finite={non_finite}",
                        per_obs[ok],
                    )
                )
            else:
                checks.append(
                    CheckResult(
                        f"delta:{ok}",
                        "PASS",
                        f"max_rel={best_rel:.2e}, max_abs={best_abs:.2e} ({best_signed:+.2e} at {best_loc})",
                        per_obs[ok],
                    )
                )

    verdict = combine_verdicts(checks)
    overall_rel = max((v["max_rel"] for v in per_obs.values()), default=0.0)
    overall_identical = bool(per_obs) and all(v["identical"] for v in per_obs.values())

    core_payload = {
        "schema": 1,
        "kind": "delta",
        "framework": fw,
        "target": str(head_snap.get("target", "cpu")),
        "base_revision": base_rev or str(base_snap.get("git_revision", "unknown")),
        "git_revision": head_rev or str(head_snap.get("git_revision", "unknown")),
        "verdict": verdict,
        "identical": overall_identical,
        "max_rel_shift": float(overall_rel),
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
    seed: int = 2026,
    n_steps: int = 3,
    size: str = "small",
) -> Dict[str, Any]:
    """Run pinned scenario on `base_rev` (via ephemeral git worktree) and `head_rev` and compute delta."""
    root = repo_root()
    head_sha = _git_out(["rev-parse", "HEAD" if head_rev == "WORKTREE" else head_rev], cwd=root)
    base_sha = _git_out(["rev-parse", base_rev], cwd=root)

    # Capture head snapshot directly from current checkout when head_rev == WORKTREE or HEAD
    head_snap = capture_scenario_snapshot(spec, target, seed=seed, n_steps=n_steps, size=size)

    if base_sha == head_sha and head_rev != "WORKTREE":
        return compare_snapshots(head_snap, head_snap, framework=spec.name, base_rev=base_sha, head_rev=head_sha)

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

    return compare_snapshots(base_snap, head_snap, framework=spec.name, base_rev=base_sha, head_rev=head_sha)
