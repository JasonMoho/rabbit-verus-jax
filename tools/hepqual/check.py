"""Unified single-command PR gate runner (`python -m hepqual check`) for local dev and CI.

Runs the exact ordered verification loop in one command:
  1. Verus proof check & native build (from `hepqual.toml` when Rust/Verus changed, unless `--skip-build`)
  2. Architectural, precision, translation, and AD-NaN guards (`hepqual guard --ad-fuzz`)
  3. Physics qualification (`hepqual run`)
  4. Deterministic structural work budgets (`hepqual bench --mode structural`)
  5. Base-vs-head numerical delta (`hepqual delta`, writing an explicit `ERROR` receipt on crash—never swallowed)
  6. Zero-drift verification docs check (`hepqual docs --check`)
  7. Unified 3-row GitHub PR Review Card (`hepqual review`)
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .adapters import load_adapters
from .audit import audit_directory, check_docs_tree, load_parity_report
from .contracts import Target
from .delta import run_git_delta
from .guards import run_all_guards
from .paths import active_manifest, detect_standalone_framework, framework_config, framework_root, repo_root
from .perf import run_structural_perf
from .receipts import _git_out, combine_verdicts, save_receipt
from .review import _affected_frameworks, _git_changed_files, build_review_manifest, render_compact_card


def _select_frameworks(repo: Path, requested: str, base: str, head: str) -> List[str]:
    adapters = load_adapters()
    standalone = detect_standalone_framework(repo)
    if requested not in ("auto", "all"):
        return [requested]
    if standalone is not None:
        return [standalone]
    if requested == "all":
        m = active_manifest(repo)
        return list(m.frameworks.keys()) if m is not None else list(adapters.keys())
    changed = _git_changed_files(repo, base, head)
    touched = _affected_frameworks(repo, changed)
    if touched:
        return touched
    m = active_manifest(repo)
    return list(m.frameworks.keys()) if m is not None else list(adapters.keys())


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_unified_check(
    *,
    framework: str = "auto",
    base: str = "HEAD",
    head: str = "WORKTREE",
    target: Target = Target(name="cpu", platform="cpu"),
    tier: str = "pr",
    seeds: Sequence[int] = (101, 202),
    n_steps: int = 6,
    out_dir: Optional[Path] = None,
    run_build: bool = False,
    skip_delta: bool = False,
    skip_docs: bool = False,
    include_ad_fuzz: bool = True,
    require_evidence: bool = False,
) -> Dict[str, Any]:
    """Execute the full `hepqual` verification loop and return the aggregated review manifest + markdown."""
    from .cli import qualify_framework

    repo = repo_root()
    adapters = load_adapters()
    fws = _select_frameworks(repo, framework, base, head)
    head_sha = _git_out(["rev-parse", "HEAD" if head == "WORKTREE" else head], cwd=repo) or "unknown"
    changed = _git_changed_files(repo, base, head)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="hepqual_check_") if out_dir is None else None
    ev_dir = out_dir.resolve() if out_dir is not None else Path(tmp_ctx.name)
    ev_dir.mkdir(parents=True, exist_ok=True)

    docs_drift: Dict[str, List[str]] = {}
    step_verdicts: Dict[str, Dict[str, str]] = {}

    try:
        for fw in fws:
            step_verdicts[fw] = {}
            cfg = framework_config(fw, root=repo)
            fw_dir = framework_root(fw, root=repo)

            # 1. Optional Verus build & proof verification (when requested or in CI)
            if run_build and cfg is not None and cfg.build_cmd:
                proc = subprocess.run(cfg.build_cmd, shell=True, cwd=str(repo), capture_output=True, text=True, check=False)
                vb = {
                    "schema": 1,
                    "kind": "verus_build",
                    "framework": fw,
                    "git_revision": head_sha,
                    "verdict": "PASS" if proc.returncode == 0 else "FAIL",
                    "detail": "Verus proofs & native build succeeded" if proc.returncode == 0 else f"Build exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[-240:]}",
                }
                _write_json(ev_dir / f"verus_status_{fw}.json", vb)
                step_verdicts[fw]["verus_build"] = vb["verdict"]
                if proc.returncode != 0:
                    continue

            # 2. Architectural, translation, precision, and AD-NaN guards
            use_fuzz = bool(include_ad_fuzz and (cfg.ad_fuzz if cfg is not None else fw in ("scetlib", "rabbit")))
            g_checks = run_all_guards(framework=fw, include_ad_fuzz=use_fuzz)
            g_verdict = combine_verdicts(g_checks)
            _write_json(ev_dir / f"guard_{fw}.json", {
                "framework": fw,
                "verdict": g_verdict,
                "checks": [c.to_dict() for c in g_checks],
            })
            step_verdicts[fw]["guard"] = g_verdict

            # 3. Physics qualification (`hepqual run`)
            if fw in adapters:
                qrec = qualify_framework(adapters[fw], target, tier=tier, seeds=seeds, n_steps=n_steps)
                save_receipt(qrec, ev_dir / f"qual_{fw}.json")
                step_verdicts[fw]["qualification"] = qrec.verdict

                # 4. Deterministic structural performance (`hepqual bench --mode structural`)
                sprof = run_structural_perf(
                    adapters[fw],
                    target,
                    tier=tier,
                    qualification_sha256=str(qrec.receipt_sha256) if qrec.verdict == "PASS" else "",
                )
                save_receipt(sprof, ev_dir / f"perf_{fw}.json")  # type: ignore[arg-type]
                step_verdicts[fw]["structural"] = sprof.verdict

                # 5. Base-vs-head numerical delta (fail-closed ERROR receipt on exception)
                if not skip_delta and changed:
                    try:
                        drep = run_git_delta(adapters[fw], target, base_rev=base, head_rev=head, seed=101, n_steps=4, size="small")
                    except Exception as exc:
                        drep = {
                            "schema": 1,
                            "kind": "delta",
                            "framework": fw,
                            "git_revision": head_sha,
                            "verdict": "ERROR",
                            "detail": f"hepqual delta failed: {exc}",
                        }
                    _write_json(ev_dir / f"delta_{fw}.json", drep)
                    step_verdicts[fw]["delta"] = str(drep.get("verdict", "ERROR"))

            # 6. Zero-drift verification docs check
            if not skip_docs and fw_dir is not None and cfg is not None:
                docs_path = cfg.docs_path(repo)
                if docs_path.is_dir():
                    aud = audit_directory(fw_dir, collect_witnesses=True)
                    parity = load_parity_report(fw_dir, explicit_path=cfg.parity_path(repo))
                    drifts = check_docs_tree(aud, docs_path, title=cfg.title, parity_report=parity)
                    if drifts:
                        docs_drift[fw] = drifts
                        step_verdicts[fw]["docs"] = "FAIL"
                    else:
                        step_verdicts[fw]["docs"] = "PASS"

        # 7. Aggregate into unified 3-row PR review manifest
        manifest = build_review_manifest(repo, base, head, evidence_dir=ev_dir, require_evidence=require_evidence)
        for fw, drifts in docs_drift.items():
            manifest["findings"].append({
                "severity": "BLOCKED",
                "kind": "docs_drift",
                "target": fw,
                "detail": f"Verification docs drifted ({len(drifts)} file(s)); run `python -m hepqual docs {fw} --write`",
            })
            manifest["decision"] = "BLOCKED"
            manifest["ci_blocked"] = True
        manifest["step_verdicts"] = step_verdicts
        card_md = render_compact_card(manifest)
        return {
            "manifest": manifest,
            "markdown": card_md,
            "evidence_dir": str(ev_dir) if out_dir is not None else "",
            "frameworks": fws,
            "step_verdicts": step_verdicts,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
