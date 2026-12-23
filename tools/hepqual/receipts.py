"""Tamper-evident canonical qualification receipts (sha256 + optional ssh-keygen -Y sign)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .contracts import CheckResult, Receipt, Verdict
from .paths import MONOREPO_SUBDIRS, framework_root, repo_root

ROOT = repo_root()
FRAMEWORK_DIRS = MONOREPO_SUBDIRS


def _git_out(args: Sequence[str], cwd: Optional[Path] = None) -> str:
    try:
        r = subprocess.run(["git", *args], cwd=str(cwd or repo_root()), capture_output=True, text=True, check=True)
        return r.stdout.strip()
    except Exception:
        return "unknown"


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def combine_verdicts(checks: Sequence[CheckResult]) -> Verdict:
    vs = {c.verdict for c in checks}
    if "FAIL" in vs:
        return "FAIL"
    if "INCONCLUSIVE" in vs:
        return "INCONCLUSIVE"
    if "MISSING_EVIDENCE" in vs:
        return "MISSING_EVIDENCE"
    return "PASS"


def build_receipt(
    *,
    framework: str,
    tier: str,
    target: str,
    hardware: Dict[str, Any],
    execution_configs: Sequence[Dict[str, Any]],
    checks: Sequence[CheckResult],
    limitations: Sequence[str] = (),
    sign_key: Optional[Path] = None,
) -> Receipt:
    root = repo_root()
    rev = _git_out(["rev-parse", "HEAD"], cwd=root)
    fw_path = framework_root(framework)
    if fw_path is not None and fw_path == root:
        fw_tree = _git_out(["rev-parse", "HEAD^{tree}"], cwd=root)
    else:
        fw_rel = FRAMEWORK_DIRS.get(framework, "")
        fw_tree = _git_out(["rev-parse", f"HEAD:{fw_rel}"], cwd=root) if fw_rel else "unknown"
    verdict = combine_verdicts(checks)

    policy_blob = _canonical_json({"framework": framework, "tier": tier, "target": target})
    policy_digest = hashlib.sha256(policy_blob).hexdigest()[:24]

    core_payload = {
        "schema": 1,
        "framework": framework,
        "tier": tier,
        "target": target,
        "verdict": verdict,
        "git_revision": rev,
        "framework_tree_hash": fw_tree,
        "policy_digest": policy_digest,
        "hardware": hardware,
        "toolchain": {
            "python": hardware.get("python", ""),
            "numpy": hardware.get("numpy", ""),
            "jax": hardware.get("jax", ""),
        },
        "execution_configs": list(execution_configs),
        "checks": [c.to_dict() for c in checks],
        "limitations": list(limitations),
    }
    digest = hashlib.sha256(_canonical_json(core_payload)).hexdigest()

    sig: Optional[str] = None
    if sign_key is not None and sign_key.is_file() and shutil.which("ssh-keygen"):
        with tempfile.TemporaryDirectory(prefix="hepqual_sig_") as tmp:
            p_in = Path(tmp) / "receipt.sha256"
            p_in.write_text(digest + "\n", encoding="utf-8")
            proc = subprocess.run(
                ["ssh-keygen", "-Y", "sign", "-f", str(sign_key), "-n", "hepqual-receipt", str(p_in)],
                capture_output=True,
                text=True,
            )
            sig_file = Path(str(p_in) + ".sig")
            if proc.returncode == 0 and sig_file.is_file():
                sig = sig_file.read_text(encoding="utf-8")

    return Receipt(
        **core_payload,
        receipt_sha256=digest,
        signature=sig,
    )


def save_receipt(receipt: Receipt, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)


def verify_receipt(path: Path) -> bool:
    """Recompute the canonical sha256 digest of a saved receipt and confirm it matches."""
    data = json.loads(path.read_text(encoding="utf-8"))
    recorded = str(data.get("receipt_sha256", ""))
    core = {k: v for k, v in data.items() if k not in ("receipt_sha256", "signature")}
    expected = hashlib.sha256(_canonical_json(core)).hexdigest()
    return recorded == expected and len(recorded) == 64
