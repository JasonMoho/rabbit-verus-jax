"""Canonical qualification receipts with dirty-worktree source identity and optional SSH signing."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from .contracts import CheckResult, Receipt, Verdict


@dataclass(frozen=True)
class _QualificationReceipt(Receipt):
    """Qualification receipt carrying explicit `unverified_backends` attestation."""

    unverified_backends: Sequence[str] = ()
from .paths import MONOREPO_SUBDIRS, framework_config, framework_root, repo_root

ROOT = repo_root()
FRAMEWORK_DIRS = MONOREPO_SUBDIRS

_VALID_VERDICTS = frozenset({"PASS", "FAIL", "ERROR", "INCONCLUSIVE", "MISSING_EVIDENCE"})


def _git_out(args: Sequence[str], cwd: Optional[Path] = None) -> str:
    try:
        r = subprocess.run(["git", *args], cwd=str(cwd or repo_root()), capture_output=True, text=True, check=True)
        return r.stdout.strip()
    except Exception:
        return "unknown"


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def combine_verdicts(checks: Sequence[CheckResult]) -> Verdict:
    """Combine check verdicts fail-closed: empty or unknown verdicts always yield ERROR."""
    if not checks:
        return "ERROR"
    vs = {c.verdict for c in checks}
    if not vs.issubset(_VALID_VERDICTS) or "ERROR" in vs:
        return "ERROR"
    if "FAIL" in vs:
        return "FAIL"
    if "INCONCLUSIVE" in vs:
        return "INCONCLUSIVE"
    if "MISSING_EVIDENCE" in vs:
        return "MISSING_EVIDENCE"
    return "PASS"


def compute_source_identity(
    root: Optional[Path] = None,
    fw_path: Optional[Path] = None,
) -> Tuple[str, str, str, bool]:
    """Return `(git_revision, framework_tree_hash, source_sha256, worktree_dirty)`.

    `source_sha256` hashes `HEAD` plus tracked diffs and untracked source files under `fw_path`
    (or `root`), so a dirty worktree can never masquerade as clean `HEAD` in a receipt.
    Fail-closed: a failed `git status` is treated as dirty; remote archives honor explicit
    `HEPQUAL_REMOTE_GIT_REV` / `HEPQUAL_REMOTE_SOURCE_SHA` / `HEPQUAL_REMOTE_ADVISORY`.
    """
    r = (root or repo_root()).resolve()
    rev = _git_out(["rev-parse", "HEAD"], cwd=r)
    rel_scope = ""
    if fw_path is not None:
        try:
            rel_p = fw_path.resolve().relative_to(r)
            rel_scope = "" if str(rel_p) in ("", ".") else str(rel_p)
        except ValueError:
            rel_scope = ""
    if rel_scope:
        fw_tree = _git_out(["rev-parse", f"HEAD:{rel_scope}"], cwd=r)
    else:
        fw_tree = _git_out(["rev-parse", "HEAD^{tree}"], cwd=r)

    rem_rev = os.environ.get("HEPQUAL_REMOTE_GIT_REV", "").strip()
    rem_sha = os.environ.get("HEPQUAL_REMOTE_SOURCE_SHA", "").strip()
    rem_adv = os.environ.get("HEPQUAL_REMOTE_ADVISORY", "").strip() == "1"
    if rev == "unknown" and rem_rev and rem_sha:
        return rem_rev, fw_tree, rem_sha, rem_adv

    status_args = ["git", "-C", str(r), "status", "--porcelain=v1", "--untracked-files=normal"]
    if rel_scope:
        status_args.extend(["--", rel_scope])
    st = subprocess.run(status_args, capture_output=True, text=True, check=False)
    if st.returncode != 0:
        # Fail closed: unable to verify clean git status -> mark dirty
        h = hashlib.sha256(f"rev={rev}\ntree={fw_tree}\nscope={rel_scope}\nstatus_rc={st.returncode}\n".encode("utf-8"))
        return rev, fw_tree, h.hexdigest(), True
    dirty_lines = [ln for ln in st.stdout.splitlines() if ln.strip()]
    dirty = bool(dirty_lines) or rem_adv

    h = hashlib.sha256()
    h.update(f"rev={rev}\ntree={fw_tree}\nscope={rel_scope}\ndirty={int(dirty)}\n".encode("utf-8"))
    if dirty_lines:
        diff_args = ["git", "-C", str(r), "diff", "HEAD"]
        if rel_scope:
            diff_args.extend(["--", rel_scope])
        dp = subprocess.run(diff_args, capture_output=True, check=False)
        h.update(b"DIFF\0")
        h.update(dp.stdout or b"")
        for ln in sorted(dirty_lines):
            if ln.startswith("?? "):
                up = r / ln[3:].strip()
                if up.is_file() and up.stat().st_size <= 8 * 1024 * 1024:
                    h.update(f"UNTRACKED:{ln[3:].strip()}\0".encode("utf-8"))
                    h.update(up.read_bytes())
    return rev, fw_tree, h.hexdigest(), dirty


def compute_policy_digest(
    framework: str,
    tier: str,
    target: str,
    *,
    root: Optional[Path] = None,
    policy_path: Optional[Path] = None,
    extra_policy: Optional[Dict[str, Any]] = None,
) -> str:
    """Hash actual policy file bytes and active thresholds into a deterministic 24-hex policy digest."""
    r = (root or repo_root()).resolve()
    h = hashlib.sha256()
    h.update(_canonical_json({"schema": 2, "framework": framework, "tier": tier, "target": target}))

    pkg_policies = Path(__file__).resolve().parent / "policies"
    candidates: list[tuple[str, Path]] = []

    if policy_path is not None:
        candidates.append(("explicit_policy", Path(policy_path).resolve()))
    else:
        cfg = framework_config(framework, root=r)
        if cfg is not None and cfg.policy:
            candidates.append(("manifest_policy", cfg.policy_path(r).resolve()))
        else:
            repo_pol_v = r / "verikon" / "policies" / f"{framework}.json"
            repo_pol_h = r / "hepqual" / "policies" / f"{framework}.json"
            if repo_pol_v.is_file():
                candidates.append(("repo_policy", repo_pol_v.resolve()))
            elif repo_pol_h.is_file():
                candidates.append(("repo_policy", repo_pol_h.resolve()))
            else:
                candidates.append(("pkg_policy", (pkg_policies / f"{framework}.json").resolve()))

    # Include shared FP-bounds and HLO-guard policy files so editing any tolerance/ceiling changes the digest
    for shared_name in ("fp_bounds.json", "hlo_guard.json"):
        repo_shared_v = r / "verikon" / "policies" / shared_name
        repo_shared_h = r / "hepqual" / "policies" / shared_name
        if repo_shared_v.is_file():
            shared_p = repo_shared_v
        elif repo_shared_h.is_file():
            shared_p = repo_shared_h
        else:
            shared_p = pkg_policies / shared_name
        candidates.append((f"shared:{shared_name}", shared_p.resolve()))

    # Include verikon.toml / hepqual.toml if present in repo
    for mf_name in ("verikon.toml", "hepqual.toml"):
        manifest_toml = r / mf_name
        if manifest_toml.is_file():
            candidates.append((f"manifest:{mf_name}", manifest_toml.resolve()))

    seen_paths: set[Path] = set()
    for label, p in candidates:
        if p in seen_paths:
            continue
        seen_paths.add(p)
        h.update(f"\0POLICY:{label}\0".encode("utf-8"))
        if p.is_file():
            h.update(p.read_bytes())
        else:
            h.update(b"<missing>")

    if extra_policy is not None:
        h.update(b"\0EXTRA_POLICY\0")
        h.update(_canonical_json(extra_policy))

    return h.hexdigest()[:24]


def build_receipt(
    *,
    framework: str,
    tier: str,
    target: str,
    hardware: Dict[str, Any],
    execution_configs: Sequence[Dict[str, Any]],
    checks: Sequence[CheckResult],
    limitations: Sequence[str] = (),
    unverified_backends: Sequence[str] = (),
    sign_key: Optional[Path] = None,
    policy_path: Optional[Path] = None,
    extra_policy: Optional[Dict[str, Any]] = None,
    root: Optional[Path] = None,
) -> Receipt:
    r = (root or repo_root()).resolve()
    fw_path = framework_root(framework, root=r)
    rev, fw_tree, source_sha256, worktree_dirty = compute_source_identity(r, fw_path)
    verdict = combine_verdicts(checks)

    policy_digest = compute_policy_digest(
        framework,
        tier,
        target,
        root=r,
        policy_path=policy_path,
        extra_policy=extra_policy,
    )

    lim_list = list(limitations)
    hw_bound = dict(hardware)
    rem_nonce = os.environ.get("HEPQUAL_REMOTE_NONCE", "").strip()
    if rem_nonce:
        hw_bound["hepqual_remote_nonce"] = rem_nonce
    if os.environ.get("HEPQUAL_REMOTE_ADVISORY", "").strip() == "1":
        hw_bound["hepqual_remote_advisory"] = True
        if not any("advisory" in x.lower() for x in lim_list):
            lim_list.append("Remote advisory run (dirty worktree; non-authoritative).")
    if worktree_dirty and not any("dirty worktree" in x.lower() for x in lim_list):
        lim_list.append("Executed on a dirty worktree (source_sha256 hashes uncommitted edits).")

    core_payload = {
        "schema": 1,
        "framework": framework,
        "tier": tier,
        "target": target,
        "verdict": verdict,
        "git_revision": rev,
        "framework_tree_hash": fw_tree,
        "source_sha256": source_sha256,
        "worktree_dirty": worktree_dirty,
        "policy_digest": policy_digest,
        "hardware": hw_bound,
        "toolchain": {
            "python": hardware.get("python", ""),
            "numpy": hardware.get("numpy", ""),
            "jax": hardware.get("jax", ""),
        },
        "execution_configs": list(execution_configs),
        "checks": [c.to_dict() for c in checks],
        "unverified_backends": list(unverified_backends),
        "limitations": lim_list,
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

    return _QualificationReceipt(
        **core_payload,
        receipt_sha256=digest,
        signature=sig,
    )


def save_receipt(receipt: Receipt, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)


def verify_receipt(
    path: Path,
    *,
    allowed_signers: Optional[Path] = None,
    signer_identity: str = "hepqual",
    expected_policy_digest: Optional[str] = None,
) -> bool:
    """Recompute the canonical sha256 integrity digest of a saved receipt (and verify policy digest / SSH signature if configured)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    recorded = str(data.get("receipt_sha256", ""))
    core = {k: v for k, v in data.items() if k not in ("receipt_sha256", "signature")}
    expected = hashlib.sha256(_canonical_json(core)).hexdigest()
    if recorded != expected or len(recorded) != 64:
        return False
    if expected_policy_digest is not None:
        if str(data.get("policy_digest", "")) != expected_policy_digest:
            return False
    if allowed_signers is not None:
        sig = data.get("signature")
        if not sig or not allowed_signers.is_file() or not shutil.which("ssh-keygen"):
            return False
        with tempfile.TemporaryDirectory(prefix="hepqual_vsig_") as tmp:
            p_sig = Path(tmp) / "receipt.sha256.sig"
            p_sig.write_text(str(sig), encoding="utf-8")
            proc = subprocess.run(
                [
                    "ssh-keygen",
                    "-Y",
                    "verify",
                    "-f",
                    str(allowed_signers),
                    "-I",
                    signer_identity,
                    "-n",
                    "hepqual-receipt",
                    "-s",
                    str(p_sig),
                ],
                input=recorded + "\n",
                capture_output=True,
                text=True,
                check=False,
            )
            return proc.returncode == 0
    return True
