"""Thin, hardware- and stack-agnostic remote execution transport for `hepqual`.

Design principles (fail-closed, zero cluster-policy violations):
  - Remote definitions live ONLY in user-owned local config (`~/.config/hepqual/local.toml`,
    `~/.config/hepqual/remotes.toml`, or gitignored `.hepqual.local.toml`) — never checked-in
    `hepqual.toml`.
  - Never probes `nvidia-smi` to poach idle GPUs; executes only inside the user's explicit
    allocation (`allocation = "existing"` or explicit env such as `CUDA_VISIBLE_DEVICES=1`).
  - Refuses dirty worktrees by default so remote receipts correspond to a real commit
    (`git archive HEAD`); `--allow-dirty-advisory` explicitly marks output as advisory.
  - Cleans up ONLY its own unique per-run temp directory (`trap ... EXIT`).
  - Verifies fetched receipt SHA-256, framework, target, and git revision locally before accepting.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import RemoteConfig, load_local_config
from .paths import repo_root
from .receipts import _git_out, compute_source_identity, verify_receipt


class RemoteError(RuntimeError):
    """Raised on invalid remote configuration, dirty worktree, transport, or verification failure."""


@dataclass(frozen=True)
class RemotePlan:
    remote_name: str
    remote: RemoteConfig
    git_revision: str
    source_sha256: str
    worktree_dirty: bool
    advisory: bool
    run_nonce: str
    stage_path: str
    remote_receipt_path: str
    hepqual_args: Tuple[str, ...]
    archive_cmd: Tuple[str, ...]
    ssh_exec_cmd: Tuple[str, ...]
    scp_fetch_cmd: Tuple[str, ...]
    inner_command: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "remote_name": self.remote_name,
            "ssh_alias": self.remote.ssh_alias,
            "runner": self.remote.runner,
            "target": self.remote.target,
            "git_revision": self.git_revision,
            "source_sha256": self.source_sha256,
            "worktree_dirty": self.worktree_dirty,
            "advisory": self.advisory,
            "run_nonce": self.run_nonce,
            "stage_path": self.stage_path,
            "remote_receipt_path": self.remote_receipt_path,
            "hepqual_args": list(self.hepqual_args),
            "inner_command": self.inner_command,
            "ssh_exec_cmd": list(self.ssh_exec_cmd),
            "scp_fetch_cmd": list(self.scp_fetch_cmd),
        }


def _resolve_remote(remote_name: str, repo: Path, local_config_file: Optional[Path] = None) -> RemoteConfig:
    lcfg = load_local_config(repo, extra_file=local_config_file)
    if remote_name not in lcfg.remotes:
        avail = ", ".join(sorted(lcfg.remotes)) or "(none)"
        raise RemoteError(
            f"Remote '{remote_name}' is not defined in ~/.config/hepqual/local.toml or .hepqual.local.toml "
            f"(available: {avail})"
        )
    return lcfg.remotes[remote_name]


def _build_inner_command(
    remote: RemoteConfig,
    stage_path: str,
    hepqual_args: Sequence[str],
    remote_receipt_path: str,
    *,
    git_revision: str,
    source_sha256: str,
    advisory: bool,
    run_nonce: str,
) -> str:
    """Build the remote shell command string with strict `shlex.quote` escaping."""
    env_items: Dict[str, str] = dict(remote.env)
    env_items["HEPQUAL_REMOTE_NONCE"] = run_nonce
    env_items["HEPQUAL_REMOTE_GIT_REV"] = git_revision
    env_items["HEPQUAL_REMOTE_SOURCE_SHA"] = source_sha256
    if advisory:
        env_items["HEPQUAL_REMOTE_ADVISORY"] = "1"
    if remote.allocation and "=" in remote.allocation:
        ak, av = remote.allocation.split("=", 1)
        env_items[ak.strip()] = av.strip()

    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env_items.items()))
    py_argv = [remote.python, "-m", "hepqual", *hepqual_args, "--receipt", remote_receipt_path]
    py_cmd = " ".join(shlex.quote(a) for a in py_argv)
    full_py = f"{env_prefix} {py_cmd}".strip() if env_prefix else py_cmd

    if remote.runner == "ssh-container":
        if not remote.container:
            raise RemoteError(f"Remote '{remote.name}' has runner='ssh-container' without 'container' image path")
        c_img = remote.container
        t_low = remote.target.lower()
        is_nvidia = t_low in ("cuda", "v100", "a100", "h100", "h200", "l40s", "rtx", "t4")
        is_rocm = t_low == "rocm" or t_low.startswith("mi")
        if c_img.endswith((".sif", ".simg")) or c_img.startswith("/"):
            bind_args = []
            for b in remote.binds:
                bind_args.extend(["-B", b])
            bind_args.extend(["-B", f"{stage_path}:{stage_path}"])
            gpu_flag = ["--nv"] if is_nvidia else (["--rocm"] if is_rocm else [])
            wrap_argv = ["apptainer", "exec", *gpu_flag, *bind_args, c_img, "bash", "-lc", f"cd {shlex.quote(stage_path)} && {full_py}"]
            return " ".join(shlex.quote(a) for a in wrap_argv)
        vol_args: List[str] = []
        for b in remote.binds:
            vol_args.extend(["-v", b])
        vol_args.extend(["-v", f"{stage_path}:{stage_path}"])
        docker_gpu = ["--gpus", "all"] if is_nvidia else []
        wrap_argv = ["docker", "run", "--rm", *docker_gpu, *vol_args, "-w", stage_path, c_img, "bash", "-lc", full_py]
        return " ".join(shlex.quote(a) for a in wrap_argv)

    parts = [f"cd {shlex.quote(stage_path)}"]
    if remote.activate_cmd:
        parts.append(remote.activate_cmd)
    parts.append(full_py)
    return " && ".join(parts)


def build_remote_plan(
    remote_name: str,
    hepqual_args: Sequence[str],
    *,
    repo: Optional[Path] = None,
    local_config_file: Optional[Path] = None,
    allow_dirty_advisory: bool = False,
) -> RemotePlan:
    """Build a complete, inspectable execution plan for running `hepqual` on `remote_name`."""
    r = (repo or repo_root()).resolve()
    remote = _resolve_remote(remote_name, r, local_config_file=local_config_file)
    rev, _, src_sha, dirty = compute_source_identity(r, None)
    if rev == "unknown":
        raise RemoteError("Refusing remote execution outside a git repository with a valid HEAD commit.")
    if dirty and not allow_dirty_advisory:
        raise RemoteError(
            "Refusing remote execution on a dirty worktree (commit your changes first, or pass --allow-dirty-advisory for non-authoritative runs)."
        )
    nonce = uuid.uuid4().hex[:16]
    stage_base = remote.stage_dir.rstrip("/") or "/tmp/hepqual_remote"
    stage_path = f"{stage_base}/hepqual_{nonce}"
    remote_receipt_path = f"{stage_path}/receipt_{nonce}.json"
    archive_cmd = ("git", "-C", str(r), "archive", "--format=tar.gz", "HEAD")

    inner = _build_inner_command(
        remote,
        stage_path,
        hepqual_args,
        remote_receipt_path,
        git_revision=rev,
        source_sha256=src_sha,
        advisory=bool(dirty and allow_dirty_advisory),
        run_nonce=nonce,
    )
    remote_shell = (
        f"set -euo pipefail; "
        f"umask 077; "
        f"STAGE={shlex.quote(stage_path)}; "
        f"mkdir -p {shlex.quote(stage_base)}; "
        f"mkdir -m 0700 \"$STAGE\"; "
        f"tar -xzf - -C \"$STAGE\"; "
        f"{inner}"
    )
    ssh_exec_cmd = ("ssh", "-o", "BatchMode=yes", "--", remote.ssh_alias, remote_shell)
    scp_fetch_cmd = ("scp", "-o", "BatchMode=yes", "--", f"{remote.ssh_alias}:{remote_receipt_path}", "<local_receipt_path>")
    return RemotePlan(
        remote_name=remote_name,
        remote=remote,
        git_revision=rev,
        source_sha256=src_sha,
        worktree_dirty=dirty,
        advisory=bool(dirty and allow_dirty_advisory),
        run_nonce=nonce,
        stage_path=stage_path,
        remote_receipt_path=remote_receipt_path,
        hepqual_args=tuple(hepqual_args),
        archive_cmd=archive_cmd,
        ssh_exec_cmd=ssh_exec_cmd,
        scp_fetch_cmd=scp_fetch_cmd,
        inner_command=inner,
    )


def format_remote_plan(plan: RemotePlan) -> str:
    """Format a `RemotePlan` as plain, copy-pasteable text for human inspection or Slurm submission."""
    lines = [
        f"=== hepqual remote plan: {plan.remote_name} ({plan.remote.ssh_alias}, runner={plan.remote.runner}) ===",
        f"  git_revision: {plan.git_revision} (dirty={plan.worktree_dirty}, advisory={plan.advisory})",
        f"  stage_path:   {plan.stage_path}",
        f"  allocation:   {plan.remote.allocation}",
        f"  command:      hepqual {' '.join(plan.hepqual_args)}",
        "",
        "Step 1 (ship clean commit archive + run inside allocation):",
        f"  {' '.join(shlex.quote(a) for a in plan.archive_cmd)} | {' '.join(shlex.quote(a) for a in plan.ssh_exec_cmd)}",
        "",
        "Step 2 (fetch receipt and verify SHA-256 locally):",
        f"  {' '.join(shlex.quote(a) for a in plan.scp_fetch_cmd)}",
        f"  ssh {shlex.quote(plan.remote.ssh_alias)} {shlex.quote(f'rm -rf {shlex.quote(plan.stage_path)}')}",
    ]
    return "\n".join(lines)


def execute_remote(
    remote_name: str,
    hepqual_args: Sequence[str],
    *,
    local_receipt_path: Path,
    expected_framework: Optional[str] = None,
    expected_target: Optional[str] = None,
    repo: Optional[Path] = None,
    local_config_file: Optional[Path] = None,
    allow_dirty_advisory: bool = False,
    timeout_s: int = 3600,
) -> Dict[str, Any]:
    """Ship repo snapshot over SSH, execute `hepqual`, fetch + verify receipt, and clean up remote temp dir."""
    r = (repo or repo_root()).resolve()
    plan = build_remote_plan(
        remote_name,
        hepqual_args,
        repo=r,
        local_config_file=local_config_file,
        allow_dirty_advisory=allow_dirty_advisory,
    )
    if plan.remote.runner == "plan-only":
        raise RemoteError(
            f"Remote '{remote_name}' is configured with runner='plan-only'; use `hepqual plan --remote {remote_name}` "
            f"to print commands for your cluster scheduler."
        )

    # Create snapshot tar.gz in local temp file (clean HEAD via git archive, or tracked + untracked non-ignored files if advisory)
    import os as _os

    with tempfile.TemporaryDirectory(prefix="hepqual_ship_") as tmp:
        tar_path = Path(tmp) / f"repo_{plan.run_nonce}.tar.gz"
        tmp_receipt = Path(tmp) / f"fetched_{plan.run_nonce}.json"
        if plan.worktree_dirty and plan.advisory:
            flist_proc = subprocess.run(
                ["git", "-C", str(r), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                capture_output=True,
                check=True,
            )
            file_items = [x for x in flist_proc.stdout.decode("utf-8", errors="surrogateescape").split("\0") if x and (r / x).is_file()]
            if not file_items:
                raise RemoteError("No source files found for advisory remote snapshot")
            manifest_list = Path(tmp) / "files.txt"
            manifest_list.write_text("\n".join(file_items) + "\n", encoding="utf-8")
            subprocess.run(["tar", "-czf", str(tar_path), "-C", str(r), "-T", str(manifest_list)], check=True)
        else:
            with tar_path.open("wb") as fh:
                subprocess.run(list(plan.archive_cmd), stdout=fh, check=True)

        stage_created = False
        try:
            with tar_path.open("rb") as fh:
                stage_created = True
                run_proc = subprocess.run(
                    list(plan.ssh_exec_cmd),
                    stdin=fh,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )

            scp_cmd = ["scp", "-o", "BatchMode=yes", "--", f"{plan.remote.ssh_alias}:{plan.remote_receipt_path}", str(tmp_receipt)]
            fetch_proc = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=120, check=False)
        finally:
            if stage_created:
                cleanup_cmd = ["ssh", "-o", "BatchMode=yes", "--", plan.remote.ssh_alias, f"rm -rf -- {shlex.quote(plan.stage_path)}"]
                subprocess.run(cleanup_cmd, capture_output=True, text=True, timeout=60, check=False)

        if fetch_proc.returncode != 0 or not tmp_receipt.is_file():
            raise RemoteError(
                f"Remote run exited {run_proc.returncode} and did not produce receipt {plan.remote_receipt_path}.\n"
                f"stderr: {run_proc.stderr[-1500:]}"
            )

        if not verify_receipt(tmp_receipt):
            raise RemoteError(f"Fetched remote receipt failed local SHA-256 verification: {tmp_receipt}")

        rec = json.loads(tmp_receipt.read_text(encoding="utf-8"))
        rec_hw = rec.get("hardware", {}) if isinstance(rec.get("hardware"), Mapping) else {}
        if str(rec_hw.get("hepqual_remote_nonce", "")) != plan.run_nonce:
            raise RemoteError(
                f"Remote receipt nonce mismatch (expected {plan.run_nonce!r}, got {rec_hw.get('hepqual_remote_nonce')!r})"
            )
        if expected_framework and str(rec.get("framework", "")) != expected_framework:
            raise RemoteError(f"Remote receipt framework mismatch: expected {expected_framework!r}, got {rec.get('framework')!r}")
        if expected_target and str(rec.get("target", "")) != expected_target:
            raise RemoteError(f"Remote receipt target mismatch: expected {expected_target!r}, got {rec.get('target')!r}")
        r_rev = str(rec.get("git_revision", ""))
        if r_rev != plan.git_revision:
            raise RemoteError(
                f"Remote receipt git_revision mismatch: expected {plan.git_revision[:12]}, got {r_rev[:12]}"
            )
        if plan.advisory and not bool(rec.get("worktree_dirty")):
            raise RemoteError("Remote advisory run produced a receipt claiming worktree_dirty=False; refusing")
        if run_proc.returncode != 0 and str(rec.get("verdict", "")) == "PASS":
            raise RemoteError(f"Remote process exited {run_proc.returncode} but receipt claims PASS; refusing inconsistent result")

        local_receipt_path.parent.mkdir(parents=True, exist_ok=True)
        final_tmp = local_receipt_path.with_name(f".{local_receipt_path.name}.{plan.run_nonce}.tmp")
        final_tmp.write_bytes(tmp_receipt.read_bytes())
        _os.replace(final_tmp, local_receipt_path)

    return {
        "plan": plan.to_dict(),
        "remote_returncode": int(run_proc.returncode),
        "stdout": run_proc.stdout,
        "stderr": run_proc.stderr,
        "receipt_path": str(local_receipt_path),
        "receipt": rec,
    }
