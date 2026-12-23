"""One-screen repository inspection (`python -m hepqual status`) for humans opening an existing repo."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .adapters import load_adapters
from .guards import check_waivers
from .paths import MONOREPO_SUBDIRS, detect_standalone_framework, framework_root, repo_root
from .perf import load_perf_contract


def _verus_audit_summary(repo: Path, fw_dir: Path) -> Optional[Dict[str, Any]]:
    va = repo / "tools" / "verus_audit.py"
    if not va.is_file():
        return None
    proc = subprocess.run(
        [sys.executable, str(va), "audit", str(fw_dir), "--json"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode in (0, 1) and proc.stdout.strip().startswith("{"):
        try:
            return json.loads(proc.stdout)
        except Exception:
            return None
    return None


def _native_status(fw: str, fw_dir: Path) -> str:
    if fw == "rabbit":
        return "pure JAX + Verus-emitted kernels"
    if fw == "guinea-pig":
        return "built" if (fw_dir / "target" / "guinea").is_file() else "not built (run build.sh)"
    libs = list(fw_dir.rglob("*.dylib")) + list(fw_dir.rglob("*.so"))
    return f"built ({libs[0].name})" if libs else "not built (run verus/build.sh)"


def collect_repo_status(framework: str = "all") -> Dict[str, Any]:
    """Collect a concise, read-only health & assurance summary of the current repository."""
    root = repo_root()
    standalone = detect_standalone_framework(root)
    adapters = load_adapters()
    if standalone is not None:
        names = [standalone] if framework in ("all", standalone) else [framework]
    else:
        names = list(adapters.keys()) if framework == "all" else [framework]

    waiver_chk = check_waivers()
    rows: List[Dict[str, Any]] = []
    for fw in names:
        fw_dir = framework_root(fw)
        if fw_dir is None:
            continue
        aud = _verus_audit_summary(root, fw_dir)
        pol = load_perf_contract(fw)
        slug = "guinea_pig" if fw == "guinea-pig" else fw
        docs_dir = (root / "docs" / "verification") if standalone else (root / "docs" / "verification" / slug)
        parity_file = docs_dir / "parity.json"
        parity_summary = ""
        if parity_file.is_file():
            try:
                parity_summary = str(json.loads(parity_file.read_text(encoding="utf-8")).get("summary", ""))
            except Exception:
                pass

        esc_counts = aud.get("escape_counts", {}) if aud else {}
        proof_bypasses = sum(int(v) for k, v in esc_counts.items() if k != "unsafe_in_verus") if aud else None
        rows.append({
            "framework": fw,
            "path": "." if fw_dir == root else str(fw_dir.relative_to(root)),
            "verus_verified_sloc": int(aud.get("sloc_in_verus", 0)) if aud else None,
            "verus_total_sloc": int(aud.get("sloc_total", 0)) if aud else None,
            "verus_pct": float(aud.get("verus_pct", 0.0)) if aud else None,
            "proof_escapes": proof_bypasses,
            "unsafe_in_verus": int(esc_counts.get("unsafe_in_verus", 0)) if aud else 0,
            "native_artifact": _native_status(fw, fw_dir),
            "policy_workload": pol.workload,
            "policy_structural_max": dict(pol.structural_max),
            "docs_guide": str((docs_dir / "README.md").relative_to(root)) if (docs_dir / "README.md").is_file() else "",
            "trust_guide": str((docs_dir / "TRUST.md").relative_to(root)) if (docs_dir / "TRUST.md").is_file() else "",
            "parity_snapshot": parity_summary,
        })

    return {
        "schema": 1,
        "repo": str(root.name),
        "mode": f"standalone:{standalone}" if standalone else "monorepo",
        "waivers": waiver_chk.to_dict(),
        "frameworks": rows,
    }


def render_status_text(status: Dict[str, Any]) -> str:
    lines: List[str] = [
        f"=== hepqual status ({status['repo']} · {status['mode']}) ===",
        f"Waivers: [{status['waivers']['verdict']}] {status['waivers']['detail']}",
        "",
    ]
    for r in status["frameworks"]:
        if r["verus_verified_sloc"] is not None:
            u_note = f", {r['unsafe_in_verus']} FFI unsafe" if r.get("unsafe_in_verus") else ""
            v_str = f"{r['verus_verified_sloc']:,}/{r['verus_total_sloc']:,} Rust SLOC ({r['verus_pct']}%), {r['proof_escapes']} proof bypasses{u_note}"
        else:
            v_str = "verus_audit unavailable"
        lines.append(f"[{r['framework']}] ({r['path']})")
        lines.append(f"  Verus proofs: {v_str}")
        lines.append(f"  Native core:  {r['native_artifact']}")
        if r["policy_structural_max"]:
            caps = ", ".join(f"{k}<={v}" for k, v in sorted(r["policy_structural_max"].items()))
            lines.append(f"  Work budgets: {caps} ({r['policy_workload']})")
        if r["parity_snapshot"]:
            lines.append(f"  Parity note:  {r['parity_snapshot']}")
        if r["docs_guide"] or r["trust_guide"]:
            lines.append(f"  Read first:   {r['docs_guide']}  ·  {r['trust_guide']}")
    lines.extend([
        "",
        "Inspect a formula:  python tools/verus_audit.py explain <dir> <name>",
        "Run live checks:    python -m hepqual run <fw> --target cpu  &&  python -m hepqual bench <fw> --mode structural",
    ])
    return "\n".join(lines)
