"""Day-0 onboarding (`verikon init` / `hepqual init`) and legacy reference oracle capture/replay.

Designed so ANY scientific repository (Python, JAX, C++, Rust, Fortran) in any domain
(`generic`, `hep`, `genetics`, `pde`, or custom plugin) can adopt Verikon with zero edits
to Verikon itself:
  1. `init_repo(..., domain=<name>)` creates a turnkey `verikon.toml` manifest, pluggable
     fail-closed `qualification/adapter.py` (`verikon.contracts`), Lane 1/2 `policy.json`,
     starter Verus crate wired to the 28-entry `verikon_axioms` stdlib crate with a
     `--no-cheating` `build.sh`, and a domain-neutral `AGENTS.md`.
  2. `oracle capture` runs a legacy executable/script across thread counts, measures its
     floating-point repeatability spread, and freezes a SHA-256-verified `.npz` + `.json`
     oracle bundle.
  3. `oracle replay` verifies candidate outputs against the frozen oracle and flags both
     tolerance breaches and tampered oracle files.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .hardware import detect_hardware_fingerprint
from .receipts import _canonical_json


# Embedded fallback copy of the 28-entry domain-neutral `verikon_axioms` stdlib crate
# (matches `engine/verikon_axioms/src/lib.rs` byte-for-byte so standalone pip installs work).
_VERIKON_AXIOMS_LIB_RS = """//! Domain-neutral Verus standard-library axiom crate (`verikon_axioms`).
//!
//! Provides isolated, strictly postcondition-free `pub assume_specification`
//! signature bindings for common scientific Rust `std`/`core` primitives
//! (`f64`, `f32`, `String`) that `vstd` does not specify yet.
//!
//! By importing this crate (`--import verikon_axioms=... --extern verikon_axioms=...`),
//! downstream Verikon crates across any scientific domain (physics, statistical
//! genetics, PDE solvers, quantitative modeling, signal processing, etc.) can
//! compile and verify under `verus --no-cheating` with zero proof escapes.
//!
//! Trusted Computing Base (TCB) ledger:
//! - Total `pub assume_specification` entries: 28 (all strictly postcondition-free;
//!   no postcondition clauses, zero unverified bodies, zero raw pointer blocks).
//!   - `f64`: 21 entries (`sqrt`, `abs`, `floor`, `ceil`, `round`, `min`, `max`,
//!     `exp`, `ln`, `log10`, `powf`, `powi`, `sin`, `cos`, `tanh`, `mul_add`,
//!     `is_finite`, `is_nan`, `is_infinite`, `to_bits`, `from_bits`).
//!   - `f32`: 6 entries (`abs`, `sqrt`, `is_finite`, `is_nan`, `to_bits`, `from_bits`).
//!   - `std::string::String`: 1 entry (`as_bytes`).
//! - Note: `str::as_bytes` is already specified by `vstd` and is intentionally
//!   omitted here to avoid duplicate specification errors.

use vstd::prelude::*;

verus! {

// ============================================================================
// `f64` postcondition-free stdlib / libm signature bindings (21 entries)
// ============================================================================

pub assume_specification[ f64::sqrt ](x: f64) -> f64;
pub assume_specification[ f64::abs ](x: f64) -> f64;
pub assume_specification[ f64::floor ](x: f64) -> f64;
pub assume_specification[ f64::ceil ](x: f64) -> f64;
pub assume_specification[ f64::round ](x: f64) -> f64;
pub assume_specification[ f64::min ](x: f64, y: f64) -> f64;
pub assume_specification[ f64::max ](x: f64, y: f64) -> f64;
pub assume_specification[ f64::exp ](x: f64) -> f64;
pub assume_specification[ f64::ln ](x: f64) -> f64;
pub assume_specification[ f64::log10 ](x: f64) -> f64;
pub assume_specification[ f64::powf ](x: f64, y: f64) -> f64;
pub assume_specification[ f64::powi ](x: f64, n: i32) -> f64;
pub assume_specification[ f64::sin ](x: f64) -> f64;
pub assume_specification[ f64::cos ](x: f64) -> f64;
pub assume_specification[ f64::tanh ](x: f64) -> f64;
pub assume_specification[ f64::mul_add ](x: f64, a: f64, b: f64) -> f64;
pub assume_specification[ f64::is_finite ](x: f64) -> bool;
pub assume_specification[ f64::is_nan ](x: f64) -> bool;
pub assume_specification[ f64::is_infinite ](x: f64) -> bool;
pub assume_specification[ f64::to_bits ](x: f64) -> u64;
pub assume_specification[ f64::from_bits ](v: u64) -> f64;

// ============================================================================
// `f32` postcondition-free stdlib / libm signature bindings (6 entries)
// ============================================================================

pub assume_specification[ f32::abs ](x: f32) -> f32;
pub assume_specification[ f32::sqrt ](x: f32) -> f32;
pub assume_specification[ f32::is_finite ](x: f32) -> bool;
pub assume_specification[ f32::is_nan ](x: f32) -> bool;
pub assume_specification[ f32::to_bits ](x: f32) -> u32;
pub assume_specification[ f32::from_bits ](v: u32) -> f32;

// ============================================================================
// `String` postcondition-free stdlib signature binding (1 entry)
// ============================================================================

pub assume_specification[ std::string::String::as_bytes ](s: &String) -> &[u8];

} // verus!
"""


def _load_verikon_axioms_source() -> str:
    """Return the canonical 28-entry `verikon_axioms` Rust source (from repo if present, else embedded)."""
    repo_src = Path(__file__).resolve().parent.parent / "engine" / "verikon_axioms" / "src" / "lib.rs"
    if repo_src.is_file():
        return repo_src.read_text(encoding="utf-8")
    return _VERIKON_AXIOMS_LIB_RS


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_name(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_-")
    if not clean:
        raise ValueError(f"Invalid framework name: {name!r}")
    return clean.lower()


def _sanitize_domain(domain: str) -> str:
    clean = domain.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", clean):
        raise ValueError(f"Invalid domain identifier: {domain!r} (must match [a-z0-9][a-z0-9_-]*)")
    return clean


def _render_starter_verus_lib(name: str, crate_slug: str) -> str:
    return f'''//! Verified numerical core for `{name}` (`{crate_slug}_verus`).
//!
//! Imports the isolated 28-entry `verikon_axioms` stdlib signature crate so
//! this crate verifies cleanly under `verus --no-cheating` with zero proof
//! escapes and zero raw-pointer blocks.

extern crate verikon_axioms;

use vstd::prelude::*;

verus! {{

/// Pure specification of a valid 1-D array index.
pub open spec fn valid_index(i: int, len: int) -> bool {{
    0 <= i && i < len
}}

/// Verified element-wise affine transform `scale * x + bias` with finite guard.
///
/// Proves output length equals input length, every slice access is in bounds,
/// and the loop terminates strictly.
pub fn affine_transform_checked(xs: &[f64], scale: f64, bias: f64) -> (out: Vec<f64>)
    ensures
        out@.len() == xs@.len(),
{{
    let n = xs.len();
    let mut out: Vec<f64> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == xs@.len(),
            out@.len() == i,
        decreases n - i,
    {{
        let v = xs[i].mul_add(scale, bias);
        let safe_v = if v.is_finite() {{ v }} else {{ 0.0 }};
        out.push(safe_v);
        i = i + 1;
    }}
    out
}}

/// Verified non-negative L2-norm accumulator exercising `verikon_axioms`.
pub fn l2_norm_checked(xs: &[f64]) -> (norm: f64) {{
    let n = xs.len();
    let mut acc: f64 = 0.0;
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == xs@.len(),
        decreases n - i,
    {{
        let x = xs[i];
        if x.is_finite() {{
            acc = x.mul_add(x, acc);
        }}
        i = i + 1;
    }}
    let r = acc.abs().sqrt();
    if r.is_finite() {{ r }} else {{ 0.0 }}
}}

}} // verus!
'''


def _render_starter_build_sh(crate_slug: str) -> str:
    crate_name = f"{crate_slug}_verus"
    return f'''#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
CHECK_MODE=0
OUT_DIR=""

for arg in "$@"; do
    case "${{arg}}" in
        --check)
            CHECK_MODE=1
            ;;
        *)
            if [[ -z "${{OUT_DIR}}" ]]; then
                OUT_DIR="${{arg}}"
            else
                echo "ERROR: Unexpected argument: ${{arg}}" >&2
                exit 2
            fi
            ;;
    esac
done

OUT_DIR="${{OUT_DIR:-${{SCRIPT_DIR}}/build}}"
mkdir -p "${{OUT_DIR}}"

if [[ -z "${{VERUS_BIN:-}}" ]]; then
    if command -v verus >/dev/null 2>&1; then
        VERUS_BIN="$(command -v verus)"
    elif [[ -x "$HOME/.local/verus/verus-arm64-macos/verus" ]]; then
        VERUS_BIN="$HOME/.local/verus/verus-arm64-macos/verus"
    elif [[ -x "$HOME/.local/verus/verus-x86-linux/verus" ]]; then
        VERUS_BIN="$HOME/.local/verus/verus-x86-linux/verus"
    else
        echo "ERROR: verus binary not found. Set VERUS_BIN or install under ~/.local/verus/." >&2
        exit 1
    fi
fi

# Zero-escape and zero-unsafe static audit on axioms/ and src/
if grep -rnE '\\b(unsafe|external_body)\\b|\\b(admit|assume)\\s*\\(' "${{SCRIPT_DIR}}/axioms/" "${{SCRIPT_DIR}}/src/" >/dev/null 2>&1; then
    echo "ERROR: Forbidden construct (unsafe/admit/assume/external_body) found in {crate_name}!" >&2
    grep -rnE '\\b(unsafe|external_body)\\b|\\b(admit|assume)\\s*\\(' "${{SCRIPT_DIR}}/axioms/" "${{SCRIPT_DIR}}/src/" >&2
    exit 1
fi

echo "[{crate_name}] Step 1/2: Verifying & compiling isolated verikon_axioms crate -> ${{OUT_DIR}}"
"${{VERUS_BIN}}" \\
    --compile \\
    --crate-type=lib \\
    --crate-name=verikon_axioms \\
    --num-threads "${{VERUS_THREADS:-4}}" \\
    --rlimit 20 \\
    --export "${{OUT_DIR}}/verikon_axioms.vir" \\
    -o "${{OUT_DIR}}/libverikon_axioms.rlib" \\
    "${{SCRIPT_DIR}}/axioms/lib.rs" \\
    -- \\
    -C opt-level=3

echo "[{crate_name}] Step 2/2: Verifying & compiling src/lib.rs WITH --no-cheating"
"${{VERUS_BIN}}" \\
    --no-cheating \\
    --compile \\
    --crate-type=lib \\
    --crate-name={crate_name} \\
    --num-threads "${{VERUS_THREADS:-4}}" \\
    --rlimit 20 \\
    --import "verikon_axioms=${{OUT_DIR}}/verikon_axioms.vir" \\
    -o "${{OUT_DIR}}/lib{crate_name}.rlib" \\
    "${{SCRIPT_DIR}}/src/lib.rs" \\
    -- \\
    --extern "verikon_axioms=${{OUT_DIR}}/libverikon_axioms.rlib" \\
    -L "dependency=${{OUT_DIR}}" \\
    -C opt-level=3

echo "[{crate_name}] Built ${{OUT_DIR}}/lib{crate_name}.rlib (verified under --no-cheating)"
if [[ "${{CHECK_MODE}}" -eq 1 ]]; then
    echo "[{crate_name}] --check PASSED (verified under --no-cheating with 0 errors)"
fi
'''


def _render_custom_domain_plugin(domain_id: str) -> str:
    label_title = domain_id.replace("_", " ").replace("-", " ").title()
    return f'''"""Repo-local Verikon domain plugin for `{domain_id}`."""

from __future__ import annotations

from verikon.plugins import VerikonDomainPlugin

PLUGIN = VerikonDomainPlugin(
    domain_id={json.dumps(domain_id)},
    display_name={json.dumps(f"{label_title} (Custom Domain)")},
    conventions_label={json.dumps(f"{label_title} model conventions vs. papers, CLI wrappers, and plotting/diagnostics.")},
    science_config_extensions=(".yaml", ".yml", ".json", ".toml", ".npz", ".h5", ".hdf5", ".parquet", ".csv"),
    cut_units=("dimensionless", "count", "fraction", "ratio", "s", "ms"),
    symbol_glossary={{}},
    protected_patterns=("verikon.toml", "qualification/"),
    description={json.dumps(f"Custom Verikon domain plugin scaffolded for {domain_id}.")},
    source="repo_local",
)
'''


def _render_agents_md(name: str, fw: str, crate_slug: str, domain_id: str) -> str:
    crate_dir = f"engine/{crate_slug}_verus"
    return (
        f"# Contributor & Coding-Agent Guide: `{name}`\n\n"
        f"This repository uses **Verikon** (`verikon.toml`, domain: `{domain_id}`) for formal verification,\n"
        "numerical qualification, structural performance budgets, and zero-drift documentation.\n\n"
        "## Core Verification Commands\n\n"
        "- **Verify & compile the Verus crate (`--no-cheating`):**\n"
        "  ```bash\n"
        f"  bash {crate_dir}/build.sh --check\n"
        "  ```\n"
        "- **Inspect active domain plugin and repository health:**\n"
        "  ```bash\n"
        "  python -m verikon plugins\n"
        "  python -m verikon status\n"
        "  ```\n"
        "- **Run architectural, precision, and domain guards:**\n"
        "  ```bash\n"
        "  python -m verikon guard\n"
        "  ```\n"
        "- **Regenerate and check zero-drift verification docs:**\n"
        "  ```bash\n"
        "  python -m verikon docs --write\n"
        "  python -m verikon docs --check\n"
        "  ```\n"
        "- **Audit changed-line/branch parity coverage on a PR branch:**\n"
        "  ```bash\n"
        "  python -m verikon diff-coverage --base main --coverage <coverage.json|lcov.info>\n"
        "  ```\n"
        "- **Run the unified PR gate loop:**\n"
        "  ```bash\n"
        f"  python -m verikon check {fw} --base main\n"
        "  ```\n\n"
        "## Non-Negotiable Rules\n\n"
        f"1. **Zero proof bypasses under `--no-cheating`:** Keep `0` `assume(`, `0` `admit(`, `0` `external_body`, and `0` `unsafe` inside `verus!{{}}`. Use `{crate_dir}/axioms/lib.rs` (`verikon_axioms`) only for postcondition-free Rust stdlib signatures.\n"
        "2. **Fail closed everywhere:** Reject missing artifacts, schema mismatches, non-finite inputs, or unsupported modes explicitly. Never loosen tolerances, specs, or `verikon.toml` ratchets to silence a failure.\n"
        "3. **Respect PR routing (`CLASS_E` / `CLASS_S` / `BLOCKED`):** Pure internal refactors with zero numerical shift qualify for expedited review (`CLASS_E`); changes affecting domain models, outputs, or data configs require domain-owner sign-off (`CLASS_S`); any failed proof, guard, or docs drift is `BLOCKED`.\n"
        "4. **Do not hardcode volatile counts:** Never copy proof counts or SLOC totals into prose — point readers to `python -m verikon status` and `docs/verification/`.\n"
    )


def init_repo(
    name: str,
    *,
    path: Path = Path("."),
    kind: str = "jax",
    domain: Optional[str] = None,
    domain_plugin: str = "",
    force: bool = False,
    legacy_hepqual: Optional[bool] = None,
) -> Dict[str, Any]:
    """Scaffold a pluggable Verikon (or legacy `hepqual`) repository starting in `UNQUALIFIED` state.

    Backward compatibility:
      - Calling `init_repo(name, path=..., kind=...)` with no `domain`, `domain_plugin`, or
        `legacy_hepqual=False` preserves the legacy `hepqual.toml` scaffold expected by existing
        `hepqual` callers and self-qualification tests.
      - Passing `domain=...` (e.g. `"generic"`, `"genetics"`, `"hep"`, `"pde"`), `domain_plugin=...`,
        or `legacy_hepqual=False` scaffolds a turnkey Verikon repository (`verikon.toml`,
        `verikon.contracts` adapter, 28-entry `verikon_axioms`, `--no-cheating` `build.sh`, and
        domain-neutral `AGENTS.md`).
    """
    fw = _sanitize_name(name)
    crate_slug = fw.replace("-", "_")
    root = path.resolve()
    root.mkdir(parents=True, exist_ok=True)
    qual_dir = root / "qualification"
    cases_dir = qual_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    use_verikon = (
        not bool(legacy_hepqual)
        and (domain is not None or bool(domain_plugin.strip()) or legacy_hepqual is False)
    )
    backend = "native" if kind == "rust" else "jax"

    if not use_verikon:
        build_line = 'build_cmd = "bash verus/build.sh --check"\n' if kind in ("rust", "hybrid") else ""
        native_glob = "*.dylib,*.so" if kind in ("rust", "hybrid") else ""

        files: Dict[Path, str] = {
            root / "hepqual.toml": (
                "# Declarative hepqual manifest (pluggable adapter; zero edits to hepqual required).\n"
                "schema = 1\n\n"
                f"[frameworks.{fw}]\n"
                'path = "."\n'
                f"title = {json.dumps(name)}\n"
                'adapter = "qualification.adapter:Spec"\n'
                f"{build_line}"
                'docs_dir = "docs/verification"\n'
                'policy = "qualification/policy.json"\n'
                f'native_glob = "{native_glob}"\n'
            ),
            qual_dir / "__init__.py": '"""Qualification package generated by `hepqual init`."""\n',
            qual_dir / "policy.json": json.dumps(
                {
                    "workload": f"{fw}.nominal.v1",
                    "target": "cpu",
                    "backend": backend,
                    "work_unit": "step",
                    "structural_exact": {"steady.shape_growths": 0, "steady.new_signatures": 0},
                    "structural_max": {},
                    "complexity_max": {},
                    "required_metrics": ["wall_s_per_unit", "cpu_s_per_unit", "peak_rss_bytes"],
                    "primary": "wall_s_per_unit",
                    "min_gain": 0.05,
                    "max_regression": {"peak_rss_bytes": 0.25},
                    "max_cpu_work_amp": 1.5,
                    "min_pairs": 5,
                    "confidence": 0.95,
                },
                indent=2,
            )
            + "\n",
            qual_dir / "cases" / "nominal.json": json.dumps(
                {
                    "schema": "hepqual.case.v1",
                    "name": "nominal",
                    "description": "Replace with a real bounded physics input configuration.",
                    "params": [1.0, 0.5],
                },
                indent=2,
            )
            + "\n",
            qual_dir / "adapter.py": f'''"""Pluggable `hepqual` adapter for `{fw}` (starts UNQUALIFIED until wired to your engine & oracle)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

import numpy as np

from verikon.contracts import Case, Contract, MissingArtifactError, Observation, System, Target


class _UnqualifiedSystem:
    """Placeholder system that fails closed (`MISSING_EVIDENCE`) until wired to your real code."""

    def __init__(self, role: str) -> None:
        self._role = role

    def observe(self, query: Any) -> Observation:
        raise MissingArtifactError(
            f"UNQUALIFIED adapter '{fw}' ({{self._role}}): wire qualification/adapter.py to your "
            f"legacy oracle (via `hepqual oracle capture`) and modernized engine."
        )

    def step(self, cmd: Any) -> None:
        del cmd

    def executables(self) -> Mapping[str, Tuple[Any, Tuple[Any, ...]]]:
        return {{}}

    def effective_config(self) -> Mapping[str, Any]:
        return {{"status": "UNQUALIFIED", "role": self._role}}

    def close(self) -> None:
        pass


class Spec:
    name = "{fw}"

    def contract(self) -> Contract:
        return Contract(
            kind="smooth",
            rtol=1e-10,
            atol=1e-12,
            grad_rtol=1e-8,
            hvp_rtol=1e-7,
            requires_jax_executables=False,
        )

    def config_space(self, target: Target) -> Sequence[Mapping[str, Any]]:
        return [{{"target": target.name}}]

    def gen_case(self, rng: Any, size: str) -> Case:
        seed = int(rng.integers(1, 100_000))
        return Case(name=f"{fw}_{{size}}_s{{seed}}", payload={{"size": size}}, seed=seed, size=size)

    def build(self, cfg: Mapping[str, Any], case: Case) -> System:
        del cfg, case
        raise MissingArtifactError(
            "UNQUALIFIED: implement Spec.build() in qualification/adapter.py to instantiate your modernized engine."
        )

    def reference(self, case: Case) -> System:
        del case
        return _UnqualifiedSystem("reference")

    def gen_trajectory(self, rng: Any, case: Case, n_steps: int) -> Sequence[Any]:
        del case
        return [{{"p": np.asarray([1.0, 0.5], dtype=np.float64), "v": rng.normal(0.0, 0.05, size=(2,))}} for _ in range(max(2, n_steps))]

    def fault_hooks(self, sys_obj: System) -> Sequence[Tuple[str, Any]]:
        del sys_obj
        return []
''',
            qual_dir / "README.md": (
                f"# Qualification Onboarding: `{name}`\n\n"
                "This repository starts in **`UNQUALIFIED`** state (`hepqual run` returns `MISSING_EVIDENCE` until wired).\n\n"
                "## Day-0 -> Day-1 Checklist\n\n"
                "1. **Freeze a legacy oracle** (runs your existing C++/Fortran/Python code across thread counts and records repeatability spread):\n"
                "   ```bash\n"
                "   hepqual oracle capture --name nominal --out qualification/oracles --threads 1,4 \\\n"
                "     --cmd \"python3 path/to/legacy_runner.py --out {out_npz} --threads {threads}\"\n"
                "   ```\n"
                "2. **Wire `qualification/adapter.py`**: connect `Spec.reference()` to your frozen oracle (or reference baseline) and `Spec.build()` to your modernized implementation.\n"
                "3. **Check environment readiness**:\n"
                "   ```bash\n"
                "   hepqual doctor\n"
                "   ```\n"
                "4. **Run the unified PR gate**:\n"
                "   ```bash\n"
                f"   hepqual check {fw}\n"
                "   ```\n"
            ),
        }
        exec_paths: set[Path] = set()
        eff_domain = "hep"
        eff_plugin = ""
        manifest_name = "hepqual.toml"
    else:
        eff_domain = _sanitize_domain(domain if domain is not None else "generic")
        eff_plugin = domain_plugin.strip()
        manifest_name = "verikon.toml"

        # Check whether `eff_domain` is a registered plugin; if not and no explicit `domain_plugin`
        # was supplied (e.g. `domain="pde"`), scaffold a repo-local plugin module so every
        # `verikon` command works turnkey out of the box.
        known_domains: set[str] = {"generic", "hep", "genetics"}
        try:
            from verikon.plugins import discover_domain_plugins

            known_domains = set(discover_domain_plugins().keys())
        except Exception:
            pass

        scaffold_local_plugin = False
        if eff_plugin:
            if ":" not in eff_plugin and eff_plugin not in known_domains:
                raise ValueError(
                    f"Invalid domain_plugin {eff_plugin!r}: expected registered plugin id or 'module.path:Object'"
                )
            domain_block = f"[domain]\nplugin = {json.dumps(eff_plugin)}\n"
        elif eff_domain in known_domains:
            domain_block = f"[domain]\nname = {json.dumps(eff_domain)}\n"
        else:
            scaffold_local_plugin = True
            eff_plugin = "qualification.domain_plugin:PLUGIN"
            domain_block = f"[domain]\nplugin = {json.dumps(eff_plugin)}\n"

        crate_rel = f"engine/{crate_slug}_verus"
        crate_dir = root / crate_rel
        build_sh_path = crate_dir / "build.sh"
        exec_paths = {build_sh_path}
        init_backends = ["rust-cpu"] if kind == "rust" else ["rust-cpu", "jax-xla"]

        files = {
            root / "verikon.toml": (
                "# Declarative Verikon manifest (pluggable adapter; zero edits to Verikon required).\n"
                "schema = 1\n\n"
                f"{domain_block}\n"
                f"[frameworks.{fw}]\n"
                'path = "."\n'
                f"title = {json.dumps(name)}\n"
                'adapter = "qualification.adapter:Spec"\n'
                f"backends = {json.dumps(init_backends)}\n"
                f'build_cmd = "bash {crate_rel}/build.sh --check"\n'
                "build_inputs = [\n"
                f'  "{crate_rel}/axioms/lib.rs",\n'
                f'  "{crate_rel}/src/lib.rs",\n'
                f'  "{crate_rel}/build.sh",\n'
                "]\n"
                'docs_dir = "docs/verification"\n'
                'policy = "qualification/policy.json"\n'
                f'native_glob = "{crate_rel}/build/lib{crate_slug}_verus.rlib"\n\n'
                f"[frameworks.{fw}.ratchets]\n"
                '"qualification/adapter.py" = 400\n'
                f'"{crate_rel}/src/lib.rs" = 1000\n'
            ),
            qual_dir / "__init__.py": '"""Qualification package generated by `verikon init`."""\n',
            qual_dir / "policy.json": json.dumps(
                {
                    "workload": f"{fw}.nominal.v1",
                    "target": "cpu",
                    "backend": backend,
                    "work_unit": "step",
                    "structural_exact": {"steady.shape_growths": 0, "steady.new_signatures": 0},
                    "structural_max": {},
                    "complexity_max": {},
                    "required_metrics": ["wall_s_per_unit", "cpu_s_per_unit", "peak_rss_bytes"],
                    "primary": "wall_s_per_unit",
                    "min_gain": 0.05,
                    "max_regression": {"peak_rss_bytes": 0.25},
                    "max_cpu_work_amp": 1.5,
                    "min_pairs": 5,
                    "confidence": 0.95,
                },
                indent=2,
            )
            + "\n",
            qual_dir / "cases" / "nominal.json": json.dumps(
                {
                    "schema": "verikon.case.v1",
                    "name": "nominal",
                    "description": "Replace with a real bounded domain input configuration.",
                    "params": [1.0, 0.5],
                },
                indent=2,
            )
            + "\n",
            qual_dir / "adapter.py": f'''"""Pluggable Verikon adapter for `{fw}` (starts UNQUALIFIED until wired to your engine & oracle)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Tuple

import numpy as np

from verikon.contracts import Case, Contract, MissingArtifactError, Observation, System, Target


class _UnqualifiedSystem:
    """Placeholder system that fails closed (`MISSING_EVIDENCE`) until wired to your real code."""

    def __init__(self, role: str) -> None:
        self._role = role

    def observe(self, query: Any) -> Observation:
        del query
        raise MissingArtifactError(
            f"UNQUALIFIED adapter '{fw}' ({{self._role}}): wire qualification/adapter.py to your "
            f"legacy oracle (via `verikon oracle capture`) and verified implementation."
        )

    def step(self, cmd: Any) -> None:
        del cmd

    def executables(self) -> Mapping[str, Tuple[Any, Tuple[Any, ...]]]:
        return {{}}

    def effective_config(self) -> Mapping[str, Any]:
        return {{"status": "UNQUALIFIED", "role": self._role}}

    def close(self) -> None:
        pass


class Spec:
    name = "{fw}"

    def contract(self) -> Contract:
        return Contract(
            kind="smooth",
            rtol=1e-10,
            atol=1e-12,
            grad_rtol=1e-8,
            hvp_rtol=1e-7,
            requires_jax_executables=False,
        )

    def config_space(self, target: Target) -> Sequence[Mapping[str, Any]]:
        return [{{"target": target.name}}]

    def gen_case(self, rng: Any, size: str) -> Case:
        seed = int(rng.integers(1, 100_000))
        return Case(name=f"{fw}_{{size}}_s{{seed}}", payload={{"size": size}}, seed=seed, size=size)

    def build(self, cfg: Mapping[str, Any], case: Case) -> System:
        del cfg, case
        raise MissingArtifactError(
            "UNQUALIFIED: implement Spec.build() in qualification/adapter.py to instantiate your verified engine."
        )

    def reference(self, case: Case) -> System:
        del case
        return _UnqualifiedSystem("reference")

    def gen_trajectory(self, rng: Any, case: Case, n_steps: int) -> Sequence[Any]:
        del case
        return [
            {{"p": np.asarray([1.0, 0.5], dtype=np.float64), "v": rng.normal(0.0, 0.05, size=(2,))}}
            for _ in range(max(2, n_steps))
        ]

    def fault_hooks(self, sys_obj: System) -> Sequence[Tuple[str, Any]]:
        del sys_obj
        return []
''',
            qual_dir / "README.md": (
                f"# Verikon Qualification Onboarding: `{name}`\n\n"
                "This repository starts in **`UNQUALIFIED`** state (`verikon run` returns `MISSING_EVIDENCE` until wired).\n\n"
                "## Day-0 -> Day-1 Checklist\n\n"
                "1. **Verify the starter Verus crate (`--no-cheating`):**\n"
                "   ```bash\n"
                f"   bash {crate_rel}/build.sh --check\n"
                "   ```\n"
                "2. **Freeze a legacy oracle** (runs your existing C++/Fortran/Python/R code across thread counts and records repeatability spread):\n"
                "   ```bash\n"
                "   python -m verikon oracle capture --name nominal --out qualification/oracles --threads 1,4 \\\n"
                "     --cmd \"python3 path/to/legacy_runner.py --out {out_npz} --threads {threads}\"\n"
                "   ```\n"
                "3. **Wire `qualification/adapter.py`**: connect `Spec.reference()` to your frozen oracle (or reference baseline) and `Spec.build()` to your verified engine.\n"
                "4. **Inspect plugin, guards, status, and zero-drift docs:**\n"
                "   ```bash\n"
                "   python -m verikon plugins\n"
                "   python -m verikon status\n"
                "   python -m verikon guard\n"
                "   python -m verikon docs --write && python -m verikon docs --check\n"
                "   ```\n"
                "5. **Run the unified PR gate:**\n"
                "   ```bash\n"
                f"   python -m verikon check {fw}\n"
                "   ```\n"
            ),
            crate_dir / "axioms" / "lib.rs": _load_verikon_axioms_source(),
            crate_dir / "src" / "lib.rs": _render_starter_verus_lib(name, crate_slug),
            build_sh_path: _render_starter_build_sh(crate_slug),
            root / "AGENTS.md": _render_agents_md(name, fw, crate_slug, eff_domain),
        }
        if scaffold_local_plugin:
            files[qual_dir / "domain_plugin.py"] = _render_custom_domain_plugin(eff_domain)

    written: List[str] = []
    skipped: List[str] = []
    for fpath, content in files.items():
        if fpath.exists() and not force:
            skipped.append(str(fpath.relative_to(root)))
            continue
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")
        if fpath in exec_paths:
            fpath.chmod(0o755)
        written.append(str(fpath.relative_to(root)))

    return {
        "framework": fw,
        "root": str(root),
        "manifest": manifest_name,
        "domain": eff_domain,
        "domain_plugin": eff_plugin,
        "status": "UNQUALIFIED",
        "written": written,
        "skipped": skipped,
    }


def _load_arrays_file(path: Path) -> Dict[str, np.ndarray]:
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON object of arrays in {path}")
        return {str(k): np.asarray(v, dtype=np.float64) for k, v in raw.items()}
    with np.load(path, allow_pickle=False) as z:
        return {str(k): np.asarray(z[k]) for k in z.files}


def _compare_array_dicts(
    ref: Mapping[str, np.ndarray],
    cand: Mapping[str, np.ndarray],
) -> Tuple[Dict[str, Dict[str, Any]], float, float, List[str]]:
    per_key: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []
    worst_abs = 0.0
    worst_rel = 0.0

    ref_keys = set(ref.keys())
    cand_keys = set(cand.keys())
    if not ref_keys:
        errors.append("Oracle contains zero arrays (refusing vacuous comparison)")
    if ref_keys != cand_keys:
        missing = sorted(ref_keys - cand_keys)
        extra = sorted(cand_keys - ref_keys)
        errors.append(f"Key mismatch (missing={missing}, extra={extra})")

    for k in sorted(ref_keys & cand_keys):
        a = np.asarray(ref[k], dtype=np.float64)
        b = np.asarray(cand[k], dtype=np.float64)
        if a.shape != b.shape:
            errors.append(f"Shape mismatch for '{k}': ref={a.shape} vs cand={b.shape}")
            continue
        if a.size == 0:
            errors.append(f"Array '{k}' is empty (refusing vacuous comparison)")
            continue
        if not (
            np.array_equal(np.isnan(a), np.isnan(b))
            and np.array_equal(np.isposinf(a), np.isposinf(b))
            and np.array_equal(np.isneginf(a), np.isneginf(b))
        ):
            errors.append(f"Non-finite (NaN/+Inf/-Inf) mask mismatch for '{k}'")
            continue
        fin_a = np.isfinite(a)
        if not np.any(fin_a):
            per_key[k] = {"shape": list(a.shape), "max_abs": 0.0, "max_rel": 0.0}
            continue
        diff = np.abs(a[fin_a] - b[fin_a])
        denom = np.maximum(np.abs(a[fin_a]), 1e-30)
        ma = float(np.max(diff))
        mr = float(np.max(diff / denom))
        worst_abs = max(worst_abs, ma)
        worst_rel = max(worst_rel, mr)
        per_key[k] = {"shape": list(a.shape), "max_abs": ma, "max_rel": mr}
    return per_key, worst_abs, worst_rel, errors


def capture_oracle(
    cmd_template: str,
    *,
    out_dir: Path,
    name: str = "oracle",
    input_path: Optional[Path] = None,
    threads: Sequence[int] = (1,),
    cwd: Optional[Path] = None,
    timeout_s: int = 600,
) -> Dict[str, Any]:
    """Execute a legacy command across `threads`, measure repeatability spread, and freeze `.npz` + `.json`."""
    import tempfile as _tempfile

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError(f"Unsafe oracle name {name!r} (must match [A-Za-z0-9][A-Za-z0-9_-]*)")
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    thread_list = [max(1, int(t)) for t in threads] or [1]
    run_cwd = (cwd or Path.cwd()).resolve()

    raw_tokens = shlex.split(cmd_template)
    if not raw_tokens:
        raise ValueError("Empty oracle capture command")

    in_sha = ""
    in_str = ""
    if input_path is not None:
        ip = input_path.resolve()
        if not ip.is_file():
            raise FileNotFoundError(f"Oracle input file not found: {ip}")
        in_sha = _sha256_file(ip)
        in_str = str(ip)

    per_thread_arrays: Dict[int, Dict[str, np.ndarray]] = {}
    per_thread_wall: Dict[int, float] = {}
    canonical_npz = (out_dir / f"{name}.npz").resolve()
    if not canonical_npz.is_relative_to(out_dir):
        raise ValueError("Oracle output path escapes out_dir")

    with _tempfile.TemporaryDirectory(prefix=f".hepqual_orc_{name}_", dir=str(out_dir)) as tmp:
        tmp_dir = Path(tmp)
        for t in thread_list:
            run_out = tmp_dir / f"run_t{t}.npz"
            argv = [
                tok.replace("{out_npz}", str(run_out))
                .replace("{threads}", str(t))
                .replace("{input}", in_str)
                for tok in raw_tokens
            ]
            env = dict(os.environ)
            env["HEPQUAL_ORACLE_OUT"] = str(run_out)
            env["HEPQUAL_ORACLE_THREADS"] = str(t)
            env["OMP_NUM_THREADS"] = str(t)
            if in_str:
                env["HEPQUAL_ORACLE_INPUT"] = in_str

            t0 = time.perf_counter()
            proc = subprocess.run(argv, cwd=str(run_cwd), env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
            wall = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Legacy oracle command failed at threads={t} (rc={proc.returncode}): {proc.stderr[-1200:] or proc.stdout[-1200:]}"
                )
            if not run_out.is_file():
                raise FileNotFoundError(f"Legacy oracle command succeeded but did not write expected output file: {run_out}")
            arrs = _load_arrays_file(run_out)
            if not arrs or any(np.asarray(v).size == 0 for v in arrs.values()):
                raise ValueError(f"Legacy oracle command wrote empty array archive at threads={t}")
            per_thread_arrays[t] = arrs
            per_thread_wall[t] = float(wall)

        base_t = thread_list[0]
        base_arrs = per_thread_arrays[base_t]
        staged_npz = tmp_dir / f"{name}.staged.npz"
        np.savez(staged_npz, **{k: base_arrs[k] for k in sorted(base_arrs)})
        out_sha = _sha256_file(staged_npz)

        spread_reports: Dict[str, Any] = {}
        max_spread_abs = 0.0
        max_spread_rel = 0.0
        for t in thread_list[1:]:
            pk, wa, wr, errs = _compare_array_dicts(base_arrs, per_thread_arrays[t])
            if errs:
                raise ValueError(f"Legacy oracle inconsistent between threads={base_t} and threads={t}: {'; '.join(errs)}")
            max_spread_abs = max(max_spread_abs, wa)
            max_spread_rel = max(max_spread_rel, wr)
            spread_reports[f"t{base_t}_vs_t{t}"] = {
                "max_abs": wa,
                "max_rel": wr,
                "errors": errs,
                "per_key": pk,
            }

        meta: Dict[str, Any] = {
            "schema": "hepqual.oracle.v1",
            "name": name,
            "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cmd_template": cmd_template,
            "threads_tested": thread_list,
            "baseline_threads": base_t,
            "wall_s_by_threads": {str(k): v for k, v in per_thread_wall.items()},
            "input_file": in_str,
            "input_sha256": in_sha,
            "output_npz": canonical_npz.name,
            "output_sha256": out_sha,
            "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in sorted(base_arrs.items())},
            "repeatability_spread": {
                "max_abs": max_spread_abs,
                "max_rel": max_spread_rel,
                "comparisons": spread_reports,
            },
            "hardware": detect_hardware_fingerprint(),
        }
        meta["metadata_sha256"] = hashlib.sha256(_canonical_json(meta)).hexdigest()
        staged_meta = tmp_dir / f"{name}.staged.json"
        staged_meta.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        meta_path = (out_dir / f"{name}.json").resolve()
        os.replace(staged_npz, canonical_npz)
        os.replace(staged_meta, meta_path)
    return {"metadata_path": str(meta_path), "npz_path": str(canonical_npz), "metadata": meta}


def replay_oracle(
    oracle_json: Path,
    candidate_path: Path,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> Dict[str, Any]:
    """Compare candidate `.npz`/`.json` output against a frozen SHA-256-verified oracle bundle.

    Supports both `hepqual.oracle.v1` (from `verikon oracle capture`) and `verikon.mine.v1`
    (from `verikon mine` coverage-guided legacy mining).
    """
    oracle_json = oracle_json.resolve()
    if not oracle_json.is_file():
        return {"verdict": "ERROR", "detail": f"Oracle metadata not found: {oracle_json}"}
    meta = json.loads(oracle_json.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        return {"verdict": "FAIL", "detail": f"Malformed oracle metadata JSON: {oracle_json}"}

    # Support `verikon.mine.v1` mined legacy oracle bundles seamlessly
    if meta.get("schema") == "verikon.mine.v1":
        raw_npz = str(meta.get("oracle_npz", ""))
        npz_path = Path(raw_npz).resolve() if raw_npz else (oracle_json.parent / f"{meta.get('name', oracle_json.stem)}.npz").resolve()
        if not npz_path.is_file():
            # Fallback to sibling .npz if bundle was moved across directories
            sib = (oracle_json.parent / Path(raw_npz or f"{oracle_json.stem}.npz").name).resolve()
            if sib.is_file():
                npz_path = sib
            else:
                return {"verdict": "ERROR", "detail": f"Mined oracle array archive not found: {npz_path}"}
        actual_sha = _sha256_file(npz_path)
        expected_sha = str(meta.get("oracle_npz_sha256", ""))
        if not expected_sha or actual_sha != expected_sha:
            return {
                "verdict": "FAIL",
                "detail": f"Mined oracle SHA-256 mismatch (expected {expected_sha[:12]}, got {actual_sha[:12]})",
            }
        if not candidate_path.is_file():
            return {"verdict": "ERROR", "detail": f"Candidate output file not found: {candidate_path}"}
        raw_ref = _load_arrays_file(npz_path)
        ref_arrs = {k[len("legacy_"):]: v for k, v in raw_ref.items() if k.startswith("legacy_")}
        if not ref_arrs:
            return {"verdict": "ERROR", "detail": f"Mined oracle archive contains no legacy_* output arrays: {npz_path}"}
        raw_cand = _load_arrays_file(candidate_path)
        cand_arrs = {
            (k[len("legacy_"):] if k.startswith("legacy_") else k): v
            for k, v in raw_cand.items()
            if not k.startswith("in_")
        }
        per_key, worst_abs, worst_rel, errs = _compare_array_dicts(ref_arrs, cand_arrs)
        if errs:
            return {"verdict": "FAIL", "detail": "; ".join(errs), "max_abs": worst_abs, "max_rel": worst_rel, "per_key": per_key}
        failed_keys = []
        for k in sorted(ref_arrs.keys()):
            a = np.asarray(ref_arrs[k], dtype=np.float64)
            b = np.asarray(cand_arrs[k], dtype=np.float64)
            fin = np.isfinite(a) & np.isfinite(b)
            if np.any(fin) and not np.allclose(b[fin], a[fin], rtol=rtol, atol=atol):
                failed_keys.append(f"{k}(max_abs={per_key[k]['max_abs']:.2e}, max_rel={per_key[k]['max_rel']:.2e})")
        verdict = "FAIL" if failed_keys else "PASS"
        n_cases = int(meta.get("minimized_corpus_size", 0))
        detail = (
            f"Tolerance breach against mined oracle '{meta.get('name')}' (rtol={rtol:.1e}, atol={atol:.1e}): {', '.join(failed_keys)}"
            if failed_keys
            else f"Matched mined legacy oracle '{meta.get('name')}' across {n_cases} corpus case(s) and {len(ref_arrs)} output(s) (max_abs={worst_abs:.2e}, max_rel={worst_rel:.2e})"
        )
        return {
            "schema": "verikon.oracle_replay.v1",
            "source_schema": "verikon.mine.v1",
            "verdict": verdict,
            "detail": detail,
            "oracle_name": str(meta.get("name", "")),
            "oracle_sha256": actual_sha,
            "minimized_corpus_size": n_cases,
            "coverage": dict(meta.get("coverage") or {}),
            "rtol": float(rtol),
            "atol": float(atol),
            "max_abs": worst_abs,
            "max_rel": worst_rel,
            "per_key": per_key,
        }

    rec_meta_sha = str(meta.get("metadata_sha256", ""))
    core_meta = {k: v for k, v in meta.items() if k != "metadata_sha256"}
    exp_meta_sha = hashlib.sha256(_canonical_json(core_meta)).hexdigest()
    if len(rec_meta_sha) != 64 or rec_meta_sha != exp_meta_sha:
        return {"verdict": "FAIL", "detail": f"Oracle metadata_sha256 verification failed: {oracle_json}"}

    out_name = str(meta.get("output_npz", ""))
    if not out_name or "/" in out_name or "\\" in out_name or ".." in out_name:
        return {"verdict": "FAIL", "detail": f"Unsafe output_npz filename in oracle metadata: {out_name!r}"}
    npz_path = (oracle_json.parent / out_name).resolve()
    if not npz_path.is_relative_to(oracle_json.parent):
        return {"verdict": "FAIL", "detail": f"Oracle archive path escapes oracle directory: {npz_path}"}
    if not npz_path.is_file():
        return {"verdict": "ERROR", "detail": f"Oracle array archive not found: {npz_path}"}

    actual_sha = _sha256_file(npz_path)
    expected_sha = str(meta.get("output_sha256", ""))
    if not expected_sha or actual_sha != expected_sha:
        return {
            "verdict": "FAIL",
            "detail": f"Oracle archive SHA-256 mismatch (expected {expected_sha[:12]}, got {actual_sha[:12]})",
        }

    if not candidate_path.is_file():
        return {"verdict": "ERROR", "detail": f"Candidate output file not found: {candidate_path}"}

    ref_arrs = _load_arrays_file(npz_path)
    cand_arrs = _load_arrays_file(candidate_path)
    per_key, worst_abs, worst_rel, errs = _compare_array_dicts(ref_arrs, cand_arrs)

    if errs:
        return {
            "verdict": "FAIL",
            "detail": "; ".join(errs),
            "max_abs": worst_abs,
            "max_rel": worst_rel,
            "per_key": per_key,
        }

    failed_keys: List[str] = []
    for k in sorted(ref_arrs.keys()):
        a = np.asarray(ref_arrs[k], dtype=np.float64)
        b = np.asarray(cand_arrs[k], dtype=np.float64)
        fin = np.isfinite(a) & np.isfinite(b)
        if np.any(fin) and not np.allclose(b[fin], a[fin], rtol=rtol, atol=atol):
            failed_keys.append(f"{k}(max_abs={per_key[k]['max_abs']:.2e}, max_rel={per_key[k]['max_rel']:.2e})")

    spread = meta.get("repeatability_spread", {}) if isinstance(meta.get("repeatability_spread"), Mapping) else {}
    verdict = "FAIL" if failed_keys else "PASS"
    detail = (
        f"Tolerance breach (rtol={rtol:.1e}, atol={atol:.1e}): {', '.join(failed_keys)}"
        if failed_keys
        else f"Matched frozen oracle '{meta.get('name')}' across {len(ref_arrs)} array(s) (max_abs={worst_abs:.2e}, max_rel={worst_rel:.2e})"
    )
    return {
        "schema": "hepqual.oracle_replay.v1",
        "verdict": verdict,
        "detail": detail,
        "oracle_name": str(meta.get("name", "")),
        "oracle_sha256": actual_sha,
        "rtol": float(rtol),
        "atol": float(atol),
        "legacy_repeatability_spread": {
            "max_abs": float(spread.get("max_abs", 0.0)),
            "max_rel": float(spread.get("max_rel", 0.0)),
        },
        "max_abs": worst_abs,
        "max_rel": worst_rel,
        "per_key": per_key,
    }
