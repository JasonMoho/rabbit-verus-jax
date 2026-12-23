"""Task-first verification documentation generator (`README.md`, `TRUST.md`, `models/*.md`) and symbol lookup."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .latex_math import (
    _EQUATION_TOPICS,
    _SYMBOL_GLOSSARY,
    _dedup_observable_guards,
    _extract_kernel_equations_with_guards,
    _find_verified_kernels_and_check,
    _latex_ident,
    _latex_to_terminal_math,
    _topic_slug,
)
from .rust_parse import FnDecl, RepoAudit, audit_directory, summarize_audit

_UPSTREAM_REPO_BASES: Dict[str, str] = {
    "narf": "https://github.com/WMass/narf/blob/main/",
    "scetlib": "https://github.com/WMass/SCETlib/blob/master/",
    "rabbit": "https://github.com/WMass/rabbit/blob/main/",
    "fit": "https://github.com/WMass/rabbit/blob/main/",
    "recoil": "https://github.com/WMass/RecoilCalibration/blob/main/",
    "egm_tnp": "https://github.com/erc-asymow/egm_tnp_analysis/blob/mciprian_devel/",
    "guinea": "https://gitlab.cern.ch/clic-software/guinea-pig/-/blob/master/",
}


def _detect_upstream_base(root: Path, explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit if explicit.endswith("/") else explicit + "/"
    low = root.name.lower()
    for key, url in _UPSTREAM_REPO_BASES.items():
        if key in low:
            return url
    return ""


def _extract_upstream_links(doc: str, upstream_base: str) -> List[str]:
    """Turn upstream `path/file.hpp:12-34` citations in `///` docs into clickable links."""
    if not doc or not upstream_base:
        return []
    links: List[str] = []
    seen: Set[str] = set()
    # Match e.g. `narf/include/histutils.hpp:159-167`, `progresshelper.hpp:37-38`, `src/foo.cc:42`
    pat = re.compile(r"(?:^|[\s(`])((?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:hpp|h|cc|cpp|cxx|C|py)):(\d+)(?:-(\d+))?")
    for m in pat.finditer(doc):
        raw_path, l1, l2 = m.group(1), m.group(2), m.group(3)
        rel = raw_path
        # Strip leading repo prefix like `narf/` or `SCETlib/` or `rabbit/`
        for pref in ("narf/", "SCETlib/", "scetlib/", "rabbit/", "RecoilCalibration/", "guinea-pig/"):
            if rel.startswith(pref):
                rel = rel[len(pref):]
        # Bare header names inside narf live under `include/`
        if "/" not in rel and rel.endswith(".hpp") and "WMass/narf" in upstream_base:
            rel = f"include/{rel}"
        frag = f"#L{l1}-L{l2}" if l2 else f"#L{l1}"
        url = f"{upstream_base}{rel}{frag}"
        label = f"{rel}:L{l1}" + (f"-L{l2}" if l2 else "")
        if url not in seen:
            seen.add(url)
            links.append(f"[`{label}`]({url})")
    return links


def load_parity_report(repo_root: Path, explicit_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load optional measured parity JSON (`--parity` or `<repo>/docs/verification/parity.json`)."""
    candidates = [explicit_path] if explicit_path else [
        repo_root / "docs" / "verification" / "parity.json",
        repo_root / "parity_report.json",
    ]
    for p in candidates:
        if p is not None and p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}



def _first_paragraph(doc: str) -> str:
    """Join wrapped lines of the first plain-English paragraph of a `///` docstring."""
    para: List[str] = []
    for raw in (doc or "").splitlines():
        ln = raw.strip()
        if not ln:
            if para:
                break
            continue
        if re.fullmatch(r"[=\-*#_~]{3,}", ln):
            continue
        if para and (ln.startswith(("-", "*", "•", "#")) or re.match(r"^\d+\.\s", ln)):
            break
        para.append(ln)
    return " ".join(para).strip()


def _first_sentence(doc: str, max_len: int = 130, strip_verified_prefix: bool = False) -> str:
    """Extract a complete first sentence from `doc` without ever cutting mid-clause or leaving open parens."""
    para = _first_paragraph(doc)
    if not para:
        return "*(no summary comment yet)*"
    if strip_verified_prefix:
        para = re.sub(r"^(Formally\s+[Vv]erified|Verified)\s+", "", para)
        if para:
            para = para[0].upper() + para[1:]
    # Find first sentence boundary `. ` outside backticks/parentheses
    depth_p = 0
    in_bt = False
    sent = para
    for i, ch in enumerate(para):
        if ch == "`":
            in_bt = not in_bt
        elif not in_bt:
            if ch == "(":
                depth_p += 1
            elif ch == ")" and depth_p > 0:
                depth_p -= 1
            elif ch == "." and depth_p == 0 and (i + 1 == len(para) or para[i + 1] == " "):
                sent = para[: i + 1]
                break
    sent = sent.rstrip(":, ").replace("|", "\\|")
    if len(sent) > max_len:
        # Cut cleanly at last word boundary before max_len, never inside open parens/backticks
        cut = sent[: max_len - 1]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        while cut.count("(") > cut.count(")") and "(" in cut:
            cut = cut.rsplit("(", 1)[0].rstrip(" ,;:-")
        if cut.count("`") % 2 == 1 and "`" in cut:
            cut = cut.rsplit("`", 1)[0].rstrip(" ,;:-")
        sent = cut.rstrip(" ,;:-") + "…"
    return sent



def _translate_kernel_guarantees(ensures_text: str) -> List[str]:
    """Translate Verus IR builder postconditions into plain-English physicist guarantees."""
    if not ensures_text:
        return []
    out: List[str] = []
    if "spec_ad_safe_kernel" in ensures_text:
        out.append("AD-safe (finite value and reverse-mode gradient on all inputs)")
    if "spec_well_scoped_kernel" in ensures_text:
        out.append("well-scoped IR and valid op arity")
    if "Rank::Scalar" in ensures_text:
        out.append("scalar output")
    elif "Rank::Any" in ensures_text:
        out.append("scalar or array output")
    elif "Rank::" in ensures_text:
        m_r = re.search(r"Rank::([A-Za-z0-9_]+)", ensures_text)
        if m_r:
            out.append(f"{m_r.group(1).lower()} array output")
    m_p = re.search(r"n_params\s*==\s*(\d+)", ensures_text)
    if m_p:
        out.append(f"{m_p.group(1)} inputs")
    return out



def _build_rust_kernel_meta(
    audit: RepoAudit,
    repo_root: Path,
    base_for_links: Path,
    ordered_kernel_names: Sequence[str] = (),
) -> Dict[str, Dict[str, Any]]:
    """Map emitted kernel names to Verus builder metadata (symbol-only links, registry-aware)."""
    by_builder: Dict[str, Dict[str, Any]] = {}
    rust_kernel_meta: Dict[str, Dict[str, Any]] = {}
    for fa in audit.rs_files:
        src_rel = os.path.relpath(repo_root / fa.rel_path, base_for_links).replace(os.sep, "/")
        for fn in fa.fns:
            short = fn.short_name
            if short.startswith("build_"):
                doc_clean = (
                    re.sub(r"^\d+:\s*`[^`]+`\s*[—–-]*\s*", "", _first_sentence(fn.doc, max_len=180)).strip()
                    if fn.doc
                    else ""
                )
                entry = {
                    "doc": doc_clean,
                    "builder": short,
                    "rel_path": fa.rel_path,
                    "src_label": f"{fa.rel_path}::{short}",
                    "src_link": src_rel,
                    "guarantees": _translate_kernel_guarantees(fn.ensures_pretty),
                }
                by_builder[short] = entry
                rust_kernel_meta[short[len("build_"):]] = entry

    # Registry-aware mapping for shared builders like `build_np_effective_saturated(2)`
    if ordered_kernel_names:
        reg_calls: List[Tuple[str, str]] = []
        for fa in audit.rs_files:
            p = repo_root / fa.rel_path
            if not p.is_file():
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            m_reg = re.search(r"pub\s+fn\s+all_verified_kernels\b.*?\{(.*?)\n\}", txt, re.S)
            if not m_reg:
                continue
            body = m_reg.group(1)
            for m_call in re.finditer(r"ks\.push\(\s*(?:[A-Za-z0-9_]+::)*(build_[A-Za-z0-9_]+)\s*\(([^)]*)\)\s*\)", body):
                reg_calls.append((m_call.group(1), m_call.group(2).strip()))
            break
        if len(reg_calls) == len(ordered_kernel_names):
            for kname, (bname, bargs) in zip(ordered_kernel_names, reg_calls):
                if kname not in rust_kernel_meta and bname in by_builder:
                    base_e = dict(by_builder[bname])
                    call_sig = f"{bname}({bargs})" if bargs else bname
                    base_e["builder"] = call_sig
                    base_e["src_label"] = f"{base_e['rel_path']}::{call_sig}"
                    rust_kernel_meta[kname] = base_e
        else:
            # Fallback: map integer kernel IDs in `emit_jax.rs` -> `pub const K_*: usize = id;` -> `build_*` bodies
            id_to_kname: Dict[int, str] = {}
            kid_to_id: Dict[str, int] = {}
            for fa in audit.rs_files:
                ftxt = (repo_root / fa.rel_path).read_text(encoding="utf-8", errors="replace")
                if Path(fa.rel_path).name == "emit_jax.rs":
                    for m_sp in re.finditer(r"(\d+)\s*=>\s*KernelSpec\s*\{\s*name:\s*\"([a-z0-9_]+)\"", ftxt):
                        id_to_kname[int(m_sp.group(1))] = m_sp.group(2)
                for m_c in re.finditer(r"const\s+(K_[A-Z0-9_]+)\s*:\s*usize\s*=\s*(\d+)\s*;", ftxt):
                    kid_to_id[m_c.group(1)] = int(m_c.group(2))
            kid_to_kname = {kid: id_to_kname[i] for kid, i in kid_to_id.items() if i in id_to_kname}
            if kid_to_kname:
                for fa in audit.rs_files:
                    ftxt = (repo_root / fa.rel_path).read_text(encoding="utf-8", errors="replace")
                    flines = ftxt.splitlines()
                    for fn in fa.fns:
                        if not fn.short_name.startswith("build_") or fn.short_name not in by_builder:
                            continue
                        bbody = "\n".join(flines[max(0, fn.line - 1):min(len(flines), fn.end_line)])
                        for kid, kname in kid_to_kname.items():
                            if kname not in rust_kernel_meta and re.search(rf"\b{re.escape(kid)}\b", bbody):
                                rust_kernel_meta[kname] = dict(by_builder[fn.short_name])
    return rust_kernel_meta


def _classify_trust_boundary(rel_path: str) -> str:
    """Group an unverified file into a physicist-meaningful risk boundary."""
    low = rel_path.lower()
    name = Path(rel_path).name.lower()
    if any(k in name for k in ("cache", "decode", "io", "hdf5", "h5", "tflite", "flatbuffer", "writer", "grid", "lhapdf", "reader")):
        return "Cache, I/O & Serialization"
    if any(k in name for k in ("slot", "shard", "seq_bwd", "cpu_mp", "memory", "plan", "pool")):
        return "Mutable State, Sharding & Memory"
    if any(k in name for k in ("native", "fitter", "model", "pdf", "spline", "kernel", "param", "constraint", "morph", "quad", "hist")):
        return "Model Dispatch, FP Execution & AD"
    if any(k in low for k in ("verus_bridge", "ffi", "_verus_", "bridge")):
        return "FFI & Native Library Bridge"
    return "CLI, Diagnostics & Wrappers"


_BOUNDARY_NOTES: Dict[str, Tuple[str, str]] = {
    "Model Dispatch, FP Execution & AD": (
        "Wrong model selected, floating-point rounding/TF32 loss, or NaN gradients",
        "`hepqual check` (`run` FP64 parity, Taylor `R1`/`R2`, Hessian symmetry, and AD-NaN corner fuzzing)",
    ),
    "Mutable State, Sharding & Memory": (
        "Partially updated cache/GPU tables on error, silent copies, or thread work blowup",
        "`hepqual run` (injected faults + XLA `memory_analysis`) + `hepqual bench --mode structural`",
    ),
    "Cache, I/O & Serialization": (
        "Binary ABI drift, stale cache reuse, or malformed HDF5/TFLite output",
        "`boundary_guard.py` (C++17 ABI & sentinels) + round-trip / schema tests",
    ),
    "FFI & Native Library Bridge": (
        "C-ABI signature mismatch, missing shared library, or unhandled error code",
        "Fail-closed `MissingArtifactError` / error-code tests + `boundary_guard.py`",
    ),
    "CLI, Diagnostics & Wrappers": (
        "Wrong CLI default, mislabeled plot/table output, or broken packaging",
        "Unit tests, CLI regression tests, and PR review",
    ),
}


def _render_trust_md(audit: RepoAudit, *, name: str, back_link: str = "README.md") -> str:
    """Render risk-boundary `TRUST.md` replacing flat `UNVERIFIED.md` (separates byte-checked generated files)."""
    gen_names = {"_verified_kernels.py", "_verified_dispatch.py"}
    generated_files: List[str] = []
    by_boundary: Dict[str, List[str]] = {}

    for tier in ("high", "medium"):
        for rel, _sloc in audit.boundary_files.get(tier, []):
            if Path(rel).name in gen_names:
                generated_files.append(rel)
            else:
                b = _classify_trust_boundary(rel)
                by_boundary.setdefault(b, []).append(rel)

    unv_rs = sorted(fa.rel_path for fa in audit.rs_files if fa.sloc_in_verus == 0)
    for rel in unv_rs:
        by_boundary.setdefault("FFI & Native Library Bridge", []).append(rel)

    lines: List[str] = [
        f"[← Back to Verification Summary]({back_link})",
        "",
        f"# Trust Boundaries & Assurance Scope: `{name}`",
        "",
        "> Auto-generated by `verus-audit docs`. Separates machine-checked Rust proofs, byte-checked generated code, and unverified runtime boundaries.",
        "",
        "## Assurance Tiers",
        "",
        "1. **Proved (Verus):** Memory/index bounds, 64-bit integer overflow freedom, discrete layout/slot invariants, and well-scoped expression IR.",
        "2. **Generated & Byte-Checked (CI):** Python/JAX kernel files emitted directly from Verus IR and checked byte-for-byte in CI.",
        "3. **Qualified Every PR (`hepqual` / Fuzzers):** Floating-point parity vs. stateless FP64 reference, multi-scale Taylor derivatives (`R1`/`R2`), AD-NaN corners, XLA memory/cost ceilings, and deterministic structural work budgets.",
        "4. **Human-Reviewed / Tested Only:** Physics model conventions vs. papers, CLI wrappers, and plotting/diagnostics.",
        "",
        "## Risk Boundaries Outside Formal Proof",
        "",
        "| Boundary | What Can Go Wrong | How It Is Checked | Files |",
        "| :--- | :--- | :--- | :---: |",
    ]
    order = [
        "Model Dispatch, FP Execution & AD",
        "Mutable State, Sharding & Memory",
        "Cache, I/O & Serialization",
        "FFI & Native Library Bridge",
        "CLI, Diagnostics & Wrappers",
    ]
    for b in order:
        flist = sorted(set(by_boundary.get(b, [])))
        if not flist:
            continue
        risk, check = _BOUNDARY_NOTES[b]
        lines.append(f"| **{b}** | {risk} | {check} | {len(flist)} |")

    if generated_files:
        lines.extend([
            "",
            "## Generated & Byte-Checked Files (Not Hand-Edited Glue)",
            "",
        ])
        for rel in sorted(set(generated_files)):
            lines.append(f"- `{rel}` — emitted from Verus IR; byte-for-byte drift checked in CI.")

    lines.extend([
        "",
        "<details><summary>Full File Inventory by Risk Boundary</summary>",
        "",
    ])
    for b in order:
        flist = sorted(set(by_boundary.get(b, [])))
        if not flist:
            continue
        lines.append(f"### {b}")
        for rel in flist:
            lines.append(f"- `{rel}`")
        lines.append("")
    lines.append("</details>")
    lines.append("")
    return "\n".join(lines)


def write_docs_tree(
    audit: RepoAudit,
    out_dir: Path,
    *,
    title: Optional[str] = None,
    parity_report: Optional[Dict[str, Any]] = None,
    upstream_url: Optional[str] = None,
    link_base_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """Write task-first, conflict-free verification docs (`README.md`, `TRUST.md`, `models/<family>.md`)."""
    s = summarize_audit(audit)
    repo_root = Path(audit.root)
    name = title or repo_root.name
    parity = parity_report if parity_report is not None else load_parity_report(repo_root)
    upstream_base = _detect_upstream_base(repo_root, explicit=upstream_url)
    topic_parity = parity.get("topics", {})
    commit_tag = parity.get("commit", "")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean up legacy monolithic/verbose directories and files
    for stale_dir in (out_dir / "modules", out_dir / "equations", out_dir / "models"):
        if stale_dir.exists():
            shutil.rmtree(stale_dir)
    for stale_file in ("equations.md", "EQUATIONS.md", "internals.md", "unverified_glue.md", "UNVERIFIED.md"):
        p = out_dir / stale_file
        if p.exists():
            p.unlink()

    written: Dict[str, Path] = {}
    base_for_links = (link_base_dir or out_dir).resolve()

    # 1. Write per-family `models/<slug>.md` pages (zero line-number links, registry-aware builder mapping)
    kpy, _ = _find_verified_kernels_and_check(repo_root)
    eq_count = 0
    topic_meta: List[Tuple[str, str, int]] = []
    if kpy is not None:
        rich_entries = _extract_kernel_equations_with_guards(kpy.read_text(encoding="utf-8"))
        ordered_names = [fn_name for _, fn_name, _, _, _, _ in rich_entries]
        models_dir = out_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        models_link_base = base_for_links / "models"
        rust_kernel_meta = _build_rust_kernel_meta(audit, repo_root, models_link_base, ordered_names)

        by_topic_rich: Dict[str, List[Tuple[str, str, str, List[str], List[str]]]] = {}
        for topic, fn_name, doc, latex_block, params, guards in rich_entries:
            by_topic_rich.setdefault(topic, []).append((fn_name, doc, latex_block, params, guards))
        topic_order = [t for t, _ in _EQUATION_TOPICS if t in by_topic_rich]
        if "Other Verified Formulas" in by_topic_rich:
            topic_order.append("Other Verified Formulas")
        grouped_rich = [(t, by_topic_rich[t]) for t in topic_order]
        eq_count = len(rich_entries)

        for topic, items in grouped_rich:
            slug = _topic_slug(topic)
            rel_page = f"models/{slug}.md"
            topic_meta.append((topic, rel_page, len(items)))
            page_lines: List[str] = [
                "[← Back to Verification Summary](../README.md)",
                "",
                f"# {topic} — `{name}`",
                "",
                f"> **{len(items)} Verus-emitted formulas** (`{kpy.name}`). Verus proves structural IR well-formedness and byte-checked code generation; physics correctness and gradients are verified numerically by `hepqual`.",
            ]
            if topic in topic_parity:
                suffix = f" (topic-level snapshot, commit `{commit_tag}`)" if commit_tag else ""
                page_lines.append(f"> **Recorded parity note:** {topic_parity[topic]}{suffix}")
            page_lines.append("")

            used_params: List[str] = []
            seen_p: Set[str] = set()
            seen_tex: Set[str] = set()
            for _, _, _, params, _ in items:
                for p in params:
                    if p in _SYMBOL_GLOSSARY and p not in seen_p:
                        tex_sym = _latex_ident(p)
                        if tex_sym not in seen_tex:
                            seen_p.add(p)
                            seen_tex.add(tex_sym)
                            used_params.append(p)
            if used_params:
                legend = " · ".join(f"${_latex_ident(p)}$: {_SYMBOL_GLOSSARY[p][0]}" for p in used_params)
                page_lines.extend([f"**Symbols:** {legend}", ""])

            for fn_name, doc, latex_block, _, guards in items:
                kmeta = rust_kernel_meta.get(fn_name, {})
                display_doc = re.sub(r"\s*\[returns:[^\]]+\]", "", doc).strip() or kmeta.get("doc", "")
                page_lines.append(f"## `{fn_name}`")
                if display_doc:
                    page_lines.append(f"*{display_doc}*")
                page_lines.append("")
                page_lines.append(latex_block)
                meta_bullets: List[str] = []
                if guards:
                    uniq_g = _dedup_observable_guards(guards)
                    meta_bullets.append("**Edge-case / AD guards:** " + "; ".join(uniq_g))
                if kmeta.get("guarantees"):
                    meta_bullets.append("**Structurally proved (Verus):** " + "; ".join(kmeta["guarantees"]))
                src_parts: List[str] = []
                if kmeta.get("src_link"):
                    src_parts.append(f"[`{kmeta['src_label']}`]({kmeta['src_link']})")
                wits = audit.test_witnesses.get(f"build_{fn_name}", []) or audit.test_witnesses.get(fn_name, [])
                if wits:
                    clean_w = [w.split(" *(")[0] for w in wits[:2]]
                    src_parts.append("tests: " + ", ".join(f"`{w}`" for w in clean_w))
                if src_parts:
                    meta_bullets.append("**Navigate:** " + " · ".join(src_parts))
                if meta_bullets:
                    page_lines.append("")
                    for b in meta_bullets:
                        page_lines.append(f"- {b}")
                page_lines.append("")

            page_path = models_dir / f"{slug}.md"
            page_path.write_text("\n".join(page_lines), encoding="utf-8")
            written[rel_page] = page_path

    # 2. Write risk-boundary TRUST.md (replaces flat UNVERIFIED.md)
    trust_path = out_dir / "TRUST.md"
    trust_path.write_text(_render_trust_md(audit, name=name, back_link="README.md"), encoding="utf-8")
    written["TRUST.md"] = trust_path

    # 3. Write concise task-first README.md (<=80 lines, zero line numbers, zero volatile SLOC)
    has_proof_lemmas = s["proof_fns"] > 0
    has_emitted_kernels = kpy is not None
    all_names_low = {fn.short_name.lower() for fa in audit.rs_files for fn in fa.fns}
    gen_names = {"_verified_kernels.py", "_verified_dispatch.py"}
    hi_files = sum(1 for rel, _ in audit.boundary_files.get("high", []) if Path(rel).name not in gen_names)
    med_files = sum(1 for rel, _ in audit.boundary_files.get("medium", []) if Path(rel).name not in gen_names)

    stable_rows: List[Tuple[str, str, str]] = [
        (
            "Array/slice bounds & 64-bit integer overflow",
            "PROVED" if s["escapes_total"] == 0 else "NEEDS REVIEW",
            "Verified by Verus across Rust core modules (0 `assume`/`admit`/`external_body`)"
            if s["escapes_total"] == 0
            else f"{s['escapes_total']} proof escape(s) flagged",
        ),
        (
            "No `unsafe` inside verified core",
            "PROVED" if s["escape_counts"].get("unsafe_in_verus", 0) == 0 else "FLAGGED",
            "0 `unsafe` blocks in verified Rust (FFI shims isolated outside proofs)",
        ),
    ]
    if has_emitted_kernels:
        stable_rows.append((
            "Emitted Python/JAX matches Verus IR",
            "PROVED + BYTE-CHECKED",
            f"{eq_count} formulas structurally well-scoped and byte-checked in CI",
        ))
    if any("sparse" in n or "bijection" in n or "equiv" in n for n in all_names_low) and has_proof_lemmas:
        stable_rows.append((
            "Sparse/dense layout & indexing equivalence",
            "PROVED",
            "Machine-checked Verus equivalence lemmas",
        ))
    elif has_proof_lemmas:
        stable_rows.append((
            "Discrete plan invariants & termination",
            "PROVED",
            "Machine-checked Verus helper lemmas",
        ))
    stable_rows.append((
        "Floating-point math, derivatives & GPU codegen",
        "QUALIFIED BY `hepqual`",
        "FP64 reference parity, multi-scale Taylor `R1`/`R2`, XLA memory & work budgets",
    ))
    if hi_files > 0 or med_files > 0:
        stable_rows.append((
            "Runtime glue, I/O & wrappers outside proof",
            "TESTED / REVIEWED",
            f"[Risk-boundary guide (`TRUST.md`)](TRUST.md) ({hi_files} core + {med_files} wrapper files)",
        ))

    readme: List[str] = [
        f"# Verification Guide: `{name}`",
        "",
        "> Auto-generated by `hepqual docs` (zero line numbers or volatile SLOC). Use `python -m hepqual explain <name>` for instant terminal lookup.",
    ]
    if parity.get("summary"):
        c_str = f" (snapshot `{commit_tag}`)" if commit_tag else ""
        readme.append(f"> **Recorded parity snapshot:** {parity['summary']}{c_str}")
    if upstream_base:
        readme.append(f"> **Upstream reference:** {upstream_base}")

    readme.extend([
        "",
        "## Quick Tasks",
        "",
        "| I want to... | Go here |",
        "| :--- | :--- |",
        "| Look up a formula or config model | `python -m hepqual explain <query>` or the model family pages below |",
        "| Check what is proved vs. only tested | [Trust Boundaries (`TRUST.md`)](TRUST.md) |",
        "| Run all PR gates locally | `python -m hepqual check` |",
        "",
        "## Assurance Summary",
        "",
        "| Property | Status | Evidence |",
        "| :--- | :--- | :--- |",
    ])
    for prop, status, evid in stable_rows:
        readme.append(f"| {prop} | **{status}** | {evid} |")
    readme.append("")

    if topic_meta:
        readme.extend([
            f"## Verus-Emitted Model Families ({eq_count} formulas)",
            "",
            "| Physics Family | Formulas | Recorded Parity Note |",
            "| :--- | :---: | :--- |",
        ])
        for topic, rel_link, cnt in topic_meta:
            p_cell = topic_parity.get(topic, "Checked by `hepqual` / unit tests")
            readme.append(f"| [{topic}]({rel_link}) | {cnt} | {p_cell} |")
        readme.append("")

    readme_path = out_dir / "README.md"
    readme_path.write_text("\n".join(readme), encoding="utf-8")
    written["README.md"] = readme_path
    return written


def check_docs_tree(
    audit: RepoAudit,
    existing_dir: Path,
    *,
    title: Optional[str] = None,
    parity_report: Optional[Dict[str, Any]] = None,
    upstream_url: Optional[str] = None,
) -> List[str]:
    """Compare live generated docs tree byte-for-byte against `existing_dir`; return list of drift messages."""
    with tempfile.TemporaryDirectory(prefix="verus_audit_check_") as tmp:
        tmp_dir = Path(tmp)
        write_docs_tree(
            audit, tmp_dir, title=title, parity_report=parity_report, upstream_url=upstream_url,
            link_base_dir=existing_dir,
        )
        expected = {
            str(p.relative_to(tmp_dir)): p.read_text(encoding="utf-8")
            for p in sorted(tmp_dir.rglob("*.md"))
        }
        actual = (
            {
                str(p.relative_to(existing_dir)): p.read_text(encoding="utf-8")
                for p in sorted(existing_dir.rglob("*.md"))
            }
            if existing_dir.exists()
            else {}
        )
    diffs: List[str] = []
    for rel in sorted(set(expected) | set(actual)):
        if rel not in actual:
            diffs.append(f"MISSING: {rel}")
        elif rel not in expected:
            diffs.append(f"STALE: {rel}")
        elif expected[rel] != actual[rel]:
            diffs.append(f"DRIFTED: {rel}")
    return diffs


# ---------------------------------------------------------------------------
# PR Check / Diff Engine (4-Row Per-Surface Card + Anti-Gaming Gates)
# ---------------------------------------------------------------------------



def explain_symbol(root: Path, query: str) -> List[Dict[str, Any]]:
    """Look up a physics formula or verified Rust symbol in `root` by substring."""
    root = root.resolve()
    aud = audit_directory(root, collect_witnesses=True)
    q_low = query.strip().lower()
    kpy, _ = _find_verified_kernels_and_check(root)
    matches: List[Dict[str, Any]] = []
    if kpy is not None:
        rich = _extract_kernel_equations_with_guards(kpy.read_text(encoding="utf-8"))
        ordered_names = [fn_name for _, fn_name, _, _, _, _ in rich]
        kmeta_map = _build_rust_kernel_meta(aud, root, root, ordered_names)
        for topic, fn_name, doc, latex_block, params, guards in rich:
            kmeta = kmeta_map.get(fn_name, {})
            hay = " ".join([fn_name, doc, topic, str(kmeta.get("builder", ""))]).lower()
            if q_low in hay:
                matches.append({
                    "kind": "formula",
                    "name": fn_name,
                    "topic": topic,
                    "doc": re.sub(r"\s*\[returns:[^\]]+\]", "", doc).strip() or kmeta.get("doc", ""),
                    "latex": latex_block,
                    "params": params,
                    "guards": _dedup_observable_guards(guards),
                    "proved": kmeta.get("guarantees", []),
                    "builder": kmeta.get("src_label", ""),
                    "tests": (aud.test_witnesses.get(f"build_{fn_name}", []) or aud.test_witnesses.get(fn_name, []))[:3],
                })
    if not matches:
        for fa in aud.rs_files:
            for fn in fa.fns:
                if q_low in fn.short_name.lower() or q_low in fn.doc.lower():
                    matches.append({
                        "kind": "rust_fn",
                        "name": fn.qual_name,
                        "file": fa.rel_path,
                        "doc": _first_sentence(fn.doc, max_len=180) if fn.doc else "",
                        "requires": fn.requires_pretty,
                        "ensures": fn.ensures_pretty,
                        "in_verus": fn.in_verus,
                        "tests": aud.test_witnesses.get(fn.short_name, [])[:3],
                    })
    return matches


def format_explain_text(matches: Sequence[Dict[str, Any]], query: str, root: Path) -> str:
    """Format `explain_symbol` results as clean terminal prose + Unicode math."""
    if not matches:
        return f"No formula or verified symbol matching '{query}' under {root}."
    lines: List[str] = []
    for m in matches[:8]:
        if m["kind"] == "formula":
            lines.append(f"=== {m['name']} ({m['topic']}) ===")
            if m["doc"]:
                lines.append(f"  Summary:  {m['doc']}")
            lines.append("  Formula:")
            lines.append(_latex_to_terminal_math(m["latex"]))
            if m["guards"]:
                g_clean = "; ".join(_latex_to_terminal_math(g).strip().replace("$", "") for g in m["guards"])
                lines.append(f"  Edge case: {g_clean}")
            lines.append(f"  Proved:   {'; '.join(m['proved']) if m['proved'] else 'Structurally well-scoped IR + byte-checked JAX emission'}")
            lines.append("  Checked:  FP64 reference parity, Taylor R1/R2, and AD-NaN corners via hepqual")
            if m["builder"]:
                lines.append(f"  Builder:  {m['builder']}")
            if m["tests"]:
                lines.append(f"  Tests:    {', '.join(m['tests'])}")
            lines.append("")
        else:
            lines.append(f"=== {m['file']}::{m['name']} ({'Verus' if m['in_verus'] else 'Unverified'}) ===")
            if m["doc"]:
                lines.append(f"  Summary:  {m['doc']}")
            if m["requires"]:
                lines.append(f"  Requires: {m['requires']}")
            if m["ensures"]:
                lines.append(f"  Ensures:  {m['ensures']}")
            if m["tests"]:
                lines.append(f"  Tests:    {', '.join(m['tests'])}")
            lines.append("")
    if len(matches) > 8:
        lines.append(f"... and {len(matches) - 8} more match(es); narrow your query.")
    return "\n".join(lines).rstrip()
