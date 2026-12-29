"""Behavioral Native-Engine Review Card (`hepqual/behavior_card.py`).

Produces a compact, scientist-readable behavioral summary explicitly partitioned
into 4 honest sections so reviewers never mistake absent evidence for formal proof:
  1. PROVED (Verus): bounds/index/memory safety, `--no-cheating` status,
     `exec_allows_no_decreases_clause` count.
  2. ASSUMED (Trusted Boundary): `project_trusted_axioms` count + `file:line`,
     `std_axioms` count, unverified glue file count.
  3. OBSERVED (Parity & Delta): exact `max_abs` / `max_rel` shifts, affected
     observables/events, typed-cut boundary witnesses (if any cut changed).
  4. UNKNOWN / UNTESTED: explicitly lists unexercised targets (e.g. GPU not run,
     untested config branches, missing delta receipt).
"""

from __future__ import annotations

import hashlib as _hashlib
import html as _html
import re as _re
from typing import Any, Dict, List, Mapping, Optional, Sequence


def _fmt_shift(val: Any) -> str:
    if val is None:
        return "n/a"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    if fv == 0.0:
        return "0.0"
    return f"{fv:.2e}"


def build_behavior_card(
    *,
    frameworks: Sequence[str] = (),
    changed_files: Sequence[str] = (),
    evidence: Optional[Mapping[str, Any]] = None,
    audit_summaries: Optional[Mapping[str, Mapping[str, Any]]] = None,
    findings: Sequence[Mapping[str, Any]] = (),
    cut_diffs: Optional[Sequence[Mapping[str, Any]]] = None,
    untested_items: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build a 4-section Behavioral Native-Engine Review Card from structured evidence."""
    ev = dict(evidence or {})
    vb_map: Mapping[str, Mapping[str, Any]] = ev.get("verus_build") or {}
    va_map: Mapping[str, Mapping[str, Any]] = ev.get("verus_audit") or {}
    qual_map: Mapping[str, Mapping[str, Any]] = ev.get("qualification") or {}
    delta_map: Mapping[str, Mapping[str, Any]] = ev.get("delta") or {}
    st_map: Mapping[str, Mapping[str, Any]] = ev.get("structural") or {}
    cmp_map: Mapping[str, Mapping[str, Any]] = ev.get("compare") or {}
    dc_map: Mapping[str, Mapping[str, Any]] = ev.get("diff_coverage") or {}
    summaries: Mapping[str, Mapping[str, Any]] = audit_summaries or {}

    def _base_fw(key: str, rec: Any) -> str:
        if isinstance(rec, Mapping):
            rfw = str(rec.get("framework") or "").strip()
            if rfw:
                return rfw
        return key.split("::", 1)[0]

    def _has_fw_entry(bucket: Mapping[str, Any], fw_name: str) -> bool:
        prefix = f"{fw_name}::"
        return any(k == fw_name or k.startswith(prefix) for k in bucket)

    fws = list(dict.fromkeys(
        list(frameworks)
        + list(vb_map.keys())
        + list(va_map.keys())
        + [_base_fw(k, r) for k, r in qual_map.items()]
        + list(delta_map.keys())
        + list(summaries.keys())
    ))

    # ------------------------------------------------------------------
    # 1. PROVED (Verus)
    # ------------------------------------------------------------------
    passed_vb = sorted(fw for fw, r in vb_map.items() if str(r.get("verdict", "")) == "PASS")
    failed_vb = sorted(fw for fw, r in vb_map.items() if str(r.get("verdict", "")) != "PASS")

    total_new_escapes = 0
    total_existing_escapes: Optional[int] = None
    no_decreases_details: List[str] = []
    no_decreases_count: Optional[int] = None
    no_cheating_flags: List[bool] = []

    for fw, r in sorted(vb_map.items()):
        if "no_cheating" in r:
            no_cheating_flags.append(bool(r["no_cheating"]))
        if "no_decreases_clauses" in r:
            no_decreases_count = (no_decreases_count or 0) + int(r["no_decreases_clauses"])
            for item in (r.get("no_decreases_details") or []):
                if isinstance(item, Mapping):
                    no_decreases_details.append(f"{item.get('file', '?')}:{item.get('line', '?')}")
                else:
                    no_decreases_details.append(str(item))

    def _extract_int_or_len(val: Any) -> Optional[int]:
        if isinstance(val, bool) or val is None:
            return None
        if isinstance(val, int):
            return val
        if isinstance(val, (list, tuple)):
            return len(val)
        return None

    def _absorb_proved_summary(hs: Mapping[str, Any]) -> None:
        nonlocal no_decreases_count, total_existing_escapes
        nd_raw = hs.get("no_decreases_clauses")
        if nd_raw is None:
            nd_raw = hs.get("exec_allows_no_decreases_clause")
        nd_n = _extract_int_or_len(nd_raw)
        if nd_n is not None:
            no_decreases_count = (no_decreases_count or 0) + nd_n
            det_list = hs.get("no_decreases_details") or (nd_raw if isinstance(nd_raw, (list, tuple)) else [])
            for item in det_list:
                if isinstance(item, Mapping):
                    no_decreases_details.append(f"{item.get('file', '?')}:{item.get('line', '?')}")
                else:
                    no_decreases_details.append(str(item))
        esc_n = _extract_int_or_len(hs.get("escapes_total"))
        if esc_n is not None:
            total_existing_escapes = (total_existing_escapes or 0) + esc_n

    for fw, rep in sorted(va_map.items()):
        if not isinstance(rep, Mapping):
            continue
        th = (rep.get("surfaces") or {}).get("trust_hygiene") or {}
        if isinstance(th, Mapping):
            total_new_escapes += int(th.get("new_escape_hatches", 0))
        if fw not in summaries:
            hs_cand = rep.get("head_summary")
            if isinstance(hs_cand, Mapping):
                _absorb_proved_summary(hs_cand)
            else:
                # Extract directly from top-level `verus_audit` report or `surfaces.trust_hygiene`
                src_map: Dict[str, Any] = {}
                if isinstance(th, Mapping):
                    src_map.update(th)
                src_map.update(rep)
                _absorb_proved_summary(src_map)

    for fw, hs in sorted(summaries.items()):
        if isinstance(hs, Mapping):
            _absorb_proved_summary(hs)

    has_escape_blocker = (
        total_new_escapes > 0
        or (total_existing_escapes is not None and total_existing_escapes > 0)
        or any(
            str(f.get("kind", "")).startswith(("verus:NEW_ESCAPE_HATCH", "verus:DE_VERIFIED", "verus:NO_DECREASES"))
            for f in findings
        )
    )

    if failed_vb or has_escape_blocker:
        verus_status = "FAIL"
        bounds_safety = "Failed (Verus build failed or proof shortcut detected)"
        no_cheating_status = "FAIL"
    elif passed_vb:
        verus_status = "PASS"
        bounds_safety = f"Memory & bounds safety proved ({', '.join(passed_vb)})"
        if no_cheating_flags and not all(no_cheating_flags):
            no_cheating_status = "FAIL"
        else:
            no_cheating_status = "0 proof shortcuts"
    else:
        verus_status = "NOT_RUN"
        bounds_safety = "Not verified in this run (no Verus build result attached)"
        no_cheating_status = "Not checked"

    proved_bullets: List[str] = [bounds_safety]
    if no_cheating_status == "FAIL":
        proved_bullets.append("Proof integrity: FAIL (proof shortcut detected)")
    elif no_cheating_status == "0 proof shortcuts":
        proved_bullets.append("0 proof shortcuts")
    else:
        proved_bullets.append("Proof shortcuts: not checked")
    if no_decreases_count is None:
        proved_bullets.append("Termination waivers: unknown (source scan not attached)")
    else:
        nd_loc = f" ({', '.join(no_decreases_details[:5])})" if no_decreases_details else ""
        proved_bullets.append(f"Termination waivers: {no_decreases_count}{nd_loc}")

    proved_section: Dict[str, Any] = {
        "verus_build_status": verus_status,
        "bounds_and_memory_safety": bounds_safety,
        "no_cheating_status": no_cheating_status,
        "no_decreases_count": no_decreases_count,
        "no_decreases_details": no_decreases_details,
        "proved_frameworks": passed_vb,
        "bullets": proved_bullets,
    }

    # ------------------------------------------------------------------
    # 2. ASSUMED (Trusted Boundary)
    # ------------------------------------------------------------------
    project_axioms: List[Dict[str, Any]] = []
    project_axioms_raw_count: Optional[int] = None
    std_axioms_count: Optional[int] = None
    unverified_glue_files: List[str] = []
    glue_count_from_summary: Optional[int] = None

    def _absorb_audit_summary(fw_name: str, hs: Mapping[str, Any]) -> None:
        nonlocal project_axioms_raw_count, std_axioms_count, glue_count_from_summary
        sa_n = _extract_int_or_len(hs.get("std_axioms"))
        if sa_n is not None:
            std_axioms_count = (std_axioms_count or 0) + sa_n
        pa_raw = hs.get("project_trusted_axioms")
        pa_n = _extract_int_or_len(pa_raw)
        if pa_n is not None:
            project_axioms_raw_count = (project_axioms_raw_count or 0) + pa_n
        pa_details = hs.get("project_trusted_axiom_details")
        if not pa_details and isinstance(pa_raw, (list, tuple)):
            pa_details = pa_raw
        for ax in (pa_details or []):
            if isinstance(ax, Mapping):
                fpath = str(ax.get("file", "?"))
                line = ax.get("line", "?")
                tgt = str(ax.get("target", ""))
                project_axioms.append({
                    "framework": fw_name,
                    "file": fpath,
                    "line": line,
                    "target": tgt,
                    "loc": f"{fpath}:{line}",
                })
        if "unverified_glue_files" in hs and isinstance(hs["unverified_glue_files"], Sequence) and not isinstance(hs["unverified_glue_files"], (str, bytes)):
            for gf in hs["unverified_glue_files"]:
                if str(gf) not in unverified_glue_files:
                    unverified_glue_files.append(str(gf))
        if "unverified_glue_count" in hs:
            glue_count_from_summary = (glue_count_from_summary or 0) + int(hs["unverified_glue_count"])

    for fw, hs in sorted(summaries.items()):
        if isinstance(hs, Mapping):
            _absorb_audit_summary(fw, hs)

    for fw, rep in sorted(va_map.items()):
        if not isinstance(rep, Mapping):
            continue
        if fw not in summaries:
            hs_cand = rep.get("head_summary")
            if isinstance(hs_cand, Mapping):
                _absorb_audit_summary(fw, hs_cand)
            else:
                th = (rep.get("surfaces") or {}).get("trust_hygiene") or {}
                src_map_a: Dict[str, Any] = {}
                if isinstance(th, Mapping):
                    src_map_a.update(th)
                src_map_a.update(rep)
                _absorb_audit_summary(fw, src_map_a)
        ovb = (rep.get("surfaces") or {}).get("outside_verus_boundary") or {}
        for bucket in ("unverified_rs", "high", "medium"):
            for fp in (ovb.get(bucket) or []):
                if str(fp) not in unverified_glue_files:
                    unverified_glue_files.append(str(fp))

    project_axioms_count: Optional[int]
    if project_axioms_raw_count is not None:
        project_axioms_count = max(project_axioms_raw_count, len(project_axioms))
    elif summaries or any(isinstance(rep, Mapping) and "head_summary" in rep for rep in va_map.values()):
        project_axioms_count = len(project_axioms)
    else:
        project_axioms_count = None

    if glue_count_from_summary is not None:
        unverified_glue_count: Optional[int] = max(glue_count_from_summary, len(unverified_glue_files))
    elif unverified_glue_files or summaries or va_map:
        unverified_glue_count = len(unverified_glue_files)
    else:
        unverified_glue_count = None

    assumed_bullets: List[str] = []
    if project_axioms_count is None:
        assumed_bullets.append("Custom axioms: unknown (source scan not attached)")
    elif project_axioms_count == 0:
        assumed_bullets.append("Custom axioms: 0")
    else:
        locs = ", ".join(
            f"`{a['loc']}` ({a['target']})" if a.get("target") else f"`{a['loc']}`"
            for a in project_axioms[:6]
        )
        more = f" (+{project_axioms_count - 6} more)" if project_axioms_count > 6 else ""
        if locs:
            assumed_bullets.append(f"Custom axioms: {project_axioms_count} — {locs}{more}")
        else:
            assumed_bullets.append(f"Custom axioms: {project_axioms_count}")

    if std_axioms_count is None:
        assumed_bullets.append("Standard-library axioms: unknown (source scan not attached)")
    else:
        assumed_bullets.append(f"Standard-library axioms: {std_axioms_count}")

    if unverified_glue_count is None:
        assumed_bullets.append("Unverified wrapper files: unknown (source scan not attached)")
    else:
        sample = ", ".join(f"`{p}`" for p in unverified_glue_files[:5])
        more_g = f" (+{len(unverified_glue_files) - 5} more)" if len(unverified_glue_files) > 5 else ""
        suffix = f" ({sample}{more_g})" if sample else ""
        assumed_bullets.append(f"Unverified wrapper files: {unverified_glue_count}{suffix}")

    assumed_section: Dict[str, Any] = {
        "project_trusted_axioms_count": project_axioms_count,
        "project_trusted_axioms": project_axioms,
        "std_axioms_count": std_axioms_count,
        "unverified_glue_files_count": unverified_glue_count,
        "unverified_glue_files": unverified_glue_files,
        "bullets": assumed_bullets,
    }

    # ------------------------------------------------------------------
    # 3. OBSERVED (Parity & Delta)
    # ------------------------------------------------------------------
    observed_deltas: Dict[str, Dict[str, Any]] = {}
    observed_bullets: List[str] = []

    def _pick_shift(obj: Mapping[str, Any], aliases: Sequence[str]) -> Any:
        best: Any = None
        best_mag = -1.0
        for ak in aliases:
            av = obj.get(ak)
            if av is None or isinstance(av, bool):
                continue
            try:
                mag = abs(float(av))
            except (TypeError, ValueError):
                continue
            if best is None or mag > best_mag:
                best = av
                best_mag = mag
        return best

    for fw, d in sorted(delta_map.items()):
        obs_raw = d.get("observables")
        if isinstance(obs_raw, Mapping):
            obs_pairs = [(str(k), v) for k, v in sorted(obs_raw.items())]
        elif isinstance(obs_raw, list):
            obs_pairs = [
                (str(v.get("name") or v.get("observable") or f"obs[{idx}]") if isinstance(v, Mapping) else f"obs[{idx}]", v)
                for idx, v in enumerate(obs_raw)
            ]
        else:
            obs_pairs = []
        affected_obs: List[Dict[str, Any]] = []
        for oname, oval in obs_pairs:
            if not isinstance(oval, Mapping):
                continue
            entry: Dict[str, Any] = {
                "observable": oname,
                "max_abs": _pick_shift(oval, ("max_abs", "max_abs_diff", "max_abs_shift")),
                "max_rel": _pick_shift(oval, ("max_rel", "max_rel_diff", "max_rel_shift")),
                "identical": oval.get("identical"),
                "location": oval.get("location") or oval.get("point") or "",
            }
            if "affected_events" in oval:
                entry["affected_events"] = oval["affected_events"]
            affected_obs.append(entry)

        max_abs = _pick_shift(d, ("max_abs_shift", "max_abs_diff", "max_abs"))
        max_rel = _pick_shift(d, ("max_rel_shift", "max_rel_diff", "max_rel"))
        obs_all_zero = all(
            (o.get("identical") is not False)
            and (o.get("max_abs") is None or float(o["max_abs"]) == 0.0)
            and (o.get("max_rel") is None or float(o["max_rel"]) == 0.0)
            for o in affected_obs
        )
        ident = (
            (d.get("identical") is True)
            and (d.get("empty_coverage") is not True)
            and (max_abs is None or float(max_abs) == 0.0)
            and (max_rel is None or float(max_rel) == 0.0)
            and obs_all_zero
        )
        observed_deltas[fw] = {
            "verdict": d.get("verdict"),
            "identical": ident,
            "max_abs_shift": max_abs,
            "max_rel_shift": max_rel,
            "affected_observables": affected_obs,
            "affected_events": d.get("affected_events"),
        }
        if ident and str(d.get("verdict")) == "PASS":
            observed_bullets.append(f"`{fw}` outputs matched bit-for-bit (`0.0` diff)")
        else:
            obs_names = ", ".join(
                f"`{o['observable']}` (max abs `{_fmt_shift(o.get('max_abs'))}`, max rel `{_fmt_shift(o.get('max_rel'))}`)"
                for o in affected_obs[:3]
            )
            ev_txt = f", affected events={d['affected_events']}" if d.get("affected_events") is not None else ""
            obs_txt = f" — {obs_names}" if obs_names else ""
            observed_bullets.append(
                f"`{fw}` output shift ({d.get('verdict')}): max abs `{_fmt_shift(max_abs)}`, max rel `{_fmt_shift(max_rel)}`{ev_txt}{obs_txt}"
            )

    for fw, q in sorted(qual_map.items()):
        tgt_lbl = str(q.get("target", "cpu")).upper()
        verd_lbl = str(q.get("verdict", "UNKNOWN"))
        observed_bullets.append(
            f"`{fw}` {tgt_lbl} parity tests: {'passed' if verd_lbl == 'PASS' else verd_lbl}"
        )

    for m_name, m_rep in sorted((ev.get("mine") or {}).items()):
        if not isinstance(m_rep, Mapping):
            continue
        mcov = m_rep.get("coverage") or {}
        mcls = m_rep.get("classifications") or {}
        br_txt = (
            f"{mcov.get('unique_branches', 0)}/{mcov.get('total_branches', 0)} branches"
            if int(mcov.get("total_branches") or 0) > 0
            else f"{mcov.get('unique_edges', 0)} edges"
        )
        observed_bullets.append(
            f"Legacy mine `{m_name}`: {m_rep.get('minimized_corpus_size', 0)} minimized cases, "
            f"{mcov.get('unique_lines', 0)} lines / {br_txt}, "
            f"{m_rep.get('witness_count', 0)} witness(es) ({', '.join(f'{k}={v}' for k, v in sorted(mcls.items()))})"
        )

    cut_witnesses: List[str] = []
    for cd in (cut_diffs or []):
        for w in (cd.get("witnesses") or []):
            cut_witnesses.append(str(w))
    if cut_witnesses:
        for w in cut_witnesses[:5]:
            observed_bullets.append(f"Typed-cut boundary witness: {w}")
        if len(cut_witnesses) > 5:
            observed_bullets.append(f"Typed-cut boundary witnesses: +{len(cut_witnesses) - 5} more")

    if not observed_bullets:
        observed_bullets.append("No parity, delta, or typed-cut shift observations attached.")

    observed_section: Dict[str, Any] = {
        "deltas": observed_deltas,
        "cut_witnesses": cut_witnesses,
        "qualification_targets": {fw: str(q.get("target", "cpu")) for fw, q in sorted(qual_map.items())},
        "bullets": observed_bullets,
    }

    # ------------------------------------------------------------------
    # 4. UNKNOWN / UNTESTED
    # ------------------------------------------------------------------
    unknown_list: List[str] = []
    dc_uncovered_lines: List[Dict[str, Any]] = []
    dc_uncovered_branches: List[Dict[str, Any]] = []
    dc_missing_files: List[str] = []

    def _add_unknown(msg: str) -> None:
        if msg and msg not in unknown_list:
            unknown_list.append(msg)

    # Highest-priority UNKNOWN / UNTESTED evidence: exact unexercised modified lines & branches
    for dc_fw, dc in sorted(dc_map.items()):
        if not isinstance(dc, Mapping):
            continue
        for mf in list(dc.get("missing_files") or []) + list(dc.get("unmatched_files") or []):
            mf_s = str(mf)
            if mf_s not in dc_missing_files:
                dc_missing_files.append(mf_s)
            _add_unknown(f"Uncovered modified file `{mf_s}` (absent from `{dc_fw}` parity coverage)")
        raw_ul = dc.get("uncovered_lines")
        if isinstance(raw_ul, list):
            for ul in raw_ul:
                if not isinstance(ul, Mapping):
                    continue
                dc_uncovered_lines.append(dict(ul))
                fpath = str(ul.get("file", "?"))
                ln = ul.get("line", "?")
                src = str(ul.get("source", "")).strip().replace("`", "'")
                if len(src) > 80:
                    src = src[:77] + "..."
                snippet = f": `{src}`" if src else ""
                _add_unknown(f"Uncovered modified line `{fpath}:{ln}` (0 parity hits){snippet}")
        elif isinstance(raw_ul, int) and not isinstance(raw_ul, bool) and raw_ul > 0:
            _add_unknown(f"Parity did not execute {raw_ul} modified line(s) in `{dc_fw}`")
        raw_ub = dc.get("uncovered_branches")
        if isinstance(raw_ub, list):
            for ub in raw_ub:
                if not isinstance(ub, Mapping):
                    continue
                dc_uncovered_branches.append(dict(ub))
                fpath = str(ub.get("file", "?"))
                ln = ub.get("line", "?")
                br = str(ub.get("branch", "?"))
                src = str(ub.get("source", "")).strip().replace("`", "'")
                if len(src) > 80:
                    src = src[:77] + "..."
                snippet = f": `{src}`" if src else ""
                _add_unknown(f"Uncovered modified branch `{fpath}:{ln}` (branch `{br}`, 0 parity hits){snippet}")
        elif isinstance(raw_ub, int) and not isinstance(raw_ub, bool) and raw_ub > 0:
            _add_unknown(f"Parity did not execute {raw_ub} modified branch(es) in `{dc_fw}`")

    for fw in fws:
        if fw not in vb_map:
            _add_unknown(f"Verus proof build not run for `{fw}`")
        if not _has_fw_entry(qual_map, fw):
            _add_unknown(f"Parity tests not run for `{fw}`")
        if fw not in delta_map:
            _add_unknown(f"Base-vs-head output comparison not run for `{fw}`")
        if not _has_fw_entry(st_map, fw):
            _add_unknown(f"Runtime/memory check not run for `{fw}`")

    # Explicitly surface unexercised GPU targets
    gpu_targets_passed = sorted({
        _base_fw(k, q)
        for k, q in qual_map.items()
        if str(q.get("target", "cpu")).lower() != "cpu" and str(q.get("verdict", "")) == "PASS"
    })
    if fws and not gpu_targets_passed:
        _add_unknown("GPU not tested (CPU only)")
    elif fws:
        missing_gpu = [fw for fw in fws if fw not in gpu_targets_passed]
        if missing_gpu:
            _add_unknown(f"GPU not tested for {', '.join(f'`{x}`' for x in missing_gpu)}")

    # Surface untested config branches or receipt limitations
    for fw, q in sorted(qual_map.items()):
        for lim in (q.get("limitations") or []):
            _add_unknown(f"`{fw}` limitation: {lim}")
        for branch in (q.get("untested_config_branches") or []):
            _add_unknown(f"`{fw}` untested config branch: `{branch}`")

    # Surface NEEDS_EVIDENCE findings directly
    for f in findings:
        if f.get("severity") == "NEEDS_EVIDENCE":
            _add_unknown(f"{f.get('kind', 'needs_evidence')} (`{f.get('target', '')}`): {f.get('detail', '')}")

    # Dedicated-hardware wall-clock speedup not measured
    if fws and not cmp_map:
        _add_unknown("Wall-clock speedup not benchmarked")

    # Caller-provided explicit untested items
    for item in (untested_items or []):
        _add_unknown(str(item))

    if not unknown_list and not fws:
        _add_unknown("No framework targets exercised in this run.")

    unknown_section: Dict[str, Any] = {
        "items": unknown_list,
        "bullets": unknown_list,
        "diff_coverage_missing_files": dc_missing_files,
        "diff_coverage_uncovered_lines": dc_uncovered_lines,
        "diff_coverage_uncovered_branches": dc_uncovered_branches,
    }

    return {
        "schema": "hepqual.behavior_card.v1",
        "frameworks": fws,
        "proved": proved_section,
        "assumed": assumed_section,
        "observed": observed_section,
        "unknown_untested": unknown_section,
    }


def render_behavior_card_markdown(card: Mapping[str, Any], *, compact: bool = False) -> str:
    """Render the 4-section Assurance Summary to plain-English Markdown."""
    sections = [
        ("Proved (Verus)", (card.get("proved") or {}).get("bullets") or []),
        ("Assumed (Boundary)", (card.get("assumed") or {}).get("bullets") or []),
        ("Tested (Outputs)", (card.get("observed") or {}).get("bullets") or []),
        ("Not Checked", (card.get("unknown_untested") or {}).get("bullets") or []),
    ]

    if compact:
        lines: List[str] = ["#### Assurance Summary", ""]
        for title, bullets in sections:
            shown = list(bullets)[:4]
            summary = "; ".join(shown) if shown else "none"
            if len(bullets) > 4:
                summary += f" (+{len(bullets) - 4} more)"
            lines.append(f"- **{title}:** {summary}")
        return "\n".join(lines)

    lines = ["### Behavioral Native-Engine Review Card", ""]
    for title, bullets in sections:
        lines.append(f"#### {title}")
        if bullets:
            for b in bullets:
                lines.append(f"- {b}")
        else:
            lines.append("- (none)")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _h(text: Any) -> str:
    """Strict HTML escaper (`quote=True`) for all dynamic text rendered into review HTML."""
    return _html.escape("" if text is None else str(text), quote=True)


_INLINE_CODE_RE = _re.compile(r"`([^`]+)`")


def _h_inline(text: Any) -> str:
    """Escape HTML metacharacters FIRST, then convert paired backticks to `<code>`."""
    return _INLINE_CODE_RE.sub(r"<code>\1</code>", _h(text))


def _short_ref(ref: str) -> str:
    s = ref.strip()
    if len(s) == 40 and all(c in "0123456789abcdefABCDEF" for c in s):
        return s[:8]
    return s


def sanitize_http_url(raw: Optional[str]) -> Optional[str]:
    """Allow only clean http(s) URLs with no whitespace, control chars, quotes, or brackets."""
    if not raw:
        return None
    t = str(raw).strip().rstrip("/")
    if not (t.startswith("https://") or t.startswith("http://")) or len(t) > 512:
        return None
    if any(ord(c) <= 0x20 or ord(c) >= 0x7F or c in "\"'<>()[]`" for c in t):
        return None
    return t


def _resolve_repo_rel(path: str, changed_files: Sequence[str]) -> str:
    """Resolve a possibly subdir-relative path against repo-relative changed_files."""
    norm = path.replace("\\", "/").lstrip("./")
    if norm in changed_files:
        return norm
    suffix = "/" + norm
    for cf in changed_files:
        if cf.replace("\\", "/").endswith(suffix):
            return cf
    return norm


def _collect_verus_contract_diffs(ev: Mapping[str, Any], changed_files: Sequence[str]) -> List[Dict[str, str]]:
    """Collect plain-English Before/After Verus contract diffs from verus_audit evidence."""
    out: List[Dict[str, str]] = []
    audit_map = ev.get("verus_audit")
    if not isinstance(audit_map, Mapping):
        return out
    for _fw, rep in sorted(audit_map.items()):
        if not isinstance(rep, Mapping):
            continue
        vc = (rep.get("surfaces") or {}).get("verus_contracts") if isinstance(rep.get("surfaces"), Mapping) else None
        if not isinstance(vc, Mapping):
            continue
        for c in (vc.get("details") or []):
            if not isinstance(c, Mapping):
                continue
            kind = str(c.get("kind") or "modified")
            if kind == "transitive_spec_change":
                continue
            rel = _resolve_repo_rel(str(c.get("file") or ""), changed_files)
            name = str(c.get("name") or "")
            raw_doc = str(c.get("doc") or "").strip()
            doc_line = next((ln.strip() for ln in raw_doc.splitlines() if ln.strip()), "")
            if len(doc_line) > 160:
                doc_line = doc_line[:157].rstrip() + "..."
            if kind == "added":
                out.append({
                    "kind": "added",
                    "file": rel,
                    "name": name,
                    "doc": doc_line,
                    "req_before": "",
                    "req_after": str(c.get("requires") or "").strip(),
                    "ens_before": "",
                    "ens_after": str(c.get("ensures") or "").strip(),
                })
            elif kind == "removed":
                out.append({
                    "kind": "removed",
                    "file": rel,
                    "name": name,
                    "doc": doc_line,
                    "req_before": str(c.get("requires") or "").strip(),
                    "req_after": "",
                    "ens_before": str(c.get("ensures") or "").strip(),
                    "ens_after": "",
                })
            else:
                req_b = str(c.get("requires_before") or "").strip()
                req_a = str(c.get("requires_after") or "").strip()
                ens_b = str(c.get("ensures_before") or "").strip()
                ens_a = str(c.get("ensures_after") or "").strip()
                if req_b == req_a and ens_b == ens_a:
                    ret_b = str(c.get("returns_before") or "").strip()
                    ret_a = str(c.get("returns_after") or "").strip()
                    if ret_b != ret_a:
                        ens_b, ens_a = ret_b, ret_a
                if req_b != req_a or ens_b != ens_a:
                    out.append({
                        "kind": "modified",
                        "file": rel,
                        "name": name,
                        "doc": doc_line,
                        "req_before": req_b,
                        "req_after": req_a,
                        "ens_before": ens_b,
                        "ens_after": ens_a,
                    })
    order = {"modified": 0, "removed": 1, "added": 2}
    out.sort(key=lambda d: (order.get(d["kind"], 9), d["file"], d["name"]))
    return out


def github_diff_anchor_url(pr_url: Optional[str], rel_path: str) -> Optional[str]:
    """Build GitHub PR Files-Changed anchor URL (`<pr_url>/files#diff-<sha256(path)>`)."""
    clean = sanitize_http_url(pr_url)
    if not clean:
        return None
    digest = _hashlib.sha256(rel_path.encode("utf-8")).hexdigest()
    if clean.endswith("/files"):
        return f"{clean}#diff-{digest}"
    return f"{clean}/files#diff-{digest}"


def _classify_review_file_py(rel: str) -> str:
    """Classify a changed file into one of 4 human-review priority buckets."""
    low = rel.replace("\\", "/").lower()
    if (
        low in ("verikon.toml", "hepqual.toml")
        or low.startswith(("verikon/", "hepqual/", "tools/", ".github/", "perf/", "engine/verikon_cli/"))
        or low.endswith("build.sh")
    ):
        return "trust"
    if (
        low in ("readme.md", "license", "license.md", "contributing.md", "changelog.md", ".gitignore")
        or (low.startswith(("docs/", "paper/")) and low.endswith((".md", ".rst", ".tex", ".bib", ".svg", ".png")))
    ):
        return "doc"
    if low.endswith(".rs"):
        return "impl"
    return "behavior"


def render_behavior_card_html(
    manifest: Mapping[str, Any],
    *,
    summary: str = "",
    pr_url: Optional[str] = None,
    report_url: Optional[str] = None,
) -> str:
    """Render a self-contained, zero-CDN interactive HTML PR Review Report.

    Every dynamic string is passed through `html.escape(..., quote=True)` so
    untrusted git paths, branch/ref names, and receipt details can never inject HTML/JS.
    """
    dec = str(manifest.get("decision") or "REVIEW")
    review_class = str(manifest.get("review_class") or ("BLOCKED" if dec == "BLOCKED" else "CLASS_S"))
    reviewer_role = str(manifest.get("reviewer_role") or "domain_owner")
    base_ref = str(manifest.get("base") or "base")
    head_ref = str(manifest.get("head") or "head")
    fws = [str(x) for x in (manifest.get("frameworks") or [])]
    scope = ", ".join(fws) if fws else "repository"
    changed_files = [str(x) for x in (manifest.get("changed_files") or [])]
    findings = [f for f in (manifest.get("findings") or []) if isinstance(f, Mapping)]
    routing_reasons = [str(x) for x in (manifest.get("routing_reasons") or [])]
    ev = manifest.get("evidence") if isinstance(manifest.get("evidence"), Mapping) else {}
    bcard = manifest.get("behavior_card") if isinstance(manifest.get("behavior_card"), Mapping) else {}

    if dec == "BLOCKED" or review_class == "BLOCKED":
        accent_bg, accent_border, accent_fg, badge_txt = "#fef2f2", "#dc2626", "#991b1b", "BLOCKED"
        label = "Blocked (Cannot Merge)"
    elif review_class == "CLASS_E" and dec == "CHECKS_PASSED":
        accent_bg, accent_border, accent_fg, badge_txt = "#ecfdf5", "#059669", "#065f46", "EQUIVALENT"
        label = "Equivalent (No Behavior Change)"
    else:
        accent_bg, accent_border, accent_fg, badge_txt = "#fffbeb", "#d97706", "#92400e", "NEEDS SIGN-OFF"
        label = "Behavior Changed / Review Required"

    def _bullets_html(items: Sequence[Any], empty_msg: str) -> str:
        clean = [str(x) for x in items if str(x).strip()]
        if not clean:
            return f"<p class=\"muted\">{_h_inline(empty_msg)}</p>"
        lis = "".join(f"<li>{_h_inline(x)}</li>" for x in clean[:8])
        more = f"<li class=\"muted\">… +{len(clean) - 8} more</li>" if len(clean) > 8 else ""
        return f"<ul class=\"card-list\">{lis}{more}</ul>"

    proved_html = _bullets_html((bcard.get("proved") or {}).get("bullets") or [], "No Verus build receipts attached.")
    assumed_html = _bullets_html((bcard.get("assumed") or {}).get("bullets") or [], "Host I/O, FFI glue, and external compilers sit outside formal proofs.")
    observed_html = _bullets_html((bcard.get("observed") or {}).get("bullets") or [], "No parity or delta receipts attached.")
    gaps_html = _bullets_html((bcard.get("unknown_untested") or {}).get("bullets") or [], "No untested gaps reported.")

    reason_items: List[str] = []
    for r in routing_reasons:
        if r not in reason_items:
            reason_items.append(r)
    for f in findings[:10]:
        sev = str(f.get("severity") or "")
        kind = str(f.get("kind") or "")
        tgt = str(f.get("target") or f.get("file") or "")
        det = str(f.get("detail") or "")
        msg = f"[{sev}] {kind}" + (f" ({tgt})" if tgt else "") + (f": {det}" if det else "")
        if msg not in reason_items:
            reason_items.append(msg)
    if not reason_items:
        reason_items.append(f"Routed to {review_class} ({reviewer_role}).")
    reasons_html = "\n".join(f"<li>{_h_inline(r)}</li>" for r in reason_items)

    # Group changed files for interactive triage
    counts = {"trust": 0, "behavior": 0, "impl": 0, "doc": 0}
    cat_meta = {
        "trust": ("Trust Boundary", "b-trust"),
        "behavior": ("Needs Domain Eyes", "b-beh"),
        "impl": ("Verified Internals", "b-impl"),
        "doc": ("Docs", "b-doc"),
    }
    clean_pr_url = sanitize_http_url(pr_url)
    file_rows: List[str] = []
    high_priority_files: List[str] = []
    for fp in changed_files[:120]:
        cat = _classify_review_file_py(fp)
        counts[cat] += 1
        if cat in ("trust", "behavior") and len(high_priority_files) < 6:
            high_priority_files.append(fp)
        c_label, c_cls = cat_meta[cat]
        diff_url = github_diff_anchor_url(clean_pr_url, fp)
        if diff_url:
            fcell = f"<a class=\"file-link\" href=\"{_h(diff_url)}\" target=\"_blank\" rel=\"noopener\"><code>{_h(fp)}</code></a>"
        else:
            fcell = f"<code>{_h(fp)}</code>"
        file_rows.append(
            f"<tr data-cat=\"{cat}\"><td><span class=\"badge {c_cls}\">{_h(c_label)}</span></td>"
            f"<td>{fcell}</td></tr>"
        )
    if len(changed_files) > 120:
        file_rows.append(
            f"<tr data-cat=\"all\"><td colspan=\"2\" class=\"muted\">… and {len(changed_files) - 120} additional changed file(s)</td></tr>"
        )
    if not file_rows:
        file_rows.append("<tr data-cat=\"all\"><td colspan=\"2\" class=\"muted\">No file differences in range.</td></tr>")

    # 6-receipt verification ledger
    ledger_specs = [
        ("verus_build", "verus_build"),
        ("guard", "guard"),
        ("qualification", "qualification"),
        ("structural", "structural"),
        ("delta", "delta"),
        ("diff_coverage", "diff_coverage"),
    ]
    receipt_rows: List[str] = []
    for rkey, rlabel in ledger_specs:
        bucket = ev.get(rkey)
        if isinstance(bucket, Mapping) and bucket:
            verdicts = [str(v.get("verdict", "PASS")) for v in bucket.values() if isinstance(v, Mapping)]
            if any(v in ("FAIL", "ERROR", "BLOCKED") for v in verdicts):
                st, s_cls = "FAIL", "r-fail"
            else:
                st, s_cls = "PASS", "r-pass"
            detail = ", ".join(f"{k}={v.get('verdict', 'OK')}" if isinstance(v, Mapping) else str(k) for k, v in sorted(bucket.items()))
        else:
            st, s_cls, detail = "MISSING", "r-miss", "Not supplied in --evidence-dir"
        receipt_rows.append(
            f"<tr><td><code>{_h(rlabel)}</code></td>"
            f"<td><span class=\"r-pill {s_cls}\">{st}</span></td>"
            f"<td>{_h(detail)}</td></tr>"
        )

    short_base = _short_ref(base_ref)
    short_head = _short_ref(head_ref)
    class_pill = review_class if review_class == dec else f"{review_class} ({dec})"

    # Actionable follow-up prompt for coding agent
    prompt_lines: List[str] = [f"Verikon review for {short_base}..{short_head} ({class_pill} -> {reviewer_role}):"]
    for r in reason_items[:4]:
        prompt_lines.append(f"- {r}")
    if high_priority_files:
        prompt_lines.append(f"- Inspect high-priority files: {', '.join(high_priority_files)}")
    prompt_lines.append("- Run `verikon explain <symbol>` to inspect Verus `requires`/`ensures` contracts, then re-run `verikon check` and `verikon review --base main`.")
    agent_prompt = "\n".join(prompt_lines)

    contract_diffs = _collect_verus_contract_diffs(ev, changed_files)
    cd_cards: List[str] = []
    for d in contract_diffs[:24]:
        kcls = "b-beh" if d["kind"] == "modified" else ("b-trust" if d["kind"] == "removed" else "b-impl")
        diff_url = github_diff_anchor_url(clean_pr_url, d["file"])
        fl = f"<a class=\"file-link\" href=\"{_h(diff_url)}\" target=\"_blank\" rel=\"noopener\"><code>{_h(d['file'])}</code></a>" if diff_url else f"<code>{_h(d['file'])}</code>"
        body_bits: List[str] = []
        if d["req_before"] != d["req_after"]:
            if d["req_before"]:
                body_bits.append(f"<div class=\"cd-line\"><strong>Assumes (before):</strong> <code>{_h(d['req_before'])}</code></div>")
            if d["req_after"]:
                body_bits.append(f"<div class=\"cd-line\"><strong>Assumes (after):</strong> <code>{_h(d['req_after'])}</code></div>")
        if d["ens_before"] != d["ens_after"]:
            if d["ens_before"]:
                body_bits.append(f"<div class=\"cd-line\"><strong>Proves (before):</strong> <code>{_h(d['ens_before'])}</code></div>")
            if d["ens_after"]:
                body_bits.append(f"<div class=\"cd-line\"><strong>Proves (after):</strong> <code>{_h(d['ens_after'])}</code></div>")
        cd_cards.append(
            f"<div class=\"cd-item\"><div class=\"cd-head\"><span class=\"badge {kcls}\">{_h(d['kind'])}</span> "
            f"<code>{_h(d['name'])}</code> · {fl}</div>{''.join(body_bits)}</div>"
        )
    contract_panel_html = ""
    if cd_cards:
        more_cd = f"<p class=\"muted\" style=\"margin:8px 0 0;font-size:12px;\">… and {len(contract_diffs) - 24} additional contract change(s)</p>" if len(contract_diffs) > 24 else ""
        contract_panel_html = (
            f"<div class=\"panel\"><h2>Contract Changes (Assumes / Proves · {len(contract_diffs)})</h2>"
            + "".join(cd_cards)
            + more_cd
            + "</div>\n"
        )

    summary_html = f"<p style=\"margin:8px 0 0;font-size:14px;\">{_h_inline(summary)}</p>" if summary.strip() else ""
    approvals = "; ".join(str(x) for x in (manifest.get("required_reviews") or [reviewer_role]))

    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
        f"<title>Verikon Review: {_h(label)} ({_h(scope)})</title>\n"
        "<style>\n"
        ":root{--bg:#f8fafc;--card:#ffffff;--ink:#0f172a;--muted:#475569;--border:#e2e8f0;"
        "--mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;"
        "--sans:-apple-system,BlinkMacSystemFont,'Segoe UI',Inter,Roboto,sans-serif;}\n"
        "*{box-sizing:border-box;} body{margin:0;padding:28px 20px 56px;background:var(--bg);color:var(--ink);font-family:var(--sans);line-height:1.5;}\n"
        ".wrap{max-width:980px;margin:0 auto;}\n"
        f".banner{{background:{accent_bg};border:1px solid {accent_border};border-left:6px solid {accent_border};border-radius:12px;padding:20px 24px;margin-bottom:20px;}}\n"
        ".banner-top{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;}\n"
        f".kicker{{font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:{accent_fg};}}\n"
        f"h1{{margin:4px 0 8px;font-size:22px;color:{accent_fg};}}\n"
        ".meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px;}\n"
        ".meta-pill{background:rgba(255,255,255,.85);border:1px solid rgba(15,23,42,.12);border-radius:999px;padding:3px 10px;font-size:12px;color:var(--ink);font-family:var(--mono);}\n"
        ".grid4{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:12px;margin-bottom:20px;}\n"
        ".acard{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px 16px;border-top:4px solid #94a3b8;}\n"
        ".acard.proved{border-top-color:#0d9488;} .acard.assumed{border-top-color:#64748b;} .acard.tested{border-top-color:#2563eb;} .acard.gaps{border-top-color:#d97706;}\n"
        ".acard h3{margin:0 0 8px;font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);}\n"
        ".card-list{margin:0;padding-left:16px;font-size:13px;} .card-list li{margin-bottom:4px;overflow-wrap:anywhere;}\n"
        ".panel{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:18px 20px;margin-bottom:18px;}\n"
        ".panel h2{margin:0 0 12px;font-size:15px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;}\n"
        "ul.reasons{margin:0;padding-left:20px;font-size:14px;} ul.reasons li{margin-bottom:4px;overflow-wrap:anywhere;}\n"
        ".filters{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;}\n"
        ".fbtn{border:1px solid var(--border);background:#f1f5f9;color:var(--ink);border-radius:999px;padding:4px 12px;font-size:12px;cursor:pointer;font-weight:600;}\n"
        ".fbtn.active{background:#0f172a;color:#fff;border-color:#0f172a;}\n"
        ".tbl-wrap{width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;}\n"
        "table{width:100%;border-collapse:collapse;font-size:13px;}\n"
        "th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--border);vertical-align:top;}\n"
        "th{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);background:#f8fafc;}\n"
        "code{font-family:var(--mono);font-size:12px;background:#f1f5f9;padding:1px 4px;border-radius:4px;overflow-wrap:anywhere;word-break:break-word;}\n"
        ".badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;white-space:nowrap;}\n"
        ".b-trust{background:#fee2e2;color:#991b1b;} .b-beh{background:#fef3c7;color:#92400e;} .b-impl{background:#ccfbf1;color:#115e59;} .b-doc{background:#e2e8f0;color:#334155;}\n"
        ".r-pill{display:inline-block;padding:2px 8px;border-radius:6px;font-size:11px;font-weight:700;}\n"
        ".r-pass{background:#dcfce7;color:#166534;} .r-fail{background:#fee2e2;color:#991b1b;} .r-miss{background:#f1f5f9;color:#475569;}\n"
        ".prompt-box{background:#0f172a;color:#e2e8f0;font-family:var(--mono);font-size:12px;padding:14px;border-radius:8px;white-space:pre-wrap;overflow-x:auto;margin:8px 0 0;}\n"
        ".copy-btn{background:#0f172a;color:#fff;border:none;border-radius:6px;padding:6px 12px;font-size:12px;font-weight:600;cursor:pointer;}\n"
        ".copy-btn:hover{background:#334155;}\n"
        ".file-link{color:#1d4ed8;text-decoration:none;} .file-link:hover{text-decoration:underline;}\n"
        ".cd-item{border:1px solid var(--border);border-radius:8px;padding:10px 12px;margin-bottom:8px;background:#fcfdff;}\n"
        ".cd-head{font-size:13px;margin-bottom:4px;overflow-wrap:anywhere;}\n"
        ".cd-line{font-size:12px;margin-top:3px;overflow-wrap:anywhere;}\n"
        ".muted{color:var(--muted);} .footer{text-align:center;font-size:12px;color:var(--muted);margin-top:24px;}\n"
        "</style>\n</head>\n<body>\n<div class=\"wrap\">\n"
        "<div class=\"banner\">\n"
        f"  <div class=\"banner-top\"><span class=\"kicker\">Verikon Review · {_h(badge_txt)}</span><span class=\"meta-pill\">Action: {_h_inline(approvals)}</span></div>\n"
        f"  <h1>{_h(label)}</h1>\n"
        f"  {summary_html}\n"
        "  <div class=\"meta\">\n"
        f"    <span class=\"meta-pill\">Scope: {_h(scope)}</span>\n"
        f"    <span class=\"meta-pill\">Range: {_h(short_base)} → {_h(short_head)}</span>\n"
        f"    <span class=\"meta-pill\">Changed files: {len(changed_files)}</span>\n"
        f"    <span class=\"meta-pill\">Class: {_h(class_pill)}</span>\n"
        "  </div>\n"
        "</div>\n"
        "<div class=\"grid4\">\n"
        f"  <div class=\"acard proved\"><h3>1. Proved (Verus)</h3>{proved_html}</div>\n"
        f"  <div class=\"acard assumed\"><h3>2. Assumed (Boundary)</h3>{assumed_html}</div>\n"
        f"  <div class=\"acard tested\"><h3>3. Observed (Parity &amp; Delta)</h3>{observed_html}</div>\n"
        f"  <div class=\"acard gaps\"><h3>4. Unknown / Untested</h3>{gaps_html}</div>\n"
        "</div>\n"
        f"<div class=\"panel\"><h2>Why This Outcome</h2><ul class=\"reasons\">{reasons_html}</ul></div>\n"
        f"{contract_panel_html}"
        "<div class=\"panel\">\n"
        "  <h2>What Changed (Grouped for Human Review)</h2>\n"
        "  <div class=\"filters\">\n"
        f"    <button class=\"fbtn active\" onclick=\"filterCat('all',this)\">All ({len(changed_files)})</button>\n"
        f"    <button class=\"fbtn\" onclick=\"filterCat('trust',this)\">Trust Boundary ({counts['trust']})</button>\n"
        f"    <button class=\"fbtn\" onclick=\"filterCat('behavior',this)\">Needs Domain Eyes ({counts['behavior']})</button>\n"
        f"    <button class=\"fbtn\" onclick=\"filterCat('impl',this)\">Verified Internals ({counts['impl']})</button>\n"
        f"    <button class=\"fbtn\" onclick=\"filterCat('doc',this)\">Docs ({counts['doc']})</button>\n"
        "  </div>\n"
        "  <div class=\"tbl-wrap\"><table id=\"files-tbl\"><thead><tr><th style=\"width:170px\">Review Bucket</th><th>File</th></tr></thead>"
        f"<tbody>{''.join(file_rows)}</tbody></table></div>\n"
        "</div>\n"
        "<div class=\"panel\">\n"
        "  <h2>Verification Receipt Ledger</h2>\n"
        "  <div class=\"tbl-wrap\"><table><thead><tr><th style=\"width:160px\">Receipt</th><th style=\"width:95px\">Status</th><th>Summary</th></tr></thead>"
        f"<tbody>{''.join(receipt_rows)}</tbody></table></div>\n"
        "</div>\n"
        "<div class=\"panel\">\n"
        "  <h2>Next Step / Follow-Up Prompt for Your Agent <button class=\"copy-btn\" id=\"copy-btn\" onclick=\"copyPrompt()\">Copy Prompt</button></h2>\n"
        "  <p class=\"muted\" style=\"margin:0 0 6px;font-size:13px;\">Paste into your coding agent or terminal to inspect symbols (<code>verikon explain &lt;symbol&gt;</code>) or resolve missing checks:</p>\n"
        f"  <pre class=\"prompt-box\" id=\"agent-prompt\">{_h(agent_prompt)}</pre>\n"
        "</div>\n"
        "<div class=\"footer\">Generated by Verikon · Self-contained zero-CDN PR review report</div>\n"
        "</div>\n"
        "<script>\n"
        "function filterCat(cat,btn){document.querySelectorAll('.fbtn').forEach(b=>b.classList.remove('active'));btn.classList.add('active');document.querySelectorAll('#files-tbl tbody tr').forEach(tr=>{var c=tr.getAttribute('data-cat');tr.style.display=(cat==='all'||c===cat||c==='all')?'':'none';});}\n"
        "function copyPrompt(){var t=document.getElementById('agent-prompt').innerText;if(navigator.clipboard){navigator.clipboard.writeText(t).then(()=>{var b=document.getElementById('copy-btn');b.textContent='Copied!';setTimeout(()=>b.textContent='Copy Prompt',1600);});}}\n"
        "</script>\n</body>\n</html>\n"
    )
