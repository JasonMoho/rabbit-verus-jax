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

    for fw, rep in sorted(va_map.items()):
        th = (rep.get("surfaces") or {}).get("trust_hygiene") or {}
        total_new_escapes += int(th.get("new_escape_hatches", 0))
        if "head_summary" in rep and isinstance(rep["head_summary"], Mapping) and fw not in summaries:
            hs = rep["head_summary"]
            if "no_decreases_clauses" in hs:
                no_decreases_count = (no_decreases_count or 0) + int(hs["no_decreases_clauses"])
                for item in (hs.get("no_decreases_details") or []):
                    if isinstance(item, Mapping):
                        no_decreases_details.append(f"{item.get('file', '?')}:{item.get('line', '?')}")
            if "escapes_total" in hs:
                total_existing_escapes = (total_existing_escapes or 0) + int(hs["escapes_total"])

    for fw, hs in sorted(summaries.items()):
        if "no_decreases_clauses" in hs:
            no_decreases_count = (no_decreases_count or 0) + int(hs["no_decreases_clauses"])
            for item in (hs.get("no_decreases_details") or []):
                if isinstance(item, Mapping):
                    no_decreases_details.append(f"{item.get('file', '?')}:{item.get('line', '?')}")
                else:
                    no_decreases_details.append(str(item))
        if "escapes_total" in hs:
            total_existing_escapes = (total_existing_escapes or 0) + int(hs["escapes_total"])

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
        bounds_safety = "FAILED (Verus build failed or proof escape detected)"
        no_cheating_status = "FAIL"
    elif passed_vb:
        verus_status = "PASS"
        bounds_safety = f"PROVED for {', '.join(passed_vb)} (array/slice bounds, integer overflow, memory safety)"
        if no_cheating_flags and not all(no_cheating_flags):
            no_cheating_status = "FAIL"
        else:
            no_cheating_status = "PASS (`--no-cheating` clean; 0 new proof escapes)"
    else:
        verus_status = "NOT_RUN"
        bounds_safety = "NOT VERIFIED IN THIS RUN (no passing `verus_build` receipt attached)"
        no_cheating_status = "NOT_RUN"

    proved_bullets: List[str] = [
        f"Bounds/index/memory safety: {bounds_safety}",
        f"`--no-cheating` status: {no_cheating_status}",
    ]
    if no_decreases_count is None:
        proved_bullets.append("`exec_allows_no_decreases_clause` waivers: unknown (source audit not attached)")
    else:
        nd_loc = f" ({', '.join(no_decreases_details[:5])})" if no_decreases_details else ""
        proved_bullets.append(f"`exec_allows_no_decreases_clause` waivers: {no_decreases_count}{nd_loc}")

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
    std_axioms_count: Optional[int] = None
    unverified_glue_files: List[str] = []
    glue_count_from_summary: Optional[int] = None

    def _absorb_audit_summary(fw_name: str, hs: Mapping[str, Any]) -> None:
        nonlocal std_axioms_count, glue_count_from_summary
        if "std_axioms" in hs:
            std_axioms_count = (std_axioms_count or 0) + int(hs["std_axioms"])
        for ax in (hs.get("project_trusted_axiom_details") or []):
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
        if "unverified_glue_files" in hs and isinstance(hs["unverified_glue_files"], Sequence):
            for gf in hs["unverified_glue_files"]:
                if str(gf) not in unverified_glue_files:
                    unverified_glue_files.append(str(gf))
        if "unverified_glue_count" in hs:
            glue_count_from_summary = (glue_count_from_summary or 0) + int(hs["unverified_glue_count"])

    for fw, hs in sorted(summaries.items()):
        _absorb_audit_summary(fw, hs)

    for fw, rep in sorted(va_map.items()):
        if "head_summary" in rep and isinstance(rep["head_summary"], Mapping) and fw not in summaries:
            _absorb_audit_summary(fw, rep["head_summary"])
        ovb = (rep.get("surfaces") or {}).get("outside_verus_boundary") or {}
        for bucket in ("unverified_rs", "high", "medium"):
            for fp in (ovb.get(bucket) or []):
                if str(fp) not in unverified_glue_files:
                    unverified_glue_files.append(str(fp))

    project_axioms_count: Optional[int]
    if summaries or any("head_summary" in rep for rep in va_map.values()):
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
        assumed_bullets.append("`project_trusted_axioms`: unknown (source audit not attached)")
    elif project_axioms_count == 0:
        assumed_bullets.append("`project_trusted_axioms`: 0")
    else:
        locs = ", ".join(
            f"`{a['loc']}` ({a['target']})" if a.get("target") else f"`{a['loc']}`"
            for a in project_axioms[:6]
        )
        more = f" (+{project_axioms_count - 6} more)" if project_axioms_count > 6 else ""
        assumed_bullets.append(f"`project_trusted_axioms`: {project_axioms_count} — {locs}{more}")

    if std_axioms_count is None:
        assumed_bullets.append("`std_axioms`: unknown (source audit not attached)")
    else:
        assumed_bullets.append(f"`std_axioms`: {std_axioms_count}")

    if unverified_glue_count is None:
        assumed_bullets.append("Unverified glue files: unknown (source audit not attached)")
    else:
        sample = ", ".join(f"`{p}`" for p in unverified_glue_files[:5])
        more_g = f" (+{len(unverified_glue_files) - 5} more)" if len(unverified_glue_files) > 5 else ""
        suffix = f" ({sample}{more_g})" if sample else ""
        assumed_bullets.append(f"Unverified glue files: {unverified_glue_count}{suffix}")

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
            observed_bullets.append(f"Delta `{fw}`: bit-identical (`max_abs=0.0`, `max_rel=0.0`)")
        else:
            obs_names = ", ".join(
                f"`{o['observable']}` (max_abs={_fmt_shift(o.get('max_abs'))}, max_rel={_fmt_shift(o.get('max_rel'))})"
                for o in affected_obs[:3]
            )
            ev_txt = f", affected_events={d['affected_events']}" if d.get("affected_events") is not None else ""
            obs_txt = f" — {obs_names}" if obs_names else ""
            observed_bullets.append(
                f"Delta `{fw}` ({d.get('verdict')}): `max_abs={_fmt_shift(max_abs)}`, `max_rel={_fmt_shift(max_rel)}`{ev_txt}{obs_txt}"
            )

    for fw, q in sorted(qual_map.items()):
        observed_bullets.append(
            f"Parity/qualification `{fw}` (`{q.get('target', 'cpu')}`): `{q.get('verdict', 'UNKNOWN')}`"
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
            _add_unknown(f"Qualification parity suite not run for `{fw}`")
        if fw not in delta_map:
            _add_unknown(f"Numerical base-vs-head `delta` receipt missing for `{fw}`")
        if not _has_fw_entry(st_map, fw):
            _add_unknown(f"Structural work/memory benchmark not run for `{fw}`")

    # Explicitly surface unexercised GPU targets
    gpu_targets_passed = sorted({
        _base_fw(k, q)
        for k, q in qual_map.items()
        if str(q.get("target", "cpu")).lower() != "cpu" and str(q.get("verdict", "")) == "PASS"
    })
    if fws and not gpu_targets_passed:
        _add_unknown("GPU target not run (CPU-only or absent qualification receipts)")
    elif fws:
        missing_gpu = [fw for fw in fws if fw not in gpu_targets_passed]
        if missing_gpu:
            _add_unknown(f"GPU target not run for {', '.join(f'`{x}`' for x in missing_gpu)}")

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
        _add_unknown("Dedicated-hardware wall-clock speedup (`hepqual compare`) not measured")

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
    """Render the 4-section Behavioral Native-Engine Review Card to scientist-readable Markdown."""
    sections = [
        ("PROVED (Verus)", (card.get("proved") or {}).get("bullets") or []),
        ("ASSUMED (Trusted Boundary)", (card.get("assumed") or {}).get("bullets") or []),
        ("OBSERVED (Parity & Delta)", (card.get("observed") or {}).get("bullets") or []),
        ("UNKNOWN / UNTESTED", (card.get("unknown_untested") or {}).get("bullets") or []),
    ]

    if compact:
        lines: List[str] = ["#### Behavioral Review Summary", ""]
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
