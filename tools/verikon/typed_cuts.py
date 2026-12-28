"""Narrow, deterministic typed-cut compiler (`verikon.typed_cuts.v1`).

Deliberately NOT a general-purpose programming language and uses ZERO LLMs in
spec -> code generation. Every selection cut must declare an explicit physical
unit, floating-point precision (`f32` | `f64`), strict vs. inclusive inequality
(`gt` | `ge` | `lt` | `le`), finite threshold value, explicit NaN/missing-value
behavior (`reject` | `accept`), and physics rationale.

Deterministic outputs:
  - `emit_verus_rust(spec)`: Verus Rust module with typed constants, NaN-safe
    `eval_<id>` predicates, and a `verus!{}` integer/index boundary spec block.
  - `emit_cuts_markdown(spec)`: human-readable, byte-checked Markdown cut table.
  - `generate_boundary_vectors(spec)`: strictly mechanical IEEE-754 boundary
    probes (`nextafter(-inf)`, exact threshold, `nextafter(+inf)`, `NaN`,
    `+inf`, `-inf`) — kept strictly separate from independent physics oracles.
  - `diff_typed_cuts(base_spec, head_spec)`: explicit boundary witnesses
    showing concrete input values whose `Reject`/`Accept` decision flips.
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "verikon.typed_cuts.v1"

ALLOWED_TOP_KEYS = frozenset({
    "schema",
    "name",
    "framework",
    "description",
    "source_reference",
    "cuts",
})

REQUIRED_TOP_KEYS = frozenset({"schema", "name", "cuts"})

ALLOWED_CUT_KEYS = frozenset({
    "id",
    "quantity",
    "unit",
    "dtype",
    "comparison",
    "value",
    "missing_value",
    "rationale",
})

VALID_DTYPES = frozenset({"f32", "f64"})
VALID_COMPARISONS = frozenset({"gt", "ge", "lt", "le"})
VALID_MISSING_VALUES = frozenset({"reject", "accept"})

_CUT_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")

_OP_SYMBOL: Dict[str, str] = {
    "gt": ">",
    "ge": ">=",
    "lt": "<",
    "le": "<=",
}

_EQUALITY_DESC: Dict[str, str] = {
    "gt": "Strict (`>`, excludes threshold)",
    "ge": "Inclusive (`>=`, includes threshold)",
    "lt": "Strict (`<`, excludes threshold)",
    "le": "Inclusive (`<=`, includes threshold)",
}


class TypedCutValidationError(ValueError):
    """Raised when a typed-cut specification violates `verikon.typed_cuts.v1`."""


def _reject_non_finite_json(token: str) -> Any:
    raise TypedCutValidationError(f"Non-finite JSON numeric constant is forbidden: {token!r}")


def load_cut_spec(path: Path) -> Dict[str, Any]:
    """Load and strictly validate a `verikon.typed_cuts.v1` JSON file."""
    raw_text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text, parse_constant=_reject_non_finite_json)
    except TypedCutValidationError:
        raise
    except Exception as exc:
        raise TypedCutValidationError(f"Invalid JSON in cut spec {path}: {exc}") from exc
    return validate_cut_spec(data)


def validate_cut_spec(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate a typed-cut spec dict fail-closed; return a normalized copy."""
    if not isinstance(spec, Mapping):
        raise TypedCutValidationError("Cut specification root must be a JSON object.")

    keys = set(spec.keys())
    unknown_top = sorted(keys - ALLOWED_TOP_KEYS)
    if unknown_top:
        raise TypedCutValidationError(f"Unknown top-level key(s) in cut spec: {unknown_top}")
    missing_top = sorted(REQUIRED_TOP_KEYS - keys)
    if missing_top:
        raise TypedCutValidationError(f"Missing required top-level key(s) in cut spec: {missing_top}")

    if spec["schema"] != SCHEMA_VERSION:
        raise TypedCutValidationError(
            f"Unsupported cut spec schema {spec['schema']!r}; expected {SCHEMA_VERSION!r}."
        )

    name = spec["name"]
    if not isinstance(name, str) or not name.strip():
        raise TypedCutValidationError("Top-level 'name' must be a non-empty string.")

    for opt_key in ("framework", "description", "source_reference"):
        if opt_key in spec and (not isinstance(spec[opt_key], str) or not spec[opt_key].strip()):
            raise TypedCutValidationError(f"Optional top-level '{opt_key}' must be a non-empty string.")

    raw_cuts = spec["cuts"]
    if not isinstance(raw_cuts, list) or len(raw_cuts) == 0:
        raise TypedCutValidationError("Top-level 'cuts' must be a non-empty list.")

    seen_ids: set[str] = set()
    normalized_cuts: List[Dict[str, Any]] = []

    for idx, entry in enumerate(raw_cuts):
        if not isinstance(entry, Mapping):
            raise TypedCutValidationError(f"Cut entry #{idx} must be a JSON object.")
        ckeys = set(entry.keys())
        unknown_c = sorted(ckeys - ALLOWED_CUT_KEYS)
        if unknown_c:
            raise TypedCutValidationError(f"Cut entry #{idx} has unknown key(s): {unknown_c}")
        missing_c = sorted(ALLOWED_CUT_KEYS - ckeys)
        if missing_c:
            raise TypedCutValidationError(f"Cut entry #{idx} is missing required key(s): {missing_c}")

        cid = entry["id"]
        if not isinstance(cid, str) or not _CUT_ID_RE.match(cid):
            raise TypedCutValidationError(
                f"Cut entry #{idx} has invalid 'id' {cid!r}; must match ^[a-z][a-z0-9_]*$."
            )
        if cid in seen_ids:
            raise TypedCutValidationError(f"Duplicate cut id {cid!r}.")
        seen_ids.add(cid)

        quantity = entry["quantity"]
        if not isinstance(quantity, str) or not quantity.strip():
            raise TypedCutValidationError(f"Cut {cid!r}: 'quantity' must be a non-empty string.")

        unit = entry["unit"]
        if not isinstance(unit, str) or not unit.strip():
            raise TypedCutValidationError(f"Cut {cid!r}: 'unit' must be a non-empty physical unit string.")

        dtype = entry["dtype"]
        if not isinstance(dtype, str) or dtype not in VALID_DTYPES:
            raise TypedCutValidationError(
                f"Cut {cid!r}: invalid 'dtype' {dtype!r}; must be one of {sorted(VALID_DTYPES)}."
            )

        comparison = entry["comparison"]
        if not isinstance(comparison, str) or comparison not in VALID_COMPARISONS:
            raise TypedCutValidationError(
                f"Cut {cid!r}: invalid 'comparison' {comparison!r}; must be one of {sorted(VALID_COMPARISONS)}."
            )

        val = entry["value"]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypedCutValidationError(f"Cut {cid!r}: 'value' must be a finite number, got {val!r}.")
        fval = float(val)
        if not math.isfinite(fval):
            raise TypedCutValidationError(f"Cut {cid!r}: 'value' must be finite, got {val!r}.")
        if dtype == "f32" and not math.isfinite(_to_dtype_float(fval, "f32")):
            raise TypedCutValidationError(f"Cut {cid!r}: 'value' overflows IEEE-754 f32: {val!r}.")

        missing_value = entry["missing_value"]
        if not isinstance(missing_value, str) or missing_value not in VALID_MISSING_VALUES:
            raise TypedCutValidationError(
                f"Cut {cid!r}: invalid 'missing_value' {missing_value!r}; "
                f"must be one of {sorted(VALID_MISSING_VALUES)}."
            )

        rationale = entry["rationale"]
        if not isinstance(rationale, str) or not rationale.strip():
            raise TypedCutValidationError(f"Cut {cid!r}: 'rationale' must be a non-empty string.")

        normalized_cuts.append({
            "id": cid,
            "quantity": quantity.strip(),
            "unit": unit.strip(),
            "dtype": dtype,
            "comparison": comparison,
            "value": fval,
            "missing_value": missing_value,
            "rationale": rationale.strip(),
        })

    out: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "name": name.strip(),
        "cuts": normalized_cuts,
    }
    for opt_key in ("framework", "description", "source_reference"):
        if opt_key in spec:
            out[opt_key] = spec[opt_key].strip()
    return out


def _to_dtype_float(value: float, dtype: str) -> float:
    x = float(value)
    if dtype != "f32":
        return x
    if math.isnan(x) or math.isinf(x):
        return x
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(float("inf"), x)


def _nextafter_dtype(value: float, toward: float, dtype: str) -> float:
    if dtype != "f32":
        return math.nextafter(float(value), float(toward))
    xf = _to_dtype_float(value, "f32")
    tf = _to_dtype_float(toward, "f32")
    if math.isnan(xf) or math.isnan(tf):
        return float("nan")
    if xf == tf:
        return tf
    if xf == 0.0:
        min_sub = struct.unpack("<f", struct.pack("<I", 1))[0]
        return min_sub if tf > 0.0 else -min_sub
    bits = struct.unpack("<I", struct.pack("<f", xf))[0]
    inc_mag = (tf > xf) if xf > 0.0 else (tf < xf)
    bits = (bits + 1) if inc_mag else (bits - 1)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def eval_cut(cut: Mapping[str, Any], x: float) -> bool:
    """Evaluate a single validated cut at input `x` using its declared IEEE-754 precision."""
    dtype = str(cut["dtype"])
    xv = _to_dtype_float(float(x), dtype)
    if math.isnan(xv):
        return str(cut["missing_value"]) == "accept"
    tv = _to_dtype_float(float(cut["value"]), dtype)
    cmp_op = str(cut["comparison"])
    if cmp_op == "gt":
        return bool(xv > tv)
    if cmp_op == "ge":
        return bool(xv >= tv)
    if cmp_op == "lt":
        return bool(xv < tv)
    if cmp_op == "le":
        return bool(xv <= tv)
    raise TypedCutValidationError(f"Unknown comparison operator: {cmp_op!r}")


def _fmt_float_plain(v: float) -> str:
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    s = repr(float(v))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _fmt_rust_float(v: float, dtype: str) -> str:
    s = _fmt_float_plain(v)
    return f"{s}_{dtype}"


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def emit_verus_rust(spec: Mapping[str, Any]) -> str:
    """Deterministically compile a validated `verikon.typed_cuts.v1` spec to a Verus Rust module."""
    norm = validate_cut_spec(spec)
    lines: List[str] = [
        f"//! Auto-generated deterministically from `{SCHEMA_VERSION}` (`{norm['name']}`).",
        "//!",
        "//! DO NOT HAND-EDIT: regenerate via `python -m verikon cuts --spec <spec.json> --emit-rust <out.rs>`.",
        "//! Zero LLM involvement in spec -> code compilation.",
        "",
        "use vstd::prelude::*;",
        "",
        "verus! {",
        "    // Verus integer/index boundary specification:",
        "    // Verus proves event-index bounds, cut-table cardinality, and panic-free slice",
        "    // indexing in discrete integer arithmetic. IEEE-754 floating-point comparisons",
        "    // and NaN/missing-value semantics below are mechanically probed by",
        "    // `verikon.typed_cuts.generate_boundary_vectors` and tested by `verikon`.",
        "",
        f"    pub open spec fn typed_cut_count() -> nat {{ {len(norm['cuts'])}nat }}",
        "",
        "    pub open spec fn valid_event_index(idx: int, n_events: int) -> bool {",
        "        0 <= idx && idx < n_events",
        "    }",
        "} // verus!",
        "",
    ]

    for cut in norm["cuts"]:
        cid = cut["id"]
        const_name = f"{cid.upper()}_THRESHOLD"
        dtype = cut["dtype"]
        op = _OP_SYMBOL[cut["comparison"]]
        val_lit = _fmt_rust_float(cut["value"], dtype)
        nan_ret = "true" if cut["missing_value"] == "accept" else "false"
        nan_lbl = "Accept" if cut["missing_value"] == "accept" else "Reject"
        lines.extend([
            f"/// Threshold for `{cid}` ({cut['quantity']} in `{cut['unit']}`): `x {op} {_fmt_float_plain(cut['value'])} {cut['unit']}`.",
            f"/// Missing/NaN policy: {nan_lbl}. Rationale: {cut['rationale']}",
            f"pub const {const_name}: {dtype} = {val_lit};",
            "",
            f"/// Evaluate `{cid}` (`{cut['quantity']}`, unit `{cut['unit']}`): `x {op} {_fmt_float_plain(cut['value'])}` (NaN -> {nan_lbl}).",
            "#[inline]",
            f"pub fn eval_{cid}(x: {dtype}) -> bool {{",
            "    if x.is_nan() {",
            f"        {nan_ret}",
            "    } else {",
            f"        x {op} {const_name}",
            "    }",
            "}",
            "",
        ])

    return "\n".join(lines)


def emit_cuts_markdown(spec: Mapping[str, Any]) -> str:
    """Deterministically render a byte-checked Markdown cut table from a validated spec."""
    norm = validate_cut_spec(spec)
    lines: List[str] = [
        f"# Typed Selection Cuts: `{norm['name']}`",
        "",
        f"> Auto-generated deterministically by `verikon cuts` from schema `{SCHEMA_VERSION}` (zero LLM). Do not hand-edit.",
        "",
    ]
    if norm.get("description"):
        lines.extend([norm["description"], ""])
    if norm.get("source_reference"):
        lines.extend([f"**Reference:** {norm['source_reference']}", ""])

    lines.extend([
        "| Cut ID | Quantity | Threshold | Unit | Equality | Missing/NaN | Rationale |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for cut in norm["cuts"]:
        op = _OP_SYMBOL[cut["comparison"]]
        thr = f"`{op} {_fmt_float_plain(cut['value'])}` (`{cut['dtype']}`)"
        eq_desc = _EQUALITY_DESC[cut["comparison"]]
        nan_lbl = "Accept" if cut["missing_value"] == "accept" else "Reject"
        lines.append(
            f"| `{cut['id']}` "
            f"| {_escape_md_cell(cut['quantity'])} "
            f"| {thr} "
            f"| `{_escape_md_cell(cut['unit'])}` "
            f"| {eq_desc} "
            f"| {nan_lbl} "
            f"| {_escape_md_cell(cut['rationale'])} |"
        )

    lines.extend([
        "",
        "*Note: Boundary probe vectors (`±1 ULP`, exact threshold, `NaN`, `±inf`) are generated mechanically by `verikon.typed_cuts.generate_boundary_vectors` and kept strictly separate from independent physics oracles.*",
        "",
    ])
    return "\n".join(lines)


def generate_boundary_vectors(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Mechanically generate IEEE-754 boundary probe vectors for every cut.

    Strictly mechanical boundary verification — kept separate from independent physics oracles.
    """
    norm = validate_cut_spec(spec)
    vectors: Dict[str, List[Dict[str, Any]]] = {}

    for cut in norm["cuts"]:
        dtype = cut["dtype"]
        tv = _to_dtype_float(cut["value"], dtype)

        below_1ulp = _nextafter_dtype(tv, float("-inf"), dtype)
        exact = float(tv)
        above_1ulp = _nextafter_dtype(tv, float("inf"), dtype)

        probes: List[Tuple[str, float]] = [
            ("below_1ulp", below_1ulp),
            ("exact", exact),
            ("above_1ulp", above_1ulp),
            ("nan", float("nan")),
            ("pos_inf", float("inf")),
            ("neg_inf", float("-inf")),
        ]
        entries: List[Dict[str, Any]] = []
        for label, x_val in probes:
            entries.append({
                "label": label,
                "x": x_val,
                "expected": eval_cut(cut, x_val),
            })
        vectors[cut["id"]] = entries

    return {
        "schema": SCHEMA_VERSION,
        "kind": "mechanical_boundary_vectors",
        "name": norm["name"],
        "oracle_separation_note": (
            "Strictly mechanical IEEE-754 boundary probes (±1 ULP, exact threshold, NaN, ±inf); "
            "kept separate from independent physics oracles."
        ),
        "vectors": vectors,
    }


def _decision_label(flag: bool) -> str:
    return "Accept" if flag else "Reject"


def _candidate_diff_probes(base_cut: Mapping[str, Any], head_cut: Mapping[str, Any]) -> List[Tuple[str, float]]:
    """Produce ordered candidate probe points to witness semantic flips between base and head cuts."""
    probes: List[Tuple[str, float]] = []
    seen_finite: List[float] = []

    def _add_finite(label: str, val: float) -> None:
        if not math.isfinite(val):
            return
        if any(val == s for s in seen_finite):
            return
        seen_finite.append(val)
        probes.append((label, val))

    b_val = float(base_cut["value"])
    h_val = float(head_cut["value"])

    # Exact thresholds first so equality-only flips (e.g. gt -> ge at 26.0) report the exact value first
    _add_finite("base_threshold", b_val)
    _add_finite("head_threshold", h_val)
    if b_val != h_val:
        _add_finite("midpoint", 0.5 * (b_val + h_val))

    for tag, cut in (("base", base_cut), ("head", head_cut)):
        dtype = str(cut["dtype"])
        tv = _to_dtype_float(float(cut["value"]), dtype)
        _add_finite(f"{tag}_below_1ulp", _nextafter_dtype(tv, float("-inf"), dtype))
        _add_finite(f"{tag}_above_1ulp", _nextafter_dtype(tv, float("inf"), dtype))

    probes.append(("nan", float("nan")))
    probes.append(("neg_inf", float("-inf")))
    probes.append(("pos_inf", float("inf")))
    return probes


def diff_typed_cuts(base_spec: Mapping[str, Any], head_spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Compare base vs. head cut tables and emit explicit boundary witnesses + Markdown diff table."""
    base = validate_cut_spec(base_spec)
    head = validate_cut_spec(head_spec)

    base_map = {c["id"]: c for c in base["cuts"]}
    head_map = {c["id"]: c for c in head["cuts"]}
    all_ids = list(dict.fromkeys([c["id"] for c in base["cuts"]] + [c["id"] for c in head["cuts"]]))

    added: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    modified: List[Dict[str, Any]] = []
    witnesses: List[str] = []
    witness_details: List[Dict[str, Any]] = []
    table_rows: List[Tuple[str, str, str, str, str]] = []

    for cid in all_ids:
        bc = base_map.get(cid)
        hc = head_map.get(cid)

        if bc is None and hc is not None:
            added.append(hc)
            after_s = f"`{_OP_SYMBOL[hc['comparison']]} {_fmt_float_plain(hc['value'])} {hc['unit']}` (`{hc['dtype']}`, NaN->{_decision_label(hc['missing_value'] == 'accept')})"
            w = f"{cid}: added cut ({_OP_SYMBOL[hc['comparison']]} {_fmt_float_plain(hc['value'])} {hc['unit']}, missing={hc['missing_value']})"
            witnesses.append(w)
            witness_details.append({"cut_id": cid, "kind": "added", "message": w})
            table_rows.append((f"`{cid}`", "Added", "—", after_s, _escape_md_cell(w)))
            continue

        if hc is None and bc is not None:
            removed.append(bc)
            before_s = f"`{_OP_SYMBOL[bc['comparison']]} {_fmt_float_plain(bc['value'])} {bc['unit']}` (`{bc['dtype']}`, NaN->{_decision_label(bc['missing_value'] == 'accept')})"
            w = f"{cid}: removed cut (was {_OP_SYMBOL[bc['comparison']]} {_fmt_float_plain(bc['value'])} {bc['unit']})"
            witnesses.append(w)
            witness_details.append({"cut_id": cid, "kind": "removed", "message": w})
            table_rows.append((f"`{cid}`", "Removed", before_s, "—", _escape_md_cell(w)))
            continue

        assert bc is not None and hc is not None
        if bc == hc:
            continue

        changed_fields = [k for k in sorted(ALLOWED_CUT_KEYS) if bc[k] != hc[k]]
        cut_witnesses: List[str] = []

        if bc["unit"] != hc["unit"]:
            w_u = f"{cid}: unit changed {bc['unit']} -> {hc['unit']} (physical domain changed)"
            cut_witnesses.append(w_u)
            witnesses.append(w_u)
            witness_details.append({
                "cut_id": cid,
                "kind": "unit_changed",
                "before_unit": bc["unit"],
                "after_unit": hc["unit"],
                "message": w_u,
            })
        else:
            unit = hc["unit"]
            for probe_label, x_val in _candidate_diff_probes(bc, hc):
                b_out = eval_cut(bc, x_val)
                h_out = eval_cut(hc, x_val)
                if b_out != h_out:
                    x_str = _fmt_float_plain(x_val)
                    b_lbl = _decision_label(b_out)
                    h_lbl = _decision_label(h_out)
                    if math.isnan(x_val):
                        w = f"{cid}: x = NaN changes {b_lbl} -> {h_lbl}"
                    else:
                        w = f"{cid}: x = {x_str} {unit} changes {b_lbl} -> {h_lbl}"
                    cut_witnesses.append(w)
                    witnesses.append(w)
                    witness_details.append({
                        "cut_id": cid,
                        "kind": "boundary_flip",
                        "probe": probe_label,
                        "x": x_val,
                        "unit": unit,
                        "before": b_lbl,
                        "after": h_lbl,
                        "message": w,
                    })

        modified.append({
            "id": cid,
            "changed_fields": changed_fields,
            "before": bc,
            "after": hc,
            "witnesses": cut_witnesses,
        })
        before_s = f"`{_OP_SYMBOL[bc['comparison']]} {_fmt_float_plain(bc['value'])} {bc['unit']}` (`{bc['dtype']}`, NaN->{_decision_label(bc['missing_value'] == 'accept')})"
        after_s = f"`{_OP_SYMBOL[hc['comparison']]} {_fmt_float_plain(hc['value'])} {hc['unit']}` (`{hc['dtype']}`, NaN->{_decision_label(hc['missing_value'] == 'accept')})"
        w_cell = "; ".join(cut_witnesses[:2]) if cut_witnesses else "Metadata/rationale only (no threshold flip)"
        table_rows.append((f"`{cid}`", ", ".join(changed_fields), before_s, after_s, _escape_md_cell(w_cell)))

    identical = not (added or removed or modified)
    if identical:
        md = "No typed-cut changes detected.\n"
    else:
        md_lines = [
            "| Cut ID | Change | Before | After | Boundary Witness |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for row in table_rows:
            md_lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} |")
        md = "\n".join(md_lines) + "\n"

    return {
        "schema": SCHEMA_VERSION,
        "identical": identical,
        "added": added,
        "removed": removed,
        "modified": modified,
        "witnesses": witnesses,
        "witness_details": witness_details,
        "markdown": md,
    }
