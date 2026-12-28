"""Coverage-guided legacy differential miner & spec-faithfulness witness discovery (`verikon mine`).

Closes the spec-faithfulness gap between a legacy scientific implementation (C/C++/Fortran or
Python) and its verified Verus replacement by:
  1. Seeding deterministic scientific boundary & corner values (`0.0`, `±1e-12`, `lo`/`hi`, extremes).
  2. Mutating inputs in a coverage-guided evolutionary loop driven by either:
       - Real LLVM source-based branch/line coverage (`llvm-profdata` + `llvm-cov export`)
         on an instrumented native binary (`-fprofile-instr-generate -fcoverage-mapping`), or
       - Zero-dependency Python `sys.settrace` edge coverage on a Python legacy oracle.
  3. Keeping only the minimized corpus of inputs that discover new legacy branches or trigger
     crashes, non-finite outputs, or legacy-vs-candidate divergences.
  4. Freezing the mined corpus into a SHA-256-indexed golden oracle bundle (`oracle_mined.json`
     + `corpus.npz`) plus structured `bug_compatible` / spec-gap divergence witnesses.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np


MINE_SCHEMA = "verikon.mine.v1"


class MineError(ValueError):
    """Raised when `verikon mine` is invoked with invalid specs or missing tools."""


@dataclass(frozen=True)
class ParamSpec:
    """Bounds and type for a scalar scientific input parameter."""

    name: str
    kind: str = "float"  # "float" | "int"
    lo: float = -10.0
    hi: float = 10.0
    specials: Tuple[float, ...] = ()

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ParamSpec":
        name = str(d.get("name", "")).strip()
        if not name:
            raise MineError("Parameter spec requires non-empty 'name'")
        kind = str(d.get("kind", "float")).strip().lower()
        if kind not in ("float", "int"):
            raise MineError(f"Unsupported param kind {kind!r} for '{name}' (expected 'float' or 'int')")
        lo = float(d.get("lo", -10.0))
        hi = float(d.get("hi", 10.0))
        if hi < lo:
            raise MineError(f"Invalid bounds for '{name}': hi ({hi}) < lo ({lo})")
        raw_sp = d.get("specials") or []
        specials = tuple(float(x) for x in raw_sp)
        return cls(name=name, kind=kind, lo=lo, hi=hi, specials=specials)

    def coerce(self, val: float) -> Any:
        if not math.isfinite(val):
            return 0 if self.kind == "int" else 0.0
        if self.kind == "int":
            return int(round(val))
        return float(val)


@dataclass
class EvalResult:
    ok: bool
    outputs: Dict[str, float] = field(default_factory=dict)
    error: str = ""
    edges: Set[str] = field(default_factory=set)
    lines: Set[str] = field(default_factory=set)
    total_branches: int = 0
    total_lines: int = 0


def _find_llvm_tool(name: str) -> Optional[str]:
    if sys.platform == "darwin":
        proc = subprocess.run(["xcrun", "--find", name], capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            cand = Path(proc.stdout.strip())
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    found = shutil.which(name)
    if found:
        return found
    for prefix in ("/opt/homebrew/opt/llvm/bin", "/usr/local/opt/llvm/bin", "/usr/bin"):
        cand = Path(prefix) / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _all_finite(outputs: Mapping[str, float]) -> bool:
    if not outputs:
        return False
    return all(math.isfinite(float(v)) for v in outputs.values())


def _parse_json_outputs(raw: str) -> Dict[str, float]:
    txt = raw.strip()
    if not txt:
        return {}
    # Allow tools that log earlier lines before final JSON line
    last_line = txt.splitlines()[-1].strip()
    obj = json.loads(last_line if last_line.startswith("{") else txt)
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object mapping output names to numeric values")
    out: Dict[str, float] = {}
    for k, v in obj.items():
        if isinstance(v, (int, float)):
            out[str(k)] = float(v)
        elif isinstance(v, str) and v.lower() in ("nan", "inf", "-inf", "+inf", "infinity", "-infinity"):
            out[str(k)] = float(v)
    return out


def _extract_llvm_coverage(
    binary: Path,
    profraw: Path,
    work_dir: Path,
    *,
    source_filter: Optional[str] = None,
) -> Tuple[Set[str], Set[str], int, int]:
    """Convert a `.profraw` file via `llvm-profdata` + `llvm-cov export` into branch/line edge sets."""
    profdata_bin = _find_llvm_tool("llvm-profdata")
    cov_bin = _find_llvm_tool("llvm-cov")
    if not profdata_bin or not cov_bin:
        raise MineError("LLVM coverage mode requires `llvm-profdata` and `llvm-cov` in PATH")
    if not profraw.is_file():
        return set(), set(), 0, 0

    profdata = work_dir / f"{profraw.stem}.profdata"
    p1 = subprocess.run(
        [profdata_bin, "merge", "-sparse", str(profraw), "-o", str(profdata)],
        capture_output=True,
        text=True,
        check=False,
    )
    if p1.returncode != 0:
        return set(), set(), 0, 0

    p2 = subprocess.run(
        [cov_bin, "export", str(binary), f"-instr-profile={profdata}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if p2.returncode != 0 or not p2.stdout.strip():
        return set(), set(), 0, 0

    data = json.loads(p2.stdout)
    edges: Set[str] = set()
    lines: Set[str] = set()
    total_branches = 0
    total_lines = 0

    for entry in data.get("data", []):
        for fobj in entry.get("files", []):
            fname = str(fobj.get("filename", ""))
            if source_filter and source_filter not in fname:
                continue
            bname = Path(fname).name
            summary = fobj.get("summary") or {}
            total_lines += int((summary.get("lines") or {}).get("count", 0))
            total_branches += int((summary.get("branches") or {}).get("count", 0))

            # Segments: [line, col, count, hasCount, isRegionEntry, isGapRegion]
            for seg in fobj.get("segments", []):
                if len(seg) >= 4 and seg[3] and int(seg[2]) > 0:
                    ln = int(seg[0])
                    col = int(seg[1])
                    lines.add(f"{bname}:L{ln}")
                    edges.add(f"{bname}:S{ln}:{col}")

            # Explicit branch records (LLVM 13+): [l1, c1, l2, c2, exec_count, false_exec_count, file_id, expanded_file_id, kind]
            for br in fobj.get("branches", []):
                if len(br) >= 6:
                    l1, c1 = int(br[0]), int(br[1])
                    t_cnt, f_cnt = int(br[4]), int(br[5])
                    if t_cnt > 0:
                        edges.add(f"{bname}:B{l1}:{c1}:T")
                    if f_cnt > 0:
                        edges.add(f"{bname}:B{l1}:{c1}:F")

    return edges, lines, total_branches, total_lines


def make_python_callable_runner(
    fn: Callable[[Dict[str, Any]], Mapping[str, float]],
    *,
    collect_coverage: bool = True,
    target_filename: Optional[str] = None,
) -> Callable[[Dict[str, Any]], EvalResult]:
    """Wrap an in-process Python function with zero-dependency `sys.settrace` edge coverage."""
    target_sub = target_filename or getattr(getattr(fn, "__code__", None), "co_filename", "")

    def _run(inputs: Dict[str, Any]) -> EvalResult:
        edges: Set[str] = set()
        lines: Set[str] = set()
        prev_line: Dict[str, int] = {}

        def _tracer(frame: Any, event: str, arg: Any) -> Any:
            del arg
            fname = frame.f_code.co_filename
            if target_sub and target_sub not in fname:
                return _tracer
            if event == "line":
                ln = frame.f_lineno
                bname = Path(fname).name
                lines.add(f"{bname}:L{ln}")
                prev = prev_line.get(fname)
                if prev is not None:
                    edges.add(f"{bname}:E{prev}->{ln}")
                else:
                    edges.add(f"{bname}:L{ln}")
                prev_line[fname] = ln
            return _tracer

        old_trace = sys.gettrace()
        if collect_coverage:
            sys.settrace(_tracer)
        try:
            raw = fn(dict(inputs))
            outs = {str(k): float(v) for k, v in raw.items()}
            return EvalResult(ok=True, outputs=outs, edges=edges, lines=lines)
        except Exception as exc:
            return EvalResult(ok=False, error=f"{type(exc).__name__}: {exc}", edges=edges, lines=lines)
        finally:
            if collect_coverage:
                sys.settrace(old_trace)

    return _run


def make_command_runner(
    cmd_template: str,
    *,
    cwd: Optional[Path] = None,
    coverage_binary: Optional[Path] = None,
    source_filter: Optional[str] = None,
    timeout_s: float = 10.0,
) -> Callable[[Dict[str, Any]], EvalResult]:
    """Wrap an external executable (C++/Fortran/Rust/Python) with optional LLVM source-based coverage.

    `cmd_template` receives inputs via `{input_json}` (path to JSON file) AND/OR individual
    `{param_name}` placeholders, and prints a JSON object of numeric outputs to stdout.
    """
    work_dir = Path(tempfile.mkdtemp(prefix="verikon_mine_"))
    counter = [0]

    def _run(inputs: Dict[str, Any]) -> EvalResult:
        counter[0] += 1
        idx = counter[0]
        inp_file = work_dir / f"in_{idx}.json"
        inp_file.write_text(json.dumps(inputs, sort_keys=True), encoding="utf-8")

        fmt_map: Dict[str, Any] = {"input_json": str(inp_file)}
        for k, v in inputs.items():
            fmt_map[k] = v
        try:
            cmd_str = cmd_template.format(**fmt_map)
        except KeyError as exc:
            raise MineError(f"Command template references unknown placeholder {exc}: {cmd_template!r}") from exc

        env = dict(os.environ)
        profraw = work_dir / f"case_{idx}.profraw"
        if coverage_binary is not None:
            env["LLVM_PROFILE_FILE"] = str(profraw)

        try:
            proc = subprocess.run(
                shlex.split(cmd_str),
                cwd=str(cwd) if cwd else None,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return EvalResult(ok=False, error=f"timeout after {timeout_s}s")

        edges: Set[str] = set()
        lines: Set[str] = set()
        tot_b = 0
        tot_l = 0
        if coverage_binary is not None and profraw.is_file():
            edges, lines, tot_b, tot_l = _extract_llvm_coverage(
                coverage_binary,
                profraw,
                work_dir,
                source_filter=source_filter,
            )
            try:
                profraw.unlink()
            except OSError:
                pass

        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            return EvalResult(
                ok=False,
                error=f"rc={proc.returncode}: {err_msg[:240]}",
                edges=edges,
                lines=lines,
                total_branches=tot_b,
                total_lines=tot_l,
            )

        try:
            outs = _parse_json_outputs(proc.stdout)
        except Exception as exc:
            return EvalResult(
                ok=False,
                error=f"invalid JSON output: {exc}",
                edges=edges,
                lines=lines,
                total_branches=tot_b,
                total_lines=tot_l,
            )
        return EvalResult(
            ok=True,
            outputs=outs,
            edges=edges,
            lines=lines,
            total_branches=tot_b,
            total_lines=tot_l,
        )

    _run._work_dir = work_dir  # type: ignore[attr-defined]
    return _run


def _boundary_values(p: ParamSpec) -> List[Any]:
    vals: List[float] = [
        0.0,
        p.lo,
        p.hi,
        0.5 * (p.lo + p.hi),
        1.0,
        -1.0,
        1e-12,
        -1e-12,
    ]
    if p.kind == "int":
        vals.extend([p.lo - 1, p.lo + 1, p.hi - 1, p.hi + 1, 2, -2])
    else:
        span = max(1.0, p.hi - p.lo)
        vals.extend([p.lo + 0.1 * span, p.hi - 0.1 * span, p.lo - 0.5 * span, p.hi + 0.5 * span])
    vals.extend(p.specials)
    dedup: List[Any] = []
    seen: Set[Any] = set()
    for v in vals:
        c = p.coerce(v)
        if c not in seen:
            seen.add(c)
            dedup.append(c)
    return dedup


def _generate_initial_seeds(params: Sequence[ParamSpec], rng: np.random.Generator) -> List[Dict[str, Any]]:
    seeds: List[Dict[str, Any]] = []
    mid = {p.name: p.coerce(0.5 * (p.lo + p.hi)) for p in params}
    seeds.append(dict(mid))
    seeds.append({p.name: p.coerce(0.0) for p in params})
    seeds.append({p.name: p.coerce(p.lo) for p in params})
    seeds.append({p.name: p.coerce(p.hi) for p in params})

    # One-at-a-time boundary sweep over every parameter
    for p in params:
        for val in _boundary_values(p):
            cand = dict(mid)
            cand[p.name] = val
            seeds.append(cand)

    # A handful of uniform interior samples
    for _ in range(min(12, max(4, 3 * len(params)))):
        sample: Dict[str, Any] = {}
        for p in params:
            if p.kind == "int":
                lo_i, hi_i = int(round(p.lo)), int(round(p.hi))
                sample[p.name] = int(rng.integers(lo_i, max(lo_i + 1, hi_i + 1)))
            else:
                sample[p.name] = float(rng.uniform(p.lo, p.hi))
        seeds.append(sample)

    # Deduplicate while preserving order
    unique: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()
    for s in seeds:
        key = json.dumps(s, sort_keys=True)
        if key not in seen_keys:
            seen_keys.add(key)
            unique.append(s)
    return unique


def _mutate_input(
    base: Dict[str, Any],
    other: Optional[Dict[str, Any]],
    params: Sequence[ParamSpec],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    cand = dict(base)
    n_mut = 1 if rng.random() < 0.7 else min(len(params), 2)
    idxs = rng.choice(len(params), size=n_mut, replace=False)
    for idx in idxs:
        p = params[int(idx)]
        cur = float(cand[p.name])
        op = int(rng.integers(0, 8))
        span = max(1.0, p.hi - p.lo)
        if op == 0:
            # Zero or tiny epsilon
            nxt = float(rng.choice([0.0, 1e-15, -1e-15, 1e-12, 1e-8]))
        elif op == 1:
            # Sign flip
            nxt = -cur
        elif op == 2:
            # Log-scale stretch / shrink
            factor = float(10.0 ** rng.uniform(-3.0, 3.0))
            nxt = cur * factor if cur != 0.0 else float(rng.uniform(p.lo, p.hi))
        elif op == 3:
            # Local Gaussian jitter
            nxt = cur + float(rng.normal(0.0, 0.15 * span))
        elif op == 4:
            # Boundary or beyond-boundary probe
            nxt = float(rng.choice([p.lo, p.hi, p.lo - span, p.hi + span, 1e3, -1e3]))
        elif op == 5 and other is not None:
            # Midpoint crossover with another coverage-interesting seed
            nxt = 0.5 * (cur + float(other[p.name]))
        elif op == 6 and p.specials:
            nxt = float(p.specials[int(rng.integers(0, len(p.specials)))])
        else:
            # Uniform draw in [lo, hi] (or ±1 step for ints)
            if p.kind == "int":
                nxt = cur + float(rng.choice([-2, -1, 1, 2]))
            else:
                nxt = float(rng.uniform(p.lo, p.hi))
        cand[p.name] = p.coerce(nxt)
    return cand


def _classify_pair(
    leg: EvalResult,
    cand: Optional[EvalResult],
    *,
    rtol: float,
    atol: float,
) -> Tuple[str, float, float]:
    leg_finite = leg.ok and _all_finite(leg.outputs)
    if cand is None:
        return ("MATCH" if leg_finite else "LEGACY_CRASH_OR_NONFINITE", 0.0, 0.0)

    cand_finite = cand.ok and _all_finite(cand.outputs)
    if not leg_finite and cand_finite:
        return "LEGACY_CRASH_OR_NONFINITE", float("inf"), float("inf")
    if leg_finite and not cand_finite:
        return "CANDIDATE_BUG_OR_SPEC_GAP", float("inf"), float("inf")
    if not leg_finite and not cand_finite:
        return "BOTH_NONFINITE_OR_ERROR", 0.0, 0.0

    keys = sorted(set(leg.outputs.keys()) | set(cand.outputs.keys()))
    max_abs = 0.0
    max_rel = 0.0
    diverged = False
    for k in keys:
        if k not in leg.outputs or k not in cand.outputs:
            return "VALUE_DIVERGENCE", float("inf"), float("inf")
        lv = float(leg.outputs[k])
        cv = float(cand.outputs[k])
        ad = abs(cv - lv)
        rd = ad / max(1.0, abs(lv))
        max_abs = max(max_abs, ad)
        max_rel = max(max_rel, rd)
        if ad > atol + rtol * abs(lv):
            diverged = True
    return ("VALUE_DIVERGENCE" if diverged else "MATCH"), max_abs, max_rel


def mine_legacy_oracle(
    params: Sequence[ParamSpec],
    legacy_runner: Callable[[Dict[str, Any]], EvalResult],
    *,
    candidate_runner: Optional[Callable[[Dict[str, Any]], EvalResult]] = None,
    budget: int = 120,
    seed: int = 42,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    out_dir: Optional[Path] = None,
    name: str = "mined_oracle",
) -> Dict[str, Any]:
    """Run coverage-guided legacy oracle mining + optional differential divergence discovery."""
    if not params:
        raise MineError("At least one ParamSpec is required for `verikon mine`")

    rng = np.random.default_rng(int(seed))
    seeds = _generate_initial_seeds(params, rng)

    seen_edges: Set[str] = set()
    seen_lines: Set[str] = set()
    total_branches = 0
    total_lines = 0
    evaluated_keys: Set[str] = set()

    corpus_inputs: List[Dict[str, Any]] = []
    corpus_records: List[Dict[str, Any]] = []
    witnesses: List[Dict[str, Any]] = []
    witness_signatures: Set[str] = set()
    total_evals = 0

    def _eval_and_record(inp: Dict[str, Any], origin: str) -> None:
        nonlocal total_branches, total_lines, total_evals
        key = json.dumps(inp, sort_keys=True)
        if key in evaluated_keys:
            return
        evaluated_keys.add(key)
        total_evals += 1

        leg = legacy_runner(inp)
        cand = candidate_runner(inp) if candidate_runner is not None else None

        total_branches = max(total_branches, leg.total_branches)
        total_lines = max(total_lines, leg.total_lines)
        new_edges = sorted(leg.edges - seen_edges)
        new_lines = sorted(leg.lines - seen_lines)
        seen_edges.update(leg.edges)
        seen_lines.update(leg.lines)

        cls, max_abs, max_rel = _classify_pair(leg, cand, rtol=rtol, atol=atol)
        is_interesting_failure = cls in (
            "LEGACY_CRASH_OR_NONFINITE",
            "CANDIDATE_BUG_OR_SPEC_GAP",
            "VALUE_DIVERGENCE",
        )

        # Keep in minimized corpus iff it hits unseen legacy coverage OR discovers a new failure signature
        w_sig = f"{cls}:{','.join(sorted(leg.edges))}:{leg.error[:40]}"
        is_new_witness = is_interesting_failure and (w_sig not in witness_signatures)
        if new_edges or new_lines or is_new_witness or not corpus_inputs:
            rec = {
                "case_id": len(corpus_records),
                "origin": origin,
                "inputs": dict(inp),
                "classification": cls,
                "new_edges_count": len(new_edges),
                "new_lines_count": len(new_lines),
                "legacy_ok": leg.ok,
                "legacy_outputs": dict(leg.outputs),
                "legacy_error": leg.error,
                "candidate_ok": cand.ok if cand is not None else None,
                "candidate_outputs": dict(cand.outputs) if cand is not None else None,
                "candidate_error": cand.error if cand is not None else None,
                "max_abs": None if math.isinf(max_abs) else max_abs,
                "max_rel": None if math.isinf(max_rel) else max_rel,
            }
            corpus_inputs.append(dict(inp))
            corpus_records.append(rec)
            if is_new_witness:
                witness_signatures.add(w_sig)
                witnesses.append(rec)

    try:
        # Phase 1: deterministic boundary & corner seeds
        for s in seeds:
            _eval_and_record(s, "seed")

        # Phase 2: coverage-guided evolutionary mutation loop
        for step in range(max(0, int(budget))):
            if not corpus_inputs:
                break
            base_idx = int(rng.integers(0, len(corpus_inputs)))
            other_idx = int(rng.integers(0, len(corpus_inputs))) if len(corpus_inputs) > 1 else None
            mut = _mutate_input(
                corpus_inputs[base_idx],
                corpus_inputs[other_idx] if other_idx is not None else None,
                params,
                rng,
            )
            _eval_and_record(mut, f"mut:{step}")
    finally:
        for r in (legacy_runner, candidate_runner):
            wdir = getattr(r, "_work_dir", None)
            if isinstance(wdir, Path) and wdir.exists():
                shutil.rmtree(wdir, ignore_errors=True)

    branch_edges = [e for e in seen_edges if ":B" in e]
    branch_cov_pct = (100.0 * len(branch_edges) / total_branches) if total_branches > 0 else None
    line_cov_pct = (100.0 * len(seen_lines) / total_lines) if total_lines > 0 else None

    counts_by_class: Dict[str, int] = {}
    for rec in corpus_records:
        c = str(rec["classification"])
        counts_by_class[c] = counts_by_class.get(c, 0) + 1

    report: Dict[str, Any] = {
        "schema": MINE_SCHEMA,
        "name": name,
        "seed": int(seed),
        "budget": int(budget),
        "total_evaluations": total_evals,
        "minimized_corpus_size": len(corpus_records),
        "coverage": {
            "unique_edges": len(seen_edges),
            "unique_lines": len(seen_lines),
            "unique_branches": len(branch_edges),
            "total_branches": total_branches,
            "total_lines": total_lines,
            "branch_coverage_pct": round(branch_cov_pct, 2) if branch_cov_pct is not None else None,
            "line_coverage_pct": round(line_cov_pct, 2) if line_cov_pct is not None else None,
        },
        "classifications": counts_by_class,
        "witness_count": len(witnesses),
        "witnesses": witnesses,
        "corpus": corpus_records,
    }

    if out_dir is not None:
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        # Freeze finite matched/legacy arrays into a deterministic .npz golden oracle
        npz_arrays: Dict[str, np.ndarray] = {}
        for p in params:
            npz_arrays[f"in_{p.name}"] = np.asarray([r["inputs"][p.name] for r in corpus_records], dtype=np.float64)
        out_keys = sorted({k for r in corpus_records for k in (r["legacy_outputs"] or {}).keys()})
        for ok in out_keys:
            npz_arrays[f"legacy_{ok}"] = np.asarray(
                [float((r["legacy_outputs"] or {}).get(ok, float("nan"))) for r in corpus_records],
                dtype=np.float64,
            )
        npz_path = out_dir / f"{name}.npz"
        np.savez(npz_path, **npz_arrays)
        npz_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        report["oracle_npz"] = str(npz_path)
        report["oracle_npz_sha256"] = npz_sha

        meta_path = out_dir / f"{name}.json"
        def _sanitize_json(obj: Any) -> Any:
            if isinstance(obj, float):
                if math.isnan(obj):
                    return "NaN"
                if math.isinf(obj):
                    return "Infinity" if obj > 0 else "-Infinity"
                return obj
            if isinstance(obj, dict):
                return {k: _sanitize_json(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_sanitize_json(v) for v in obj]
            return obj

        meta_path.write_text(
            json.dumps(_sanitize_json(report), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        report["oracle_json"] = str(meta_path)

    return report
