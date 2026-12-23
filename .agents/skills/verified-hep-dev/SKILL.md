---
name: verified-hep-dev
description: Standard development, verification, optimization, and GitHub PR workflow for any Verus + hepqual scientific library. Use whenever adding a physics model/systematic, fixing a numerical/I/O bug, optimizing runtime/memory, or preparing a PR in this repository.
---

# Verified HEP Development & Review Workflow

This repository follows a 3-layer architecture configured declaratively by `hepqual.toml`:
1. **Verified Plans (Verus Rust, `verus/src/`):** proves discrete invariants (bounds, overflow, binary framing, memory budgets, slot/thread plans, well-scoped formula IR).
2. **Transactional State & Explicit Precision:** mutable cache/device updates are all-or-nothing (or fail closed); precision settings (`x64`, `jax_default_matmul_precision="highest"`) are explicit and frozen.
3. **Universal Harness (`hepqual`):** single CLI for repo inspection (`status`, `explain`), all PR gates (`check`), dedicated-hardware One-Factor benchmarks (`bench` + `compare`), and GitHub PR aggregation (`review`).

---

## 1. Classify Your Change (3 Tiers = 3 Layers)

| Tier | Examples | Where You Edit | Never Touch |
| :--- | :--- | :--- | :--- |
| **1 — Wrapper / CLI (Python only)** | CLI flags, plotting, diagnostics, composing existing systematics | Python wrapper / CLI + unit tests | `verus/src/`, `_verified_kernels.py` |
| **2 — Physics Formula (Verus IR)** | New NP term, morphing hinge, analytic PDF, constraint, AD edge-case guard | Verus IR builder (`verus/src/`) → regenerate via `build_cmd` in `hepqual.toml` | Hand-editing `_verified_kernels.py` directly |
| **3 — Systems & Performance** | Allocator, sharding, cache decoder, sparse layout, GPU residency, thread scaling | Verus plans (`verus/src/`) and/or execution/sharding layer | `hepqual/policies/*.json`, `hepqual.toml` ratchets, tolerances, or oracles in the same PR |

---

## 2. Hard Non-Negotiable Rules

1. **Never weaken acceptance criteria:** Do not loosen `rtol`/`atol`, raise ceilings in `hepqual/policies/*.json` or ratchets in `hepqual.toml`, add `pytest.mark.skip`/`xfail`, delete tests, or insert `assume`/`admit`/`external_body` in verified Rust. CI (`hepqual review` running from trusted `BASE_SHA`) hard-blocks all of these.
2. **Never hand-edit generated files:** `_verified_kernels.py`, `_verified_dispatch.py`, and `docs/verification/**` are generated. Always edit the source builder and regenerate via `build_cmd` / `python -m hepqual docs --write`.
3. **Never claim a speedup without a One-Factor dedicated-hardware receipt:** Structural CI (`bench --mode structural`) proves *less work*, not wall-clock time. Wall-clock speedup claims require `HEPQUAL_DEDICATED=1 python -m hepqual bench ... --mode measured` bound to a passing `qualification_sha256`, compared via `hepqual compare` with at most one factor changed.
4. **Never hide missing hardware or missing artifacts:** Unavailable GPU targets, crashed delta runs, or missing native libraries must fail closed (`MISSING_EVIDENCE` / `ERROR` / `BLOCKED`), never `PASS`.
5. **Keep physics changes auditable:** When adding or changing a formula, verify (a) recovery of the previous model when the new parameter is disabled, (b) finite derivatives across boundary/zero inputs, and (c) numerical parity against an independent reference.

---

## 3. The 4 Everyday `hepqual` Commands

Run from the repository root (if `hepqual` is vendored under `tools/hepqual/` rather than pip-installed, prefix with `PYTHONPATH=tools`):

```bash
# 1. Inspect repo health or look up any formula / Verus symbol
python -m hepqual status
python -m hepqual explain <query>

# 2. Run the complete PR gate loop (guard + AD fuzzer + run + structural bench + delta + docs --check + 3-row PR card)
python -m hepqual check --base main --build

# 3. Dedicated-hardware wall-clock benchmarking (Lane 2, One-Factor Rule)
HEPQUAL_DEDICATED=1 python -m hepqual bench <fw> --mode measured --target v100 --receipt /tmp/prof.json
python -m hepqual compare /tmp/base_prof.json /tmp/cand_prof.json

# 4. Regenerate zero-drift verification docs when specs/formulas/files change
python -m hepqual docs --write
```

*(Lower-level plumbing subcommands `guard`, `run`, `delta`, `review`, and `verify` remain available for targeted debugging.)*

---

## 4. Writing a Physicist-First Pull Request

Keep the PR description concise and readable by a domain physicist in under 30 seconds:
1. **What changed in plain physics/engineering terms** (1–3 sentences; highlight the exact formula term, edge case, or algorithmic change).
2. **Numerical / work impact** (state exact `hepqual delta` shift, whether old-model recovery holds, and any work/memory change—or explicitly state *"No wall-clock speedup measured"*).
3. **What needs human review** (e.g., sign/units of a new parameter, or approval of a protected policy update).

Do not paste raw Rust proof diffs or verbose logs into the PR body—`.gitattributes` auto-collapses generated code in *Files Changed*, and GitHub CI posts the authoritative 3-row `hepqual review` card automatically.
