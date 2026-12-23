---
name: verified-hep-dev
description: Standard development, verification, optimization, and GitHub PR workflow for any Verus + hepqual scientific library. Use whenever adding a physics model/systematic, fixing a numerical/I/O bug, optimizing runtime/memory, or preparing a PR in this repository.
---

# Verified HEP Development & Review Workflow

This repository follows a 3-layer architecture:
1. **Verified Plans (Verus Rust, `verus/src/`):** proves discrete invariants (bounds, overflow, binary framing, memory budgets, slot/thread plans, well-scoped formula IR).
2. **Transactional State & Explicit Precision:** mutable cache/device updates are all-or-nothing (or fail closed); precision settings (`x64`, `jax_default_matmul_precision="highest"`) are explicit and frozen.
3. **Universal Qualification & Optimization (`hepqual`):** checks floating-point physics (`run`, `delta`), deterministic work (`bench --mode structural`), dedicated-hardware speed (`bench --mode measured` + `compare`), architectural guards (`guard`), and PR review integrity (`review`).

---

## 1. Classify Your Change First

| Tier | Examples | Where You Edit | Never Touch |
| :--- | :--- | :--- | :--- |
| **0 — Pure Python** | CLI flags, plotting, diagnostics, composing existing models/systematics | Python wrapper / CLI + unit tests | `verus/src/`, `_verified_kernels.py` |
| **1 — Physics Formula** | New NP term, morphing hinge, analytic PDF, constraint, AD edge-case guard | Verus IR builder (`verus/src/`) → regenerate via `verus/build.sh` | Hand-editing `_verified_kernels.py` directly |
| **2 — Verified Plan** | Allocator, sharding, cache decoder, sparse layout, memory budget | Verus Rust (`verus/src/`) + proofs + runtime store | Adding `assume` / `admit` / `external_body` |
| **P — Performance** | Vectorization, batching, caching, GPU residency, thread scaling | Execution/sharding layer (or verified planner) | `hepqual/policies/*.json`, tolerances, or oracles in the same PR |

---

## 2. Hard Non-Negotiable Rules

1. **Never weaken acceptance criteria:** Do not loosen `rtol`/`atol`, raise ceilings in `hepqual/policies/*.json`, add `pytest.mark.skip`/`xfail`, delete tests, or insert `assume`/`admit`/`external_body` in verified Rust. CI (`hepqual review`) hard-blocks all of these.
2. **Never hand-edit generated files:** `_verified_kernels.py`, `_verified_dispatch.py`, and `docs/verification/**` are generated. Always edit the source builder and re-run the generator (`verus/build.sh` and `verus_audit.py docs`).
3. **Never claim a speedup without a One-Factor dedicated-hardware receipt:** Structural CI (`bench --mode structural`) proves *less work*, not wall-clock time. Wall-clock speedup claims require `HEPQUAL_DEDICATED=1 python -m hepqual bench ... --mode measured` bound to a passing `qualification_sha256`, compared via `hepqual compare` with at most one factor changed.
4. **Never hide missing hardware or missing artifacts:** Unavailable GPU targets or missing native libraries must fail closed with `MISSING_EVIDENCE`, never `PASS`.
5. **Keep physics changes auditable:** When adding or changing a formula, verify (a) recovery of the previous model when the new parameter is disabled (if applicable), (b) finite derivatives across boundary/zero inputs, and (c) numerical parity against an independent reference. If you must update a reference alongside an intentional physics change, state the physical justification explicitly in the PR.

---

## 3. Required Local Gate Loop Before Opening a PR

Run from the repository root (prefix with `PYTHONPATH=tools` in standalone framework repositories where `hepqual` lives under `tools/hepqual/`):

```bash
# 0. Inspect current repo state (proof coverage, native builds, budgets, docs)
python -m hepqual status

# 1. If Rust / Verus IR changed: verify proofs & regenerate emitted kernels/binaries
bash verus/build.sh --check          # (or framework's verus/build.sh)

# 2. Architectural, translation, and precision guards
python -m hepqual guard

# 3. Physics qualification (parity, multi-scale Taylor R1/R2, fault rollback, XLA memory)
python -m hepqual run <framework> --tier pr --target cpu

# 4. Deterministic structural performance budgets (zero clock flakiness)
python -m hepqual bench <framework> --tier pr --mode structural

# 5. Base-vs-head numerical shift on aligned seed (101)
python -m hepqual delta <framework> --base main --head WORKTREE

# 6. Refresh zero-drift verification docs if specs/formulas/files changed
python tools/verus_audit.py docs <framework_dir> --out <docs_dir> --check

# 7. Preview the exact 3-row GitHub PR Review Card locally
python -m hepqual review --base main --head WORKTREE
```

*(Need to inspect a formula or symbol first? Run `python tools/verus_audit.py explain <framework_dir> <query>`.)*

---

## 4. Writing a Physicist-First Pull Request

Keep the PR description concise and readable by a domain physicist in under 30 seconds:
1. **What changed in plain physics/engineering terms** (1–3 sentences; highlight the exact formula term, edge case, or algorithmic change).
2. **Numerical / work impact** (state exact `hepqual delta` shift, whether old-model recovery holds, and any work/memory change—or explicitly state *"No wall-clock speedup measured"*).
3. **What needs human review** (e.g., sign/units of a new parameter, or approval of a protected policy update).

Do not paste raw Rust proof diffs or verbose logs into the PR body—`.gitattributes` auto-collapses generated code in *Files Changed*, and GitHub CI posts the authoritative 3-row `hepqual review` card automatically.
