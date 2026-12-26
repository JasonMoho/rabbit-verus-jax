---
name: verified-hep-dev
description: Standard development, verification, optimization, and GitHub PR workflow for any Verus + hepqual scientific library. Use whenever adding a physics model/systematic, fixing a numerical/I/O bug, optimizing runtime/memory, syncing standalone repos, or preparing a PR in this repository.
---

# Verified HEP Development & Review Workflow

This repository follows a 3-layer architecture configured declaratively by `hepqual.toml`:
1. **Verified Plans & Cores (Verus Rust, `verus/src/`):** proves discrete invariants (bounds, overflow, binary/FlatBuffer framing, memory budgets, slot/thread plans, well-scoped formula IR) with zero `assume`/`admit`/`external_body`/`unsafe`.
2. **Transactional State & Explicit Precision:** mutable cache/device updates are all-or-nothing (fail closed); precision settings (`x64`, `jax_default_matmul_precision="highest"`) are explicit and frozen.
3. **Universal Harness (`hepqual`):** single CLI for repo inspection (`status`, `explain`), all PR gates (`check`), dedicated-hardware One-Factor benchmarks (`bench` + `compare`), and GitHub PR aggregation (`review`).

*(Porting a brand-new legacy library from scratch? Use `.agents/skills/verified-hep-port/SKILL.md`.)*

---

## 1. Classify Your Change (3 Tiers = 3 Layers)

| Tier | Examples | Where You Edit | Never Touch |
| :--- | :--- | :--- | :--- |
| **1 — Wrapper / CLI (Python only)** | CLI flags, plotting, diagnostics, composing existing systematics | Python wrapper / CLI + unit tests | `verus/src/`, `_verified_kernels.py` |
| **2 — Physics Formula (Verus IR or Rust)** | New NP term, morphing hinge, analytic PDF, systematic weight, AD edge-case guard | Verus builder (`verus/src/`) → regenerate via `build_cmd` in `hepqual.toml` | Hand-editing `_verified_kernels.py` directly |
| **3 — Systems & Performance** | Allocator, sharding, cache/FlatBuffer decoder, sparse layout, GPU residency, thread scaling | Verus plans/cores (`verus/src/`) and/or execution/sharding layer | `hepqual/policies/*.json`, `hepqual.toml` ratchets, tolerances, or oracles in the same PR |

---

## 2. Hard Non-Negotiable Rules

1. **Never weaken acceptance criteria:** Do not loosen `rtol`/`atol`, raise ceilings in `hepqual/policies/*.json` or ratchets in `hepqual.toml`, add `pytest.mark.skip`/`xfail`, delete tests, or insert `assume`/`admit`/`external_body`/`unsafe` inside verified Rust. CI (`hepqual review` running from trusted `BASE_SHA`) hard-blocks all of these.
2. **Never hand-edit generated files:** `_verified_kernels.py`, `_verified_dispatch.py`, and `docs/verification/**` are generated. Always edit the Verus source and regenerate via `build_cmd` / `python -m hepqual docs --write`.
3. **Profile first, optimize second, prove equivalence:** Measure exact phase/subsystem timings and peak RSS (`VmHWM`) before optimizing. Prefer exact algebraic reductions, lock-free thread-local compute scratch, `vec![0.0_f64; n]` (`calloc` COW), and safe hardware `.mul_add()` FMA inside `verus!`. Keep Verus proofs modular (`--num-threads 4 --rlimit 5..10`) so Z3 stays fast.
4. **Verify precision and performance on real data and target hardware:** Synthetic unit tests do not catch real dynamic-range quantization blowups (e.g., mixed precision/int16 degrading real `HVP`s) or GPU compiler fallbacks. Wall-clock speedup claims require a dedicated-hardware One-Factor receipt (`HEPQUAL_DEDICATED=1 hepqual bench ... --mode measured` + `hepqual compare`) bound to a passing qualification receipt.
5. **Fail closed on missing hardware, artifacts, or unsupported modes:** Unavailable GPUs, missing calibration files, schema mismatches, or unimplemented physics orders must raise/return explicit errors (`MISSING_EVIDENCE` / `ERROR` / `NotImplementedError`), never silently approximate or `PASS`.
6. **Keep physics changes auditable:** When adding or changing a formula, verify (a) recovery of the previous model when the new parameter is disabled, (b) finite derivatives across boundary/zero inputs (`hepqual guard --ad-fuzz`), and (c) numerical parity against an independent reference on real inputs.
7. **Sync standalone repos safely:** Before syncing from a monorepo to a standalone repo, inspect the standalone repo's directory layout and recent commits so standalone-only modules, build paths (`verus/` vs `verus_jax/`), and CI workflows are preserved. Regenerate `docs/verification/` inside the standalone repo, never commit `.so`/`.dylib` binaries, and verify CI passes.

---

## 3. Everyday `hepqual` Commands

Run from the repository root (`python -m hepqual`, or `PYTHONPATH=tools:. python -m hepqual` in standalone repos that vendor `tools/hepqual`):

```bash
# 0. Preflight check (manifest, adapters, tools, build freshness, hardware, profiles)
hepqual doctor

# 1. Inspect repo health or look up any formula / Verus symbol with exact edit spans
hepqual status
hepqual explain <query> --edit-guide

# 2. Run the complete PR gate loop (freshness + guard + AD fuzzer + run + structural bench + delta + docs --check + PR card)
#    Exit codes: 0=PASS, 1=FAIL, 2=ERROR/CONFIG, 3=MISSING_EVIDENCE
hepqual check --base main --build          # rebuilds only if inputs/outputs are stale
hepqual check --base main --format json    # structured hepqual.check.v2 repair JSON for coding agents

# 3. Dedicated-hardware wall-clock benchmarking (Lane 2, One-Factor Rule)
HEPQUAL_DEDICATED=1 hepqual bench <fw> --mode measured --target v100 --profile <name> --receipt /tmp/prof.json
hepqual compare /tmp/base_prof.json /tmp/cand_prof.json --qual-base /tmp/q_base.json --qual-cand /tmp/q_cand.json

# 4. Regenerate zero-drift verification docs when specs/formulas/files change
hepqual docs --write
```

*(Lower-level plumbing subcommands `guard`, `run`, `delta`, `review`, and `verify` remain available for targeted debugging.)*

---

## 4. Writing a Physicist-First Pull Request

Keep the PR description concise and readable by a domain physicist in under 30 seconds:
1. **What changed in plain physics/engineering terms** (1–3 sentences; highlight the exact formula term, edge case, or algorithmic change).
2. **Numerical / work impact** (exact parity / `hepqual delta` shift, old-model recovery, and measured or structural work/memory change—or explicitly state *"No wall-clock speedup measured"*).
3. **What needs human review** (e.g., sign/units of a new parameter, real upstream UB divergence, or approval of a protected policy update).

Do not paste raw Rust proof diffs or verbose logs into the PR body—`.gitattributes` auto-collapses generated code in *Files Changed*, and GitHub CI posts the authoritative 3-row `hepqual review` card automatically.
