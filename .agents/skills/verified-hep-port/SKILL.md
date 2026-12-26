---
name: verified-hep-port
description: Day-0 to production playbook for porting a legacy C++, Fortran, TensorFlow, or Python scientific/HEP library into Verus-verified Rust (+ optional byte-checked FP64 JAX) with hepqual qualification, real-data parity, and prebuilt container releases. Use whenever onboarding or rewriting a new library from scratch.
---

# Porting a Legacy Scientific Library to Verus + `hepqual`

Use this skill when porting an existing legacy library (C++, Fortran, ROOT/Cling, TensorFlow, or pure Python) into a formally verified, drop-in replacement. For everyday maintenance, extensions, and PRs on an *already-ported* library, use `.agents/skills/verified-hep-dev/SKILL.md`.

---

## Phase 0: Bound, Profile & Capture Real-Data Oracles

Never rewrite blind and never edit the pinned upstream reference repo.

1. **Initialize the `hepqual` manifest and capture legacy oracles on real inputs:**
   ```bash
   hepqual init <project_name> --path /path/to/new_repo
   hepqual oracle capture --name nominal --out qualification/oracles --threads 1,4 --cmd "<legacy_cmd>"
   ```
2. **Use real production inputs early:** Synthetic 6-bin toys hide dynamic-range, edge-bin, and multi-scale derivative bugs. Record exact upstream commit SHAs, input file identities, runtime, peak RSS, and thread counts (`-j 1` and `-j N`).
3. **Profile the legacy code first:** Separate startup/JIT/I/O from compute loops and peak memory spikes. Know which 2–3 structures dominate wall time and RAM before writing a line of Rust.

---

## Phase 1: Choose the Target Architecture (3 Proven Patterns)

Pick the simplest pattern that matches how physicists run the library:

| Pattern | When to Use | Examples | Trust Boundary |
| :--- | :--- | :--- | :--- |
| **A — Pure Verus Rust Binary** | Standalone CLI simulator/generator with no Python or GPU AD requirement | `guinea-pig-verus` | Only `main.rs` (stdio/files) and `pool.rs` (OS threads) outside `verus!` |
| **B — Verus C-ABI Core + Thin Host** | High-throughput CPU event loops, histogramming, MC generators, or C++/ROOT plugins | `narf-verus`, `nnlojet-verus`, `wremnants-verus` | All math, selection, parsers, layouts, and accumulators inside `verus!`; raw-pointer shims isolated in `lib.rs`; C++/Python readers do zero physics |
| **C — Verus SSA IR → Byte-Checked FP64 JAX + Verus Rust Core** | Differentiable GPU/CPU likelihood fits, splines, or physics models needing exact Hessians/HVPs | `scetlib-verus-jax`, `rabbit-verus-jax`, `egm-tnp-verus-jax`, `recoil-calibration-verus-jax` | Verus proves IR well-scopedness, shapes, AD guards, and discrete plans; 1-to-1 AST printer emits `_verified_kernels.py` checked byte-for-byte in CI |

---

## Phase 2: Maximize the Verus Trust Boundary (Zero Shortcuts)

Move everything that *can* live inside `verus!{}` into `verus!{}` — including binary/FlatBuffer/runcard/JSON parsers, table lookups, sparse-to-dense packers, radix sorts, solvers, and physics formulas.

1. **Zero proof bypasses inside verified modules:** `0` `assume`, `0` `admit`, `0` `external_body`, `0` `unsafe` inside `verus!{}`. Verify via `verus_audit.py audit . --json` (`escapes_total == 0`, `unsafe_in_verus == 0`).
2. **Isolate irreducible boundaries cleanly:**
   - **`verus/src/std_primitives.rs`:** Postcondition-free `assume_specification` entries *only* for Rust stdlib IEEE-754 `f64` intrinsics (`exp`, `ln`, `sqrt`, `mul_add`, etc.) — never project logic or assumed math identities.
   - **`verus/src/lib.rs` / `ffi.rs`:** Strictly `#[no_mangle] pub unsafe extern "C" fn` raw-pointer-to-slice/Box shims with zero algorithmic logic.
   - **C++/Python I/O readers:** Raw branch/file deserialization only — zero physics cuts, calibrations, weights, or math.
3. **Fail closed everywhere:** Reject unsupported modes, missing calibration files, schema mismatches, non-finite inputs, or unimplemented higher orders explicitly (`Err` / non-zero status / `NotImplementedError`) — never silently fall back or approximate.

---

## Phase 3: Verus, Z3 & Performance Engineering Rules

1. **Keep Z3 fast and modular:**
   - Run Verus with `--num-threads 4 --rlimit 5` (up to `10` for heavy modules). Never build monolithic functions that spin Z3; split large pipelines into small verified helpers with narrow preconditions/postconditions.
   - For SSA IR emitters, use O(1) linear-integer-arithmetic (LIA) `KernelBuilder` helpers so proof time scales linearly with kernel count.
2. **Zero-copy & allocation hygiene inside `verus!`:**
   - Use `vec![0.0_f64; n]` (`calloc` zero-page copy-on-write) instead of `while i < n { v.push(0.0); }` — avoids multi-second page-fault storms and physical RAM bloat on sparse multidimensional histograms.
   - Hoist per-event `Vec::new()` coordinate vectors to stack arrays and precompute constant table factors at load time.
3. **Unlock hardware performance inside safe verified Rust:**
   - Before reaching for unsafe intrinsics, exploit **exact algebraic factorizations** (e.g., precomputing spline basis contractions, block-diagonal/symmetric half-triangle Hessians, diagonal/banded sparse storage), **lock-free thread-local compute scratch** decoupled from shared histogram accumulators, and Rust's safe `.mul_add()` (hardware FMA) with 4-way independent accumulators so LLVM auto-vectorizes cleanly.

---

## Phase 4: Real-Data & Floating-Point Failure Modes to Audit Explicitly

Verus proves memory safety, integer overflow freedom, layout bijections, and IR structure — it does **not** prove IEEE-754 rounding or GPU compiler lowering. Always check these five failure modes on real data:

1. **ROOT `TH1`/`TH2` 1-ULP bin-edge trap:** Regular-axis division `(x - lo) / width` can differ by 1 ULP from ROOT's `FindFixBin` at exact integer edges (e.g., `Pileup_nTrueInt = 29.0`). Always load ROOT calibration tables with explicit variable bin edges (`prefer_variable=True`) so bin lookups match bit-for-bit.
2. **AD-singularity `0/0` and `sqrt(0)` NaNs:** Every differentiable JAX kernel must guard divisions, logs, and square roots (`safe_div`, `safe_sqrt`, `safe_log`, `where` with safe inner operands) and pass `hepqual guard --ad-fuzz` across all emitted kernels and boundary corners.
3. **FP64 / TF32 precision hygiene:** Enforce `jax_enable_x64=True` and `jax_default_matmul_precision="highest"` at package import (verified by `hepqual guard`).
4. **Synthetic tests lie about quantization and mixed precision:** Never ship reduced-precision storage (e.g., `float32` contractions or shared-scale `int16` deltas) based only on small synthetic checks. Always verify first/second derivatives (`jac`, `hvp`, full fit convergence) on real production caches and real target GPUs — if dynamic range breaks derivatives or triggers slow cuBLAS fallbacks, reject it or keep it off by default with an explicit warning.
5. **Upstream undefined behavior (UB) triage:** When a single bin differs on real data, inspect the exact event before relaxing any tolerance. Legacy C++/ROOT code can contain real out-of-bounds reads (e.g., indexing `[0]` on an empty `ROOT::RVec`). Never replicate upstream UB — keep the Verus bounds check, verify the exact event IDs, and document the upstream bug clearly.

---

## Phase 5: Packaging, Container Releases & CI Scaffolding

Every ported standalone repository must ship with zero-friction installation and identical governance:

1. **Prebuilt Linux x86-64 releases (zero Rust/Verus required for physicists):**
   - Build portable `x86-64-v3` `.so` libraries (and Linux wheels bundling the `.so` where applicable) inside the experiment's target Linux container (e.g., `wmassdevrolling`).
   - Run `bash verus/build.sh --check` inside the container, verify all exported C-ABI symbols via `nm -D` + `ctypes.CDLL`, run the full `pytest` suite against the built `.so`, generate and verify `SHA256SUMS.txt`, and publish a versioned GitHub Release (`vX.Y.Z-linux-x86_64`).
   - Never commit `.so`, `.dylib`, `target/`, `build/`, or `__pycache__` binaries to git.
2. **Standard verification & agent scaffolding in the standalone repo root:**
   - `hepqual.toml` + `tools/verus_audit.py` + `tools/hepqual/` (with framework adapter & policy JSON)
   - `.github/workflows/hepqual.yml` & `.github/workflows/verus-audit.yml` (using pinned direct Verus release URLs — avoid unauthenticated `api.github.com` calls that hit rate limits) + `.github/CODEOWNERS` + `.github/ISSUE_TEMPLATE/physics_extension.yml` + `.gitattributes`
   - `AGENTS.md` + `CLAUDE.md` + `CONTRIBUTING_VERIFIED.md` + `.agents/skills/{verified-hep-dev,verified-hep-port}/SKILL.md`
   - `docs/verification/{README.md,TRUST.md,parity.json}` generated via `hepqual docs --write` and checked byte-for-byte with `hepqual docs --check`
3. **Never hardcode volatile counts** (Verus check counts, C-ABI symbol counts, or SLOC totals) in hand-written `AGENTS.md`, `CLAUDE.md`, or `CONTRIBUTING_VERIFIED.md` — point agents and humans to `bash verus/build.sh --check` and `hepqual status` so instructions never go stale.
