# Extending Verified HEP Frameworks (Guardrailed Playbook)

Physicists do **not** need to hand-write Rust or Verus proofs to add a new physics model, systematic, or histogram feature. Use the **issue $\to$ agent PR $\to$ `verus-audit` review** loop below.

## 1. Describe the change in plain English or LaTeX

Open a GitHub issue using the [Physics Extension template](.github/ISSUE_TEMPLATE/physics_extension.yml):
- State the exact formula (LaTeX) or discrete behavior (edge cases, bin rules, CLI flags).
- Cite the upstream reference file/line or paper equation and attach a small reference check (or target parity tolerance).

## 2. Implement with a coding agent (or manually in Rust/Verus)

Every change to a verified crate must satisfy all five hard gates:
1. **Proofs pass with zero bypasses:** No new `admit`, `assume`, `external_body`, or unverified project axioms.
2. **Codegen byte-parity passes:** For `scetlib` and `rabbit`, re-run `verus/build.sh --check` so `_verified_kernels.py` matches the verified IR byte-for-byte.
3. **AD-NaN corner fuzzer passes:** Run `python3 tools/ir_ad_fuzzer.py engine/scetlib_verus_jax engine/fit` — zero NaN/Inf values or 1st-order gradients at corner singularities (`bT=0`, `lam_inf=0`, `nobs=0`, Taylor thresholds).
4. **Boundary ABI & golden traces pass:** Run `python3 tools/boundary_guard.py all` — C++ struct sizes/offsets and downstream golden traces match.
5. **Docs stay zero-drift & docstrings stay fresh:** Update `///` summaries whenever a public spec changes and regenerate `docs/verification/` so `--check` passes.

Run all checks locally in one command before opening a PR:

```bash
bash tools/verify_extension.sh
```

## 3. Review the PR without reading raw proofs

GitHub Actions (`.github/workflows/verus-audit.yml`) automatically posts a **Verification Review Card** on the pull request showing:
- **Public Specs:** Changed functions and any **stale `///` doc comments**.
- **Formula Changes (LaTeX):** Exact before/after rendered LaTeX equations for any added or modified verified math kernel.
- **Proof Check:** Confirms zero skipped proofs and zero functions removed from verification.
- **Floating-Point Math & Unverified Glue:** Lists any floating-point edits inside verified code and any modified Python/C++ glue files.

A physicist audits the rendered LaTeX formula diff, parity test results, and glue diff, then clicks merge.
