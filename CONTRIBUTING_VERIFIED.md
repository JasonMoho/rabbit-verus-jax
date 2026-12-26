# Extending & Porting `rabbit-verus-jax` (Guardrailed Playbook)

Physicists do **not** need to hand-write Rust or Verus proofs to extend `rabbit-verus-jax`—or to port a new legacy library. Use the **issue -> agent PR -> `verus-audit` & `hepqual` review** loop below.

- **Maintaining or extending `rabbit-verus-jax`:** follow `AGENTS.md` and `.agents/skills/verified-hep-dev/SKILL.md`.
- **Porting a brand-new legacy library from scratch:** follow `.agents/skills/verified-hep-port/SKILL.md`.

## 1. Describe the change in plain English or LaTeX

Open a GitHub issue using the [Physics Extension template](.github/ISSUE_TEMPLATE/physics_extension.yml):
- State the exact likelihood/NLL formula (LaTeX), systematic morphing hinge, constraint term, or fit/mapping behavior.
- Cite the upstream `rabbit` file/line or paper equation and target parity tolerance on real likelihood fit inputs.

## 2. Implement with a coding agent (or manually in Rust/Verus)

Every change to `rabbit-verus-jax` must satisfy all hard gates (run `bash verus/build.sh --check` and `PYTHONPATH=tools:. python -m hepqual status` for live verification and symbol counts):
1. **Proofs pass with zero bypasses:** No new `admit`, `assume`, `external_body`, or `unsafe` inside verified `verus/src/` (`bash verus/build.sh --check` and `PYTHONPATH=tools python tools/verus_audit.py audit . --json`).
2. **Codegen byte-parity & AD-NaN corner fuzzer pass:** `bash verus/build.sh --check` confirms `rabbit_jax/_verified_kernels.py` matches the verified Verus IR byte-for-byte, and `PYTHONPATH=tools:. python -m hepqual guard --ad-fuzz` confirms zero NaN/Inf values or 1st-order gradients at corner singularities plus `x64` + highest matmul precision.
3. **Qualification & unit tests pass:** `PYTHONPATH=tools:. python -m hepqual run rabbit --tier pr` and `pytest tests/ -q` pass with FP64 likelihood, gradient, Hessian/HVP, and Taylor `R1`/`R2` parity.
4. **Docs stay zero-drift & docstrings stay fresh:** Update `///` summaries whenever a public spec changes and regenerate `docs/verification/` so `PYTHONPATH=tools python -m hepqual docs --check` passes byte-for-byte.

Run all checks locally before opening a PR:

```bash
bash verus/build.sh --check
PYTHONPATH=tools:. python -m hepqual check --base main
pytest tests/ -q
```

## 3. Review the PR without reading raw proofs

GitHub Actions (`.github/workflows/hepqual.yml` and `.github/workflows/verus-audit.yml`) automatically post a **Verification Review Card** on the pull request showing:
- **Public Specs:** Changed functions and any **stale `///` doc comments**.
- **Formula Changes (LaTeX):** Exact before/after rendered LaTeX equations for any added or modified verified math kernel.
- **Proof Check:** Confirms zero skipped proofs (`0` `assume`/`admit`/`external_body`/`unsafe_in_verus`) and zero functions removed from verification.
- **Qualification & Delta:** Profile likelihood FP64 parity, AD-fuzz corner results, structural work budgets, and behavioral delta vs `main`.
- **Floating-Point Math & Unverified Glue:** Lists any floating-point edits inside verified code and any modified Python/JAX fitter glue files.

A physicist audits the parity test results, physics conventions, and glue diff, then clicks merge.
