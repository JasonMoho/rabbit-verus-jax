# Coding Agent Instructions (`rabbit-verus-jax`)

Follow `.agents/skills/verified-hep-dev/SKILL.md` for all everyday development, verification, optimization, and GitHub PR workflows in `rabbit-verus-jax`, and follow `.agents/skills/verified-hep-port/SKILL.md` when porting a brand-new legacy library from scratch. See `CONTRIBUTING_VERIFIED.md`, `docs/HUMAN_WORKFLOW.md`, and `verikon.toml` for repository-specific gates and configuration.

## Non-Negotiable Rules

1. **Zero proof bypasses inside verified Rust (`verus/src/`):** Never add `assume`, `admit`, `external_body`, or `unsafe` inside `verus!{}`. Keep raw-pointer shims isolated in FFI glue and postcondition-free `f64` intrinsics in `std_primitives.rs`.
2. **Never hand-edit generated files:** Always edit the Verus source and regenerate `rabbit_jax/_verified_kernels.py` and `docs/verification/**` via the repo's build/docs commands.
3. **Never weaken acceptance criteria:** Do not loosen tolerances, raise policy ceilings or `verikon.toml` ratchets, skip tests, or hide missing hardware/inputs behind fallbacks. Fail closed.
4. **Never hardcode volatile counts in docs:** Do not hardcode Verus check counts, C-ABI/PLT symbol counts, kernel counts, or SLOC totals in hand-written markdown. Run `bash verus/build.sh --check` and `PYTHONPATH=tools:. python -m verikon status` for live authoritative counts.
5. **Prove performance claims on dedicated hardware:** Wall-clock speedup claims require a dedicated-hardware One-Factor receipt (`VERIKON_DEDICATED=1 ... bench --mode measured` + `compare`) paired with a passing qualification receipt.
6. **Read Verikon PR review cards directly:** When asked to fix a PR, inspect the sticky `<!-- verikon-review-card -->` PR comment first and use `verikon explain <symbol>` to inspect contracts instead of skimming proof bodies.

## Everyday Commands (Run from Repository Root)

```bash
# 1. Verify all Verus proofs and build / check generated outputs
bash verus/build.sh --check

# 2. Inspect repo health, live counts, or look up a verified symbol / formula
PYTHONPATH=tools:. python -m verikon status
PYTHONPATH=tools:. python -m verikon explain <name> --edit-guide

# 3. Run the complete PR gate loop (Verus, guards (including `--ad-fuzz`), qualification, structural bench, delta, zero-drift docs, PR card)
PYTHONPATH=tools:. python -m verikon check --base main --build

# 4. Run unit tests
pytest tests/ -q

# 5. Regenerate or check zero-drift verification docs under docs/verification/
PYTHONPATH=tools python -m verikon docs --write
PYTHONPATH=tools python -m verikon docs --check

# 6. Audit zero proof bypasses directly
PYTHONPATH=tools python tools/verus_audit.py audit . --json

# 7. Dedicated-hardware One-Factor benchmarking (Lane 2)
VERIKON_DEDICATED=1 PYTHONPATH=tools:. python -m verikon bench rabbit --mode measured --target cpu --profile <name> --receipt /tmp/prof.json
PYTHONPATH=tools:. python -m verikon compare /tmp/base_prof.json /tmp/cand_prof.json --qual-base /tmp/q_base.json --qual-cand /tmp/q_cand.json
```
