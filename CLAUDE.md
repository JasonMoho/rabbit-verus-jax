# Coding Agent Instructions (`rabbit-verus-jax`)

Follow `AGENTS.md`, `CONTRIBUTING_VERIFIED.md`, and our repo skills for all work in `rabbit-verus-jax`:
- **Extending, fixing, or optimizing this library:** `.agents/skills/verified-hep-dev/SKILL.md`
- **Porting a brand-new legacy library from scratch:** `.agents/skills/verified-hep-port/SKILL.md`

Quick command reference (run from the repo root; inspect live symbol/check counts via `hepqual status` rather than hardcoded numbers):
1. `bash verus/build.sh --check` — verify all Verus proofs (`0` `admit`/`assume`/`external_body`/`unsafe_in_verus`) and check `rabbit_jax/_verified_kernels.py` codegen byte-parity
2. `PYTHONPATH=tools:. python -m hepqual status` · `PYTHONPATH=tools:. python -m hepqual explain <name>` — inspect repo health or look up a verified symbol/formula
3. `PYTHONPATH=tools:. python -m hepqual check --base main --build` — run all PR gates (Verus, guards (including `--ad-fuzz`), qualification, structural bench, delta, zero-drift docs, PR card)
4. `PYTHONPATH=tools python -m hepqual docs --write` — regenerate zero-drift verification docs under `docs/verification/` when specs or files change
5. `HEPQUAL_DEDICATED=1 PYTHONPATH=tools:. python -m hepqual bench rabbit --mode measured --target cpu ...` + `hepqual compare` — One-Factor hardware speedups
