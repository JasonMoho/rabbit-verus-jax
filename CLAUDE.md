# Coding Agent Instructions

Follow `AGENTS.md` and `.agents/skills/verified-hep-dev/SKILL.md` for all development, verification, optimization, and GitHub PR workflows in this repository.

Everyday `hepqual` commands:
1. `python -m hepqual status` · `python -m hepqual explain <name>` — inspect repo health or look up a formula
2. `python -m hepqual check --base main --build` — run all PR gates (Verus, guard+AD-fuzz, run, structural bench, delta, docs, 3-row PR card)
3. `python -m hepqual docs --write` — regenerate zero-drift verification docs when specs/formulas/files change
4. `HEPQUAL_DEDICATED=1 python -m hepqual bench <fw> --mode measured ...` + `hepqual compare` — One-Factor hardware speedups
