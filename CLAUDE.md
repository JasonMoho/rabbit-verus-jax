# Coding Agent Instructions

Follow `AGENTS.md` and `.agents/skills/verified-hep-dev/SKILL.md` for all development, verification, optimization, and GitHub PR workflows in this repository.

Quick gate loop before pushing:
1. `verus/build.sh --check` (when Verus Rust / IR files changed)
2. `python -m hepqual guard`
3. `python -m hepqual run <framework> --tier pr --target cpu`
4. `python -m hepqual bench <framework> --tier pr --mode structural`
5. `python -m hepqual delta <framework> --base main --head WORKTREE`
6. `python -m hepqual review --base main --head WORKTREE`
