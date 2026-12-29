# Working in a Verikon Codebase (The Human + Agent Guide)

**Core rule:** You own the **behavior** (formulas, thresholds, tolerances, and final sign-off). Your coding agent owns the **Verus proofs and plumbing**. You should almost never read raw Verus proof bodies.

---

## Who Does What

| Task | Human (You) | Coding Agent | Verikon (Automated Gate) |
| :--- | :--- | :--- | :--- |
| Decide what the code should compute (formulas, cuts, edge cases) | **Owns** | Implements | Checks nothing changed silently |
| Write or repair Verus loop invariants & Rust boilerplate | Never touches | **Owns** | Rejects proof escapes (`assume`, `admit`, `unsafe`) |
| Optimize CPU/GPU performance or refactor internals | Reviews summary card | **Owns** | Certifies outputs stayed bit-exact + no GPU spills/FP32 |
| Approve a PR that changes formulas, thresholds, or policies | **Must sign off** | Explains shift + updates reference | Routes PR to `domain_owner` (`behavior-changed`) |
| Fix a `BLOCKED` CI failure | Pastes prompt from review card | **Owns** | Blocks merge until fixed |

---

## Day-to-Day Workflows (4 Real Scenarios)

### 1. Opening a Verikon Repo for the First Time

Do **not** start by reading `verus/src/*.rs`. Start with two commands:

```bash
verikon status                    # One-screen health check: targets, proof status, line budgets
verikon explain <symbol>          # Plain-English card for any function or constant
```

`verikon explain` hides the proof body and shows only the 5 facts you care about:
- **Status:** `PROVED (Verus)` vs. `UNVERIFIED GLUE` (C/Python wrapper sitting outside proofs)
- **Summary & Signature:** What the function takes and returns
- **Assumes (`requires`):** What callers must guarantee
- **Proves (`ensures`):** What Verus mathematically guarantees
- **Not Proved:** Honest callouts if floating-point rounding, `unsafe` FFI, or a termination waiver sits outside Verus

If the repo has generated verification docs (`docs/verification/<target>/`), read only:
- `README.md` (status + formula catalog)
- `TRUST.md` (what is assumed outside proofs)
- `CUTS.md` (human-readable selection thresholds, if present)

---

### 2. Reviewing a Refactor or Speedup PR From Your Agent (30 Seconds)

When your agent speeds up a kernel or refactors Rust code, you do **not** read the 800-line proof diff. Read the **Verikon PR Review Card** posted automatically on your GitHub PR (no CLI needed). Generated verification docs and FFI glue are auto-collapsed in GitHub's `Files changed` tab via `.gitattributes`.

Read the card top-to-bottom in three checks:

1. **Headline status:**
   - **Green (`Safe refactor`):** Outputs matched bit-for-bit (`0.0` diff), contracts and thresholds did not change, and all checks passed. Standard code review is enough.
   - **Amber (`Needs your review`):** A formula, contract, threshold, or config changed, outputs shifted, or a check was not run. Needs your domain sign-off.
   - **Red (`Blocked`):** Proof shortcut, failed build, GPU/ABI violation, or weakened test/policy. Do not merge.
2. **What to review:**
   - If any function's verified contract (`requires` / `ensures`) changed, the PR card shows a 1-line summary of what that function does and a green `+` / red `-` diff of the exact clause that changed, with a direct link to the file in GitHub's `Files changed` tab. If only proof bodies changed, this section stays quiet.
3. **The 4-Question Table:**
   - **Do the math proofs still hold?** (Verus build, `0` proof shortcuts, `0` termination waivers, custom vs. standard-library axioms)
   - **Did the numerical outputs change?** (Bit-for-bit `0.0` diff vs. measured shift on tests)
   - **Did runtime overhead regress?** (Extra recompiles and kernel calls per step)
   - **What was NOT checked?** (Explicit list of anything skipped, e.g., GPU tests or line coverage — never mistake a skipped check for proof)
4. **Bounce back if needed:**
   - Tell your coding agent *"fix the Verikon PR review card blockers on PR #N"* — `AGENTS.md` instructs coding agents to read the `<!-- verikon-review-card -->` comment directly.

---

### 3. Changing the Science (New Formula, Cut Threshold, or Systematic)

1. **You** describe the change in plain English (or edit the declarative cut JSON / formula spec):
   - *"Change muon pT threshold from 24 GeV to 26 GeV, or add a second-order damping term to `foo_kernel`."*
   - Tip: run `verikon explain <symbol>` first to confirm the exact file and function name.
2. **Your agent** edits the Verus IR / Rust code, updates proofs, regenerates derived code/docs, and runs:
   ```bash
   verikon check
   verikon review --base main --format html --out /tmp/review.html
   ```
3. **Verikon** automatically detects the spec/cut/output change and marks the PR **`Behavior Changed (Needs Sign-Off)`** (it will *never* silently call a science change `Equivalent`).
4. **You** open the review card and verify three things:
   - The **before/after formula** or **boundary witness** matches what you intended.
   - The **measured numerical shift (`delta`)** is the expected size and only affects the expected observables.
   - **Zero proof escapes** and **zero weakened tolerances** were snuck in.
5. **You** approve and merge.

---

### 4. CI Says `BLOCKED` — What To Do

You do not need to debug Z3 or PTX assembly yourself. Read the **Why** bullets on the review card, click **`Copy Prompt`**, and hand it to your agent. The four common causes:

| Blocker | Plain-English Meaning | What Your Agent Must Do |
| :--- | :--- | :--- |
| **Proof escape** | Agent added `assume`, `admit`, `external_body`, `unsafe`, or `sorry` to make a proof pass | Delete the shortcut and finish the real proof |
| **Weakened check** | Agent loosened a tolerance, raised a line-count cap, or removed a check in `verikon.toml` | Revert the policy/tolerance edit (or split into a separately justified PR) |
| **GPU / ABI guard failed** | Compiler emitted accidental `f32`, fast-math, register spills, or a divergent barrier | Fix the kernel or compiler flags until `verikon check` passes |
| **Missing receipts (`--require-evidence`)** | Required test/coverage/delta receipts were not generated for the PR | Run the missing checks and attach receipts in `--evidence-dir` |

---

## Cheat Sheet (5 Commands to Remember)

```bash
verikon status                                              # Am I healthy right now?
verikon explain <symbol>                                    # What does this function assume & prove?
verikon check                                               # Run proofs, GPU/ABI guards & line caps
verikon review --base main --format html --out /tmp/pr.html # Open interactive PR review card
verikon ref check oracle.json candidate.npz                 # Compare outputs against frozen legacy oracle
```
