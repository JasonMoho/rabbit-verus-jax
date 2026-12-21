[← Back to Verification Summary](../README.md) · [Maintainer Internals](../internals.md)

# Main

*Source:* `verus/src/main.rs`

**Status:** `87 / 127` Rust lines verified (68.5%) · `1` public function(s) · `0` skipped proofs.

| Function | What It Does | Guarantee |
| :--- | :--- | :--- |
| [`run_verified_runtime_checks`](#run_verified_runtime_checks) | Runtime self-checks executed on every invocation. | Proved spec |

### `run_verified_runtime_checks`
Formally verified runtime self-checks executed on every invocation. Verus statically proves `ok == true`!

- **Guarantee:** Proved spec · **Source:** `verus/src/main.rs:L16` · **Called from:** `crate root (`verus/src/main.rs`)`
- **Tested by:** *covered by downstream integration tests (no direct unit test match)*

<details><summary>View Rust/Verus specification</summary>

```rust
pub fn run_verified_runtime_checks() -> (ok: bool)
    ensures
        ok == true,
```
</details>
