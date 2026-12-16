pub mod ir;
pub mod proofs;
pub mod kernels;

#[verifier::external]
pub mod emit_jax;

#[verifier::external]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let verified_kernels = kernels::build_all_verified_kernels();
    let generated = emit_jax::emit_module(&verified_kernels);

    if args.len() == 3 && args[1] == "--out" {
        std::fs::write(&args[2], &generated).expect("failed to write generated JAX kernels");
        eprintln!(
            "[verus_jax] Wrote {} Verus-verified JAX kernels ({} bytes) -> {}",
            verified_kernels.len(),
            generated.len(),
            args[2]
        );
    } else if args.len() == 3 && args[1] == "--check" {
        let existing = std::fs::read_to_string(&args[2])
            .expect("failed to read existing generated JAX kernels file");
        if existing != generated {
            eprintln!(
                "[verus_jax] ERROR: {} differs from Verus-verified IR output! Regenerate with build.sh.",
                args[2]
            );
            std::process::exit(1);
        }
        eprintln!(
            "[verus_jax] OK: {} matches Verus-verified IR output byte-for-byte ({} kernels).",
            args[2],
            verified_kernels.len()
        );
    } else {
        print!("{}", generated);
    }
}
