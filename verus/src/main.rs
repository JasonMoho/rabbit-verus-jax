pub mod ir;
pub mod proofs;
pub mod kernels;
pub mod dispatch;
pub mod vram_budget;
pub mod sparse_partition;

#[verifier::external]
pub mod emit_jax;

#[verifier::external]
fn run_verified_runtime_checks() {
    use dispatch::*;
    use sparse_partition::*;
    use vram_budget::*;

    // Verify compiled Verus dispatch state machine on critical production combinations
    let req_fail_gi = FitDispatchRequest {
        cov_mode: CovMode::Fisher,
        debias_mode: DebiasMode::KFold,
        debias_cov_mode: DebiasCovMode::Sandwich,
        has_folds: true,
        has_mcstat_m: false,
        want_global_impacts: true,
        global_impacts_ok: false,
        has_external_postfit: true,
        external_has_cov: false,
        no_fit: true,
        prefit_only: false,
        no_hessian: false,
        no_edm: false,
        is_asimov: false,
    };
    let plan = build_fit_dispatch_plan(req_fail_gi);
    assert_eq!(plan.effective_cov_mode, CovMode::Fisher);
    assert!(plan.use_kfold_objective);
    assert!(plan.use_sandwich_cov);
    assert!(!plan.run_minimize);
    assert_eq!(plan.restore_snapshot, SnapshotRestoreMode::ParamsOnlyRecomputeCov);
    assert!(plan.recompute_cov);
    assert_eq!(plan.global_impacts_outcome, GlobalImpactsOutcome::HardError);
    assert!(plan.abort_on_global_impacts_failure);

    // Verify compiled Verus VRAM budget calculators on CMS W-mass 18,432 x 8,456 scale
    let fold_c = choose_fold_chunk_size(18432, 6 * 6536 * 8, 512 * 1024 * 1024, 1024);
    assert!(fold_c >= 1 && fold_c <= 1024 && fold_c * (6 * 6536 * 8) <= 512 * 1024 * 1024);
    let hvp_b = choose_hessian_batch_size(8456, 256 * 1024 * 1024, 2 * 1024 * 1024 * 1024, 128);
    assert_eq!(hvp_b, 8);
    let gi_c = choose_global_impacts_chunk_size(100, 16 * 1024 * 1024, 256 * 1024 * 1024, 32);
    assert_eq!(gi_c, 16);

    // Verify compiled Verus sparse column tri-partition & Cholesky inversion dispatch
    let (d_cols, s_cols, z_cnt) = partition_columns(&vec![0, 50, 1000, 10, 0, 900], 1000, 1, 4);
    assert_eq!(d_cols, vec![2, 5]);
    assert_eq!(s_cols, vec![1, 3]);
    assert_eq!(z_cnt, 2);
    assert!(should_use_hybrid_logk(5_783_000_000, 799_000_000, 2_000_000, 3, 4));
    assert!(!should_use_hybrid_logk(1_000_000, 500_000, 2_000_000, 3, 4));
    assert_eq!(select_cov_inversion(true, true, true), CovInversionMethod::Cholesky);
    assert_eq!(select_cov_inversion(true, false, true), CovInversionMethod::LuFallback);
    assert_eq!(select_cov_inversion(true, false, false), CovInversionMethod::PinvFallback);
}

#[verifier::external]
fn main() {
    run_verified_runtime_checks();
    let args: Vec<String> = std::env::args().collect();
    let verified_kernels = kernels::build_all_verified_kernels();
    let generated = emit_jax::emit_module(&verified_kernels);
    let generated_dispatch = emit_jax::emit_dispatch_module();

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
    } else if args.len() == 3 && args[1] == "--out-dispatch" {
        std::fs::write(&args[2], &generated_dispatch)
            .expect("failed to write generated dispatch/VRAM module");
        eprintln!(
            "[verus_jax] Wrote Verus-verified dispatch & VRAM budget module ({} bytes) -> {}",
            generated_dispatch.len(),
            args[2]
        );
    } else if args.len() == 3 && args[1] == "--check-dispatch" {
        let existing = std::fs::read_to_string(&args[2])
            .expect("failed to read existing generated dispatch/VRAM module");
        if existing != generated_dispatch {
            eprintln!(
                "[verus_jax] ERROR: {} differs from Verus-verified dispatch output! Regenerate with build.sh.",
                args[2]
            );
            std::process::exit(1);
        }
        eprintln!(
            "[verus_jax] OK: {} matches Verus-verified dispatch/VRAM output byte-for-byte.",
            args[2]
        );
    } else {
        print!("{}", generated);
    }
}
