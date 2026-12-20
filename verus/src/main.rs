pub mod ir;
pub mod proofs;
pub mod kernels;
pub mod dispatch;
pub mod vram_budget;
pub mod sparse_partition;
pub mod preprocess;
pub mod emit_jax;

use vstd::prelude::*;

verus! {

/// Formally verified runtime self-checks executed on every invocation.
/// Verus statically proves `ok == true`!
pub fn run_verified_runtime_checks() -> (ok: bool)
    ensures
        ok == true,
{
    use dispatch::*;
    use preprocess::*;
    use sparse_partition::*;
    use vram_budget::*;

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
    let ok1 = matches!(plan.effective_cov_mode, CovMode::Fisher)
        && plan.use_kfold_objective
        && plan.use_sandwich_cov
        && !plan.run_minimize
        && matches!(plan.restore_snapshot, SnapshotRestoreMode::ParamsOnlyRecomputeCov)
        && plan.recompute_cov
        && matches!(plan.global_impacts_outcome, GlobalImpactsOutcome::HardError)
        && plan.abort_on_global_impacts_failure;

    let bpi: u64 = 6 * 6536 * 8;
    let bud: u64 = 512 * 1024 * 1024;
    let fold_c = choose_fold_chunk_size(18432, bpi, bud, 1024);
    let ok2 = fold_c >= 1 && fold_c <= 1024 && fold_c * bpi <= bud;

    let hvp_bpi: u64 = 256 * 1024 * 1024;
    let hvp_bud: u64 = 2 * 1024 * 1024 * 1024;
    let hvp_b = choose_hessian_batch_size(8456, hvp_bpi, hvp_bud, 128);
    let gi_bpi: u64 = 16 * 1024 * 1024;
    let gi_bud: u64 = 256 * 1024 * 1024;
    let gi_c = choose_global_impacts_chunk_size(100, gi_bpi, gi_bud, 32);
    proof {
        assert(hvp_b == 8) by (nonlinear_arith)
            requires
                1 <= hvp_b <= 128,
                (hvp_b as int) * (hvp_bpi as int) <= (hvp_bud as int),
                (hvp_b < 128) ==> ((hvp_b as int + 1) * (hvp_bpi as int) > (hvp_bud as int)),
                hvp_bpi == 256 * 1024 * 1024,
                hvp_bud == 2 * 1024 * 1024 * 1024;
        assert(gi_c == 16) by (nonlinear_arith)
            requires
                1 <= gi_c <= 32,
                (gi_c as int) * (gi_bpi as int) <= (gi_bud as int),
                (gi_c < 32) ==> ((gi_c as int + 1) * (gi_bpi as int) > (gi_bud as int)),
                gi_bpi == 16 * 1024 * 1024,
                gi_bud == 256 * 1024 * 1024;
    }
    let ok3 = hvp_b == 8 && gi_c == 16;

    let nnz: Vec<u64> = vec![0, 50, 1000, 10, 0, 900];
    let (d_cols, s_cols, z_cnt) = partition_columns(&nnz, 1000, 1, 4);
    let ok4 = d_cols.len() + s_cols.len() + z_cnt == 6
        && matches!(classify_column(0, 1000, 1, 4), ColKind::Zero)
        && matches!(classify_column(50, 1000, 1, 4), ColKind::Sparse)
        && matches!(classify_column(1000, 1000, 1, 4), ColKind::Dense)
        && matches!(classify_column(900, 1000, 1, 4), ColKind::Dense);
    let ok5 = should_use_hybrid_logk(5_783_000_000, 799_000_000, 2_000_000, 3, 4)
        && !should_use_hybrid_logk(1_000_000, 500_000, 2_000_000, 3, 4);
    let ok6 = matches!(select_cov_inversion(true, true, true), CovInversionMethod::Cholesky)
        && matches!(select_cov_inversion(true, false, true), CovInversionMethod::LuFallback)
        && matches!(select_cov_inversion(true, false, false), CovInversionMethod::PinvFallback);
    let ok7 = validate_hdf5_layout(18432, 18432, 6, 6536, 0, 1, 18432, 6, true, true, 2, 18432) == 0u32
        && validate_hdf5_layout(0, 10, 2, 1, 0, 1, 10, 2, true, false, 0, 0) != 0u32;

    proof {
        assert(ok1);
        assert(ok2);
        assert(ok3);
        assert(ok4);
        assert(ok5);
        assert(ok6);
        assert(ok7);
    }
    ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7
}

} // verus!

#[verifier::external]
fn main() {
    assert!(run_verified_runtime_checks());
    let args: Vec<String> = std::env::args().collect();
    let verified_kernels = kernels::build_all_verified_kernels();
    let generated = emit_jax::emit_module(&verified_kernels);
    let generated_dispatch = emit_jax::emit_dispatch_module();

    if args.len() == 3 && args[1] == "--out" {
        std::fs::write(&args[2], &generated).expect("failed to write generated JAX kernels");
        eprintln!("[verus_jax] Wrote {} Verus-verified JAX kernels ({} bytes) -> {}", verified_kernels.len(), generated.len(), args[2]);
    } else if args.len() == 3 && args[1] == "--check" {
        let existing = std::fs::read(&args[2]).expect("failed to read existing generated JAX kernels file");
        if existing != generated {
            eprintln!("[verus_jax] ERROR: {} differs from Verus-verified IR output!", args[2]);
            std::process::exit(1);
        }
        eprintln!("[verus_jax] OK: {} matches Verus-verified IR output byte-for-byte ({} kernels).", args[2], verified_kernels.len());
    } else if args.len() == 3 && args[1] == "--out-dispatch" {
        std::fs::write(&args[2], &generated_dispatch).expect("failed to write generated dispatch/VRAM module");
        eprintln!("[verus_jax] Wrote Verus-verified dispatch & VRAM budget module ({} bytes) -> {}", generated_dispatch.len(), args[2]);
    } else if args.len() == 3 && args[1] == "--check-dispatch" {
        let existing = std::fs::read(&args[2]).expect("failed to read existing generated dispatch/VRAM module");
        if existing != generated_dispatch {
            eprintln!("[verus_jax] ERROR: {} differs from Verus-verified dispatch output!", args[2]);
            std::process::exit(1);
        }
        eprintln!("[verus_jax] OK: {} matches Verus-verified dispatch/VRAM output byte-for-byte.", args[2]);
    } else {
        print!("{}", String::from_utf8(generated).expect("valid utf8"));
    }
}
