"""Apply memory-lifetime and batching changes to a private instrumented GPU build."""

from pathlib import Path
import shutil
import sys

here = Path(__file__).resolve().parent
src = Path(sys.argv[1]).resolve() / "gpu" / "halo2_proofs" / "src"
if not (src / "bench_timer.rs").exists():
    raise RuntimeError("run instrument.py on a temporary GPU checkout first")


def replace(path, old, new):
    file = src / path
    text = file.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"expected one occurrence of {old!r} in {file}")
    file.write_text(text.replace(old, new))


# The main driver is single-proof. Worker threads read the mode during each
# proof, and only the untimed equality check ever changes it between proofs.
with (src / "bench_timer.rs").open("a") as f:
    f.write("""
use std::sync::atomic::{AtomicUsize, Ordering};
pub const ROW_LIMIT: usize = 1 << 21;
static ROWS: AtomicUsize = AtomicUsize::new(ROW_LIMIT);
pub fn set_row_limit(rows: usize) {
    ROWS.store(rows, Ordering::SeqCst);
}
pub fn row_limit() -> usize {
    ROWS.load(Ordering::SeqCst)
}
pub(crate) fn compact() -> bool {
    row_limit() != 0
}
""")

# The circuit has no permutation or lookup columns. Keep the actual fixed
# coefficients and both SRS mirrors. The other PK mirrors do no useful work.
replace("plonk.rs", "let _ = self.fixed_polys_device_handle();", """let _ = self.fixed_polys_device_handle();
        if crate::bench_timer::compact() {
            return;
        }""")
prover = "plonk/prover.rs"
replace(prover, "let (instance, advice, challenges, theta) = {", """let compact = crate::bench_timer::compact();
        if compact {
            assert!(pk.cs.lookups.is_empty() && pk.cs.permutation.columns.is_empty());
        }
        let (mut instance, mut advice, challenges, theta) = {""")
replace(prover, "let fixed_values_device = pk.fixed_values_device().ok_or(",
        """let fixed_values_device = if compact {
                            &[][..]
                        } else {
                            pk.fixed_values_device().ok_or(""")
replace(prover, ")?;\n                        let (committed, commitments) = pk.cs.permutation.commit(",
        """    )?
                        };
                        let (committed, commitments) = pk.cs.permutation.commit(""")
replace(prover, "// Random polynomial blinds h(x_3).", """if compact {
            // Last readers of the Lagrange-form values are in phase 3.
            // All subsequent stages use the corresponding coefficient vectors.
            for item in &mut advice { item.advice_values.clear(); }
            for item in &mut instance { item.instance_values.clear(); }
        }

        // Random polynomial blinds h(x_3).""")

evaluation = "plonk/evaluation.rs"
shutil.copyfile(here / "compact_h.rs", src / "plonk" / "compact_h.rs")
replace(evaluation, "// computes the h polynomial", """include!("compact_h.rs");

// computes the h polynomial""")
anchor = "// Evaluator view over the GPU `cs`/`domain` held on the `GpuProvingKey`."
replace(evaluation, anchor, """if crate::bench_timer::compact() {
        assert_eq!(advice_polys.len(), 1);
        assert_eq!(instance_polys.len(), 1);
        assert!(lookups.len() == 1 && lookups[0].is_empty());
        assert!(permutations.len() == 1 && permutations[0].sets.is_empty());
        return compact_h(evaluator, pk, advice_polys[0], instance_polys[0], challenges, y);
    }
    """ + anchor)

# The default allocation manager retains unused GPU pages. cudaMemGetInfo
# cannot see reusable pages, so use fixed limits for the compact path.
anchor = 'log::debug!("gpu_batch_size: {} (device-columns)", batch_size);'
replace(evaluation, anchor, """let batch_size = if crate::bench_timer::compact() {
        num_quotient.min(crate::bench_timer::row_limit())
    } else {
        batch_size
    };
    assert!(batch_size > 0, "insufficient GPU memory for any quotient rows");
    """ + anchor)
replace("cuda/funcs/multiexp.rs",
        """let max_len = unsafe { _halo2_msm_max_length(query_device_free_bytes_for_chunking() as u64) };
    multiexp_gpu_device_scalars_device_bases_chunked(coeffs, bases, max_len)""",
        """let max_len = if crate::bench_timer::compact() {
        4 * crate::bench_timer::row_limit()
    } else {
        unsafe { _halo2_msm_max_length(query_device_free_bytes_for_chunking() as u64) }
    };
    multiexp_gpu_device_scalars_device_bases_chunked(coeffs, bases, max_len)""")

driver = "bin/multiply.rs"
shutil.copyfile(here / "compact_check.rs", src / "compact_check.rs")
replace(driver, "let domain = k + 1;", """eprintln!("{backend} k={k} mode=compact rows={} msm_limit={}",
            halo::bench_timer::ROW_LIMIT, 4 * halo::bench_timer::ROW_LIMIT);
        let domain = k + 1;""")
replace(driver, 'eprintln!("{backend} k={k} rep={rep} verified',
        'include!("../compact_check.rs");\n            eprintln!("{backend} k={k} rep={rep} verified')
