"""Move independent CPU setup into parallel workers in a disposable large_sync tree."""
from pathlib import Path
import sys
from textwrap import indent


src = Path(sys.argv[1]) / "plonky2/plonky2/src"
builder = src / "plonk/circuit_builder.rs"
program = src / "bin/zk_protocols.rs"
library = builder.read_text()
driver = program.read_text()
if "prepare_benchmark_gpu" in library or "prepare_benchmark_gpu" in driver:
    raise ValueError("Expected a fresh synchronized benchmark tree")

# Keep the native CPU prefix intact. The returned closure owns its own circuit
# artifacts and targets, and is invoked once on the main CUDA thread.
start = library.index('    #[cfg(feature = "gpu")]\n    pub fn try_build_gpu_guarded<')
end = library.index('    pub fn mock_build<', start)
prefix = library[start:end]
prefix = prefix[:prefix.index("        before_gpu();")]
prefix = prefix.replace("try_build_gpu_guarded", "prepare_benchmark_gpu")
prefix = prefix.replace("        before_gpu: impl FnOnce(),\n", "")
prefix = prefix.replace("witness_input_targets: &[Target]", "witness_input_targets: Vec<Target>")
prefix = prefix.replace("-> (GpuCircuitData<F, C, D>, bool) {",
                        "-> impl FnOnce() -> (GpuCircuitData<F, C, D>, bool) + Send {")
prefix += """        move || Self::finalize_gpu::<C>(artifacts, &witness_input_targets, num_ldes)
    }

"""

first = driver.index("    for rep in first..=reps {")
work = driver.index("        let config =", first)
gate = driver.index("        // The lock outlives", work)
after = driver.index("        let domain = data.common.degree_bits();", gate)
setup = """    let setup_start = Instant::now();
    let mut workers = Vec::new();
    for _ in first..=reps {
        workers.push(std::thread::Builder::new().stack_size(16 << 20).spawn(move || {
""" + indent(driver[work:gate], "    ") + """            builder.prepare_benchmark_gpu::<PoseidonGoldilocksConfig>(targets, [0; 4])
        })?);
    }
    let prepared: Vec<_> = workers.into_iter().map(|w| w.join().expect("setup failed")).collect();
    eprintln!("MegaZK parallel CPU setup k={k} circuits={} seconds={:.3}",
              prepared.len(), setup_start.elapsed().as_secs_f64());
    let mut digest = None;
    for (rep, finalize) in (first..=reps).zip(prepared) {
        let mut gate = mega_lock::Trial::new(k, rep);
        gate.acquire().expect("failed to acquire GPU_LOCK");
        set_device(0).expect("failed to select GPU");
        let (mut data, success) = finalize();
        assert!(success, "Failed to build circuit");
        let current = data.verifier_only.circuit_digest;
        assert_eq!(*digest.get_or_insert(current), current);
"""
builder.write_text(library[:start] + prefix + library[start:])
program.write_text(driver[:first] + setup + driver[after:])
