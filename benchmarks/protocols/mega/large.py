"""Add a late lock hook to the temporary build of the MegaZK benchmark."""
from pathlib import Path
import sys

src = Path(sys.argv[1]) / "plonky2/plonky2/src"


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unexpected source around {old}")
    return text.replace(old, new)


# Derive the guarded entry point from the native builder, preserving
# preprocessing, finalization and the success check of build_gpu.
path = src / "plonk/circuit_builder.rs"
text = path.read_text()
start = text.index('    #[cfg(feature = "gpu")]\n    pub fn try_build_gpu<')
stop = text.index('    pub fn mock_build<', start)
guarded = text[start:stop]
guarded = replace(guarded, "pub fn try_build_gpu<", "pub fn try_build_gpu_guarded<")
guarded = replace(guarded, "        mut self,", """        mut self,
        before_gpu: impl FnOnce(),""")
guarded = replace(guarded, "        let result = Self::finalize_gpu",
                  "        before_gpu();\n        let result = Self::finalize_gpu")
path.write_text(text[:stop] + guarded + text[stop:])

path = src / "bin/zk_protocols.rs"
text = "mod mega_lock;\n" + path.read_text()
text = replace(text, "    set_device(0)?;", '    if args[1] != "proof" { set_device(0)?; }')
text = replace(text, """    for rep in 0..=reps {
        // The native prover releases""", """    // Each trial rebuilds the circuit. A run interrupted while waiting
    // for the device can restart from its first unmeasured repetition.
    let first: usize = std::env::var("MEGA_RESUME_REP").unwrap_or_else(|_| "0".into()).parse()?;
    assert!(first <= reps);
    if first > 0 {
        eprintln!("MegaZK resuming 2^{k} products from rep {first} with fresh setup");
    }
    for rep in first..=reps {
        // The native prover releases""")
text = replace(text, "        let mut data = builder.build_gpu::<PoseidonGoldilocksConfig>(&targets, [0; 4]);",
               """        // The lock outlives data, even when verification returns an error.
        let mut gate = mega_lock::Trial::new(k, rep);
        let (mut data, success) = builder.try_build_gpu_guarded::<PoseidonGoldilocksConfig>(
            || {
                gate.acquire().expect("failed to acquire GPU_LOCK");
                set_device(0).expect("failed to select GPU");
                let (free, total) = cudart::memory::memory_get_info().unwrap();
                eprintln!("MegaZK CUDA free={} MiB total={} MiB", free >> 20, total >> 20);
            },
            &targets, [0; 4],
        );
        assert!(success, "Failed to build circuit");""")
path.write_text(text)
