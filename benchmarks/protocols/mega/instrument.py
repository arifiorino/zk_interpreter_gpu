"""Instrument a disposable source copy of the pinned MegaZK checkout."""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
gpu = root / "plonky2/plonky2/src/integration"


def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"unexpected source in {path}")
    path.write_text(text.replace(old, new))


# Synchronize immediately after the prover samples the quotient challenges.
replace(gpu / "orchestrator.rs", "        Self::compute_quotient(circuit, workspace, proof_state);",
        """        cudart::device::device_synchronize().unwrap();
        super::QUOTIENT_START.with(|s| s.set(Some(Instant::now())));
        Self::compute_quotient(circuit, workspace, proof_state);""")

# The coefficient recovery lives at the beginning of the commitment routine.
# Stop after its inverse NTT and coset correction, before LDE and hashing.
marker = "    pub(crate) fn commit_quotients("
prefix, suffix = (gpu / "commitments.rs").read_text().split(marker)
stop = '        println!(" intt: {:?}", s.elapsed());'
assert suffix.count(stop) == 1
suffix = suffix.replace(stop, """        cudart::device::device_synchronize().unwrap();
        super::QUOTIENT_START.with(|s| {
            let elapsed = s.take().unwrap().elapsed().as_secs_f64() * 1e3;
            super::QUOTIENT_MS.with(|v| v.set(elapsed));
        });""")
(gpu / "commitments.rs").write_text(prefix + marker + suffix)
with (gpu / "mod.rs").open("a") as file:
    file.write("""
std::thread_local! {
    static QUOTIENT_START: std::cell::Cell<Option<std::time::Instant>> = std::cell::Cell::new(None);
    static QUOTIENT_MS: std::cell::Cell<f64> = std::cell::Cell::new(0.0);
}
pub fn quotient_elapsed_ms() -> f64 {
    QUOTIENT_MS.with(|v| v.replace(0.0))
}
""")

# Suppress vendor stage prints inside the timed forward transform.
ntt = root / "era-boojum-cuda/src/ntt.rs"
source = ntt.read_text()
start = source.index("pub fn batch_ntt_out_of_place(")
end = source.index("pub fn batch_ntt_in_place(", start)
body = source[start:end]
for line in ['println!("  ntt internal: {:?}", s.elapsed());', 'println!("  reverse: {:?}", s.elapsed());']:
    assert body.count(line) == 1
    body = body.replace(line, "")
ntt.write_text(source[:start] + body + source[end:])

# The original PoW kernel reads shared state before lane zero finishes
# writing, then scans global flags without a cross-block barrier. In testing
# the unchanged CPU verifier intermittently rejected its witness. Initialize
# the winner flag and let the first valid candidate atomically claim it.
power = gpu / "fri/pow.rs"
replace(power, "        let mut offset: u32 = 0;", """        let mut offset: u32 = 0;
        cudart::memory::memory_copy(buffers.kernel_buffers_mut().witness_found, &[0u32][..]).unwrap();""")
kernel = root / "era-boojum-cuda/native/challenger.cu"
source = kernel.read_text()
head, body = source.split("void fri_pow_new(")
body, tail = body.split("void hash_pi(")
body = body.replace("}\n#pragma unroll\nfor (unsigned i", "}\n__syncthreads();\n#pragma unroll\nfor (unsigned i")
begin = body.index("        buf[g_id] = current;")
end = body.index("        break;", begin)
body = body[:begin] + "        if (atomicCAS(found, 0U, 1U) == 0U) *witness = current;\n" + body[end:]
body = body[:body.index("if (g_id == 0) {")] + body[body.index('}\n\nextern "C"'):]
assert "__syncthreads();" in body
kernel.write_text(head + "void fri_pow_new(" + body + "void hash_pi(" + tail)
