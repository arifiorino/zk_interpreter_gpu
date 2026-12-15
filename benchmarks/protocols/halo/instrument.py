"""Insert benchmark-only timing hooks into private copies of pinned Halo2 sources."""
from pathlib import Path
import shutil
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
scratch = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
assert mode in {"gpu", "cpu"}
dst = scratch / mode
source = root / ("halo2-gpu" if mode == "gpu" else "halo2")
crate = dst / "halo2_proofs"
shutil.copytree(source / "halo2_proofs", crate, dirs_exist_ok=True)


def patch(path, anchor, insertion):
    s = path.read_text()
    assert s.count(anchor) == 1, (path, anchor)
    path.write_text(s.replace(anchor, insertion + anchor))


if mode == "gpu":
    # Skip the unrelated OpenVM applications in the workspace.
    (dst / "Cargo.toml").write_text((source / "Cargo.toml").read_text().replace(
        '"halo2_proofs", "benchmarks"', '"halo2_proofs"'))
    shutil.copyfile(source / "Cargo.lock", dst / "Cargo.lock")
src = crate / "src"
(src / "bin").mkdir(exist_ok=True)
shutil.copyfile(here / "multiply.rs", src / "bin" / "multiply.rs")
if mode == "cpu":
    shutil.copyfile(here / "primitives.rs", src / "bin" / "primitives.rs")
shutil.copyfile(here / "bench_timer.rs", src / "bench_timer.rs")
with (src / "lib.rs").open("a") as f:
    f.write("\n#[doc(hidden)]\npub mod bench_timer;\n")
manifest = crate / "Cargo.toml"
manifest.write_text(manifest.read_text().replace("[features]\n", "[features]\nbench-gpu = []\n"))
# The GPU prover builds the constraint numerator in evaluate_h_device.
# The CPU prover starts after the advice and fixed cosets have been built.
vanishing = src / "plonk" / "vanishing" / "prover.rs"
if mode == "gpu":
    patch(src / "plonk" / "prover.rs", "let h_poly = {", "crate::bench_timer::start();\n        ")
else:
    patch(vanishing, "let h_poly = poly::Ast::distribute_powers", "crate::bench_timer::start();\n        ")
patch(vanishing, "let h_blinds: Vec<_>", "crate::bench_timer::stop();\n        ")

if mode == "cpu":
    # Only the untimed group inverse FFT in Params::new. The stock recursive
    # implementation parallelizes its children but serializes the final N/2
    # scalar multiplications. Distribute each large merge over the setup pool.
    arith = src / "arithmetic.rs"
    original = arith.read_text()
    section = original[original.index("pub fn best_fft"):original.index("/// This evaluates a provided polynomial")]
    section = section.replace("best_fft", "setup_fft").replace(
        "recursive_butterfly_arithmetic", "setup_butterfly")
    anchor = "left.iter_mut()\n            .zip(right.iter_mut())\n            .enumerate()"
    assert section.count(anchor) == 1
    section = section.replace(anchor, """use rayon::prelude::*;
        left.par_iter_mut()
            .zip(right.par_iter_mut())
            .enumerate()
            .with_min_len(512)""")
    arith.write_text(original + "\n/// Setup-only parallel FFT.\n" + section)
    params = src / "poly" / "commitment.rs"
    fft = "best_fft(&mut g_lagrange_projective, alpha_inv, k);"
    assert params.read_text().count(fft) == 1
    params.write_text(params.read_text().replace(fft, """
        if std::env::var_os("HALO_SETUP_THREADS").is_some() && k >= 22 {
            crate::arithmetic::setup_fft(&mut g_lagrange_projective, alpha_inv, k);
        } else {
            """ + fft + """
            if std::env::var_os("HALO_CHECK_SETUP").is_some() {
                let mut crosscheck = g.iter().map(|p| p.to_curve()).collect::<Vec<_>>();
                crate::arithmetic::setup_fft(&mut crosscheck, alpha_inv, k);
                assert!(crosscheck == g_lagrange_projective);
                eprintln!("Halo2 setup group FFT cross-check passed");
            }
        }"""))
