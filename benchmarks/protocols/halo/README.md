# Halo2 multiplication proofs

The [circuit](multiply.rs) uses three advice columns and one fixed column.
It enables `q · (a · b − c) = 0` on exactly `n` rows. The smallest power-of-two
domain that also has room for the protocol's reserved rows has `2n` rows.
The default circuit uses private advice only. With `HALO_PUBLIC=1` a second
fixed column enables `c − instance = 0` on row zero. This exposes just the
first result, 32, matching MegaZK. Neither circuit binds the full tables
to a verifier-supplied digest. Here "private" describes which values are
absent from the public instance. The pinned GPU fork explicitly
[disables zero-knowledge masking](../../../halo2-gpu/halo2_proofs/src/plonk/vanishing/prover.rs#L64-L101)
and uses the constant polynomial 1 in its vanishing argument.

The Axiom GPU fork uses BN254 KZG with SHPLONK. Upstream Zcash Halo2 uses
the Pasta curves and IPA on the CPU. Both use a Blake2b transcript. Comparing
the two includes field and commitment differences. The GPU prover keeps its
[native MSM scheduling](../../../halo2-gpu/halo2_proofs/src/cuda/funcs/multiexp.rs),
which can use the CPU below 16,384 terms. The standalone GPU measurements
in [primitives](../primitives) call CUDA directly even at small sizes.

## Timers and checks

* The proof timer includes transcript creation, `create_proof`, finalizing
  the proof bytes and GPU synchronization. Inputs, parameters, verification
  and proving keys are prepared before timing. Synthesis runs inside the
  prover. Each proof passes the native verifier after timing. The public GPU
  warmup also tests that changing the public result to 33 fails verification.
* The [timing hooks](instrument.py) measure the native quotient stage
  inside that same proof. The GPU clock starts before `evaluate_h_device`.
  The CPU clock starts at the combination of constraint expressions after
  fixed and advice cosets have been prepared. Both stop once the quotient
  coefficient chunks are available, before blinding and committing them.
  The hooks synchronize CUDA at the boundaries. This overhead also falls
  inside the proof timer.
* [CPU primitives](primitives.rs) use upstream `best_multiexp` on Vesta and
  `best_fft` on Pasta Fp. Checks include an independent weighted scalar sum
  times the generator, the sum of transform inputs and a full FFT round trip.
  The isolated multiplication quotient uses seven length-`n` transforms
  with precomputed twists and checks the constant term, degree bound and
  repeatability. The raw elementwise product is checked at every index.
* Each operation discards one warmup. Proofs have three measured repetitions.
  Primitives have five. Each line of stdout contains the implementation,
  operation, log₂ length, log₂ domain size, repetition and milliseconds.

## Reproduce from the workspace root

The build script instruments temporary copies and leaves the original
checkouts intact. It requires Rust nightly (tested with 1.94.0-nightly
f57eac1bf), Git, Python 3 and, for the GPU fork, CUDA 12.8 with SM 90.
The original run used eight Rayon threads on Intel Xeon Platinum 8568Y+.
The GPU fork additionally uses 24 threads for untimed SRS setup.
Use the extended runner below for the larger CPU proof sizes.

```bash
set -euo pipefail
bash benchmarks/protocols/halo/build.sh gpu cpu
cd benchmarks/protocols/build/halo
export RAYON_NUM_THREADS=8
export LD_LIBRARY_PATH="${CUDA_HOME:-/sw/apps/cuda/12.8}/lib64:${LD_LIBRARY_PATH:-}"
unset HALO_PUBLIC
sizes=(10 12 14 16 18 20 22)
./halo_gpu "${sizes[@]}" > gpu.csv 2> gpu.log
HALO_PUBLIC=1 ./halo_gpu "${sizes[@]}" > gpu_public.csv 2> gpu_public.log
./halo_cpu 10 12 14 16 18 > cpu.csv 2> cpu.log
for op in ntt msm mul bare_quotient; do
  ./halo_primitives "$op" "${sizes[@]}" > "$op.csv" 2> "$op.log"
done
```

For concurrent jobs on one host set `HALO_GPU_LOCK` to the path other jobs
use with `flock`. The GPU adapter acquires the lock after CPU SRS generation
and holds it through key generation, proving and verification for each size.

## Extended trial harness

The benchmark accepts `TRIALS` and exponents up to 26. When the H100 has
sufficient space, use `large.py` for the Axiom fork. The GPU runner starts
preparing the SRS before checking free memory and acquiring sole access
among these benchmarks. A separate lock in the prover waits for the runner
before starting GPU key generation.

For the CPU reference, `bash benchmarks/protocols/large_cpu.sh 20 22 23`
uses eight proof threads and 24 threads during parameter generation. For
CPU domains with at least 2²² rows, the disposable build distributes the
individual operations within large butterfly merges of the **setup** group
FFT across the 24 threads. The proof and verification paths use the original
FFT. The following test compares every point of the parallel setup transform
against the upstream transform on 8,192 points before proving.

```bash
RAYON_NUM_THREADS=8 TRIALS=1 HALO_CHECK_SETUP=1 HALO_SETUP_THREADS=24 \
    benchmarks/protocols/build/halo/halo_cpu 12
```

## Compact Halo2-GPU configuration

The optional `halo_gpu_compact` executable builds a separate disposable copy
of the GPU fork. It preserves the circuit, reserved rows, KZG parameters,
CUDA kernels, transcript, SHPLONK opening, native verifier and timer boundaries.
The same `HALO_PUBLIC`, `HALO_GPU_LOCK`, `TRIALS` and positional exponents apply.
CSV identifiers are unchanged. Keep its files separate and use the
`mode=compact` stderr line to identify this configuration.

At input exponent 24 the domain has 2²⁵ rows. Each BN254 scalar polynomial
occupies 1 GiB. The public circuit's standard quotient stage holds about
30 GiB before allocating output and rule scratch. This includes both SRS
bases, [proving key mirrors](../../../halo2-gpu/halo2_proofs/src/plonk.rs#L301-L309),
both forms of the three advice columns and one instance column, the constant
polynomial in the vanishing argument, a lookup buffer and [nine extended-domain
columns](../../../halo2-gpu/halo2_proofs/src/plonk/evaluation.rs#L1132-L1166).
These allocations overlap, so releasing cached allocator pages alone
cannot fit the standard path in 22 GiB.

The [compact build hooks](compact.py) and [quotient path](compact_h.rs) are
restricted to this single-circuit workload. They assert that there are no
lookup or permutation constraints. The public circuit retains the active-row
and first-row fixed columns, three advice columns and public instance.

* After phase 3, release the Lagrange-form advice and instance values.
  Keep all four coefficient vectors. Omit the redundant fixed Lagrange
  mirrors and the three boundary polynomials used only by lookup and
  permutation constraints.
* For each coset, run the original transforms on the six required columns
  and the original [custom gate evaluator](../../../halo2-gpu/halo2_proofs/src/plonk/evaluation.rs#L916-L1044)
  with at most 2²¹ rows per batch. Assemble the result with the original
  device gather. Division by the vanishing polynomial, inverse transform,
  commitments and openings use the existing implementation.
* Use the native [chunked device MSM](../../../halo2-gpu/halo2_proofs/src/cuda/funcs/multiexp.rs#L245-L308)
  with at most 2²³ terms per chunk. Fixed limits keep the chunking stable
  when the memory allocator retains reusable pages across trials.

At exponent 24 the expected peak for the public circuit is about 19.5 GiB
before allocator rounding and CUDA context overhead. This includes 4 GiB of
SRS points, 6 GiB of coefficients, 1 GiB for the vanishing argument, 6 GiB
for the coset, 2 GiB of quotient parts and approximately 0.5 GiB of
[rule scratch](../../../halo2-gpu/halo2_proofs/cuda/src/quotient.cu#L161-L195).

From the workspace root, use the following commands on one H100. Set
`HALO_COMPACT_BUILD_DIR` to reuse a dedicated temporary build directory.
The optional [paired check](compact_check.rs) uses one SRS and identical
RNG seeds to generate a standard proof and a compact proof, verifies both
and compares every output byte. At exponent 16 it scales the limits down
to exercise the same 16 quotient batches per coset and four MSM chunks
as exponent 24. This check needs room for the standard layout and runs
outside timing. All timed proofs use fresh OS randomness.

```bash
bash benchmarks/protocols/halo/build_compact.sh
export RAYON_NUM_THREADS=8 HALO_PUBLIC=1
export LD_LIBRARY_PATH="${CUDA_HOME:-/sw/apps/cuda/12.8}/lib64:${LD_LIBRARY_PATH:-}"
export HALO_GPU_LOCK=${GPU_LOCK:-/tmp/zk-protocols-h100-${SLURM_JOB_ID:-local}.lock}
bin=benchmarks/protocols/build/halo
HALO_CHECK_COMPACT=1 TRIALS=1 "$bin/halo_gpu_compact" 16 > "$bin/compact_check.csv" 2> "$bin/compact_check.log"
TRIALS=3 "$bin/halo_gpu_compact" 24 > "$bin/compact24.csv" 2> "$bin/compact24.log"
```
