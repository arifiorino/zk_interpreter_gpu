# MegaZK benchmark

From the workspace root on the allocated H100, run the following commands.

```sh
bash benchmarks/protocols/mega/build.sh
bash benchmarks/protocols/mega/run.sh
```

The build uses a temporary archive of MegaZK commit `9729ad3a`, Rust nightly
2023-11-28, libclang 16.0.6, GCC 13.3, CMake 3.31 and CUDA 12.8 with SM 90.
It needs rustup and pip or existing toolchains. Override `CUDA_HOME`,
`RUSTUP_HOME`, `CARGO_HOME` and `LIBCLANG_PATH` to use local installations.
The script prints the temporary directory where the source and build files
remain available for inspection. Output logs and sample CSV files are under
`benchmarks/protocols/build/mega/`.

## Proof generation

Each multiplication has distinct witness targets. Plonky2 packs up to
20 multiplications per row using 80 routed wires. The
benchmark checks the row count before adding any padding. The CUDA bit
reversal kernel uses 32 by 32 tiles, so the three smallest circuits are
padded to a domain of 1,024 rows. The CSV records the actual domain.

The standard recursion configuration uses the Goldilocks field, Poseidon
and FRI with zero-knowledge masking disabled. One product, `C[0] = 32`, is
public and checked against the expected value. The GPU proof for an
empty public input vector failed verification during development.
The other products are constrained internally. No input vectors are
bound to an external commitment.

The native prover releases buffers after witness replay. The benchmark
builds a fresh circuit and CUDA graph before each timed `prove` call.
The measured interval covers witness generation through the returned
proof object, including GPU synchronization. The native CPU verifier
checks each proof outside the interval. The `quotient` timer starts
after challenge sampling and covers constraint evaluation through
inverse NTT and coset correction. It ends before the quotient commitment.
This stage is part of the proof time.

The disposable build also fixes an intermittent invalid proof-of-work
witness. [instrument.py](instrument.py) initializes the success flag, adds
a block barrier after the shared Poseidon state is written, and lets one
successful thread claim the witness with an atomic compare-and-swap.
The 16-bit proof-of-work setting and verifier remain unchanged.

## Coordinating longer runs

The optional large builds write separate executables and leave `mega`
in place. For a warmup and three trials at 2²³ products, run

```sh
bash benchmarks/protocols/mega/build.sh large_sync
export GPU_LOCK=/tmp/zk-protocols-h100-${SLURM_JOB_ID:-local}.lock
benchmarks/protocols/build/mega/mega_large_sync proof 3 23
```

In proof mode, [large.py](large.py) adds a hook immediately after CPU
preprocessing and before GPU finalization of the circuit. Each trial,
including the warmup, takes an exclusive advisory lock on `GPU_LOCK`
before selecting CUDA device 0. [The guard](mega_lock.rs) holds that
lock until the circuit data drops after verification, including a failed
verification. Stderr records the trial number, Unix time in seconds for
waiting, acquisition and release, and available GPU memory. The timer
excludes lock waits and setup. The lock is optional. Use the same file
as competing jobs and avoid acquiring it twice in a wrapper. Filter
stdout for lines beginning with `mega,` to extract measurements.

Each repetition constructs a fresh circuit and GPU graph. For a run
interrupted while waiting for the device, the large binary supports
`MEGA_RESUME_REP` to restart at the first repetition that has no GPU
acquisition, time or verification. For example, the 2²⁵ run completed
the warmup and repetitions 1 and 2 before the process stopped. We ran
`MEGA_RESUME_REP=3 mega_large_sync proof 3 25` with the original lock and
eight Rayon threads, retaining the existing logs. The restart binary was
rebuilt from the same temporary source with the loop-start option added.
For a new sweep leave the variable unset to start at the warmup.
The collector checks that all requested measurements and verifications
are present exactly once and their GPU intervals are disjoint.

Two intermediate builds reproduce the original diagnostics. Running
`build.sh large` creates `mega_large` with the lock hook alone.
`build.sh large_zero` creates `mega_large_zero` with the same interface.
[zero.py](zero.py) initializes
the quotient accumulator before the first gate adds its contribution.
The CUDA kernels in
[quotient_partial.cu](../../../MegaZK/era-boojum-cuda/native/quotient_partial.cu)
read the previous accumulator value. The original allocation uses
`cudaMalloc`, which does not guarantee zeroed memory. The clear covers
only the quotient segment and is included in both proof and quotient
timings. Both variants use the original verifier. In the initial 2²³
diagnostic, the verifier rejected the quotient identity both with and
without this clear. That attempt produced no accepted proof timing.

The 2²³ diagnostic found that the CPU and GPU derived different
Fiat–Shamir challenges as soon as they absorbed the wire commitment.
The GPU witness matched all input and product values, both permutation
products closed at one, and the standalone NTTs matched CPU references
in both directions for the circuit and quotient domains.
The native `get_proof_caps` launches GPU kernels that write Merkle caps
to pinned host memory and immediately reads that memory on the CPU.
`bash benchmarks/protocols/mega/build.sh large_sync` builds a separate
`mega_large_sync` binary with [sync.py](sync.py), which waits for the
copies on their CUDA stream before the CPU assembles the proof.
The wait and the accumulator clear both count towards proof time.
The 2²³ proof then passed the unchanged CPU verifier.

In this circuit, exponents k = 23 through 26 correspond to domains
of size 2^(k−4). The extended quotient transform uses eight times as
many points. At k = 26 this reaches the native
[2²⁵ root table limit](../../../MegaZK/era-boojum-cuda/src/context.rs).
At k = 23 device usage increased by about 3 GiB in the initial attempt,
based on shared-GPU telemetry. Allow roughly 4, 7, 13 and 25 GiB
respectively for these sizes. These amounts are planning estimates.

## Parallel CPU preparation

The [interleaved proof runner](../interleave.py) uses the following build.

```bash
bash benchmarks/protocols/mega/build.sh large_parallel
```

[parallel.py](parallel.py) applies after the synchronization fixes. Four
CPU workers each construct and preprocess a fresh circuit. They return
four separate sets of artifacts to the main thread. All workers finish
before the main thread finalizes any circuit on the GPU. The main thread
checks matching circuit digests, then proves and verifies one circuit at
a time. The original proof timer still spans the synchronized prover call.
Only CPU setup is parallelized. This approach needs more host memory than
the serial build.

## Arithmetic

Each primitive has one warmup and five measured trials. The standalone
`bare_quotient` computes coefficients of (AB − C)/(Xⁿ − 1) from three
evaluation vectors using seven length-n transforms. The coset factors are
precomputed. A CPU polynomial product checks all coefficients of the
quotient. The CPU also checks all outputs of pointwise multiplication and
the forward NTT. The `ntt_host` timing includes both table transfers.
The other arithmetic timings use inputs and outputs on the GPU.
MegaZK commits using hashes and FRI, so there is no curve MSM in this path.
