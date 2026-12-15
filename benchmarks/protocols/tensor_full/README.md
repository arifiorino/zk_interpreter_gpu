# TensorZKP single-proof multiplication adapter

This benchmark proves that three committed length-N tables satisfy
`A[i] * B[i] = C[i]` at every position and that the first product is 32.
It uses the same integer inputs as the other implementations. All three
tables use TensorZKP's degree-eight extension of BabyBear. Scalars for A
and B are in the base field, so each product reduces modulo 2,013,265,921.

## What the release provides

TensorZKP's [proof benchmark](../../../TensorZKP/benchmark/bench_proof.cu#L728-L746)
divides gate and permutation times by 1,024 and 64 respectively and adds an
independent Brakedown commitment timing. It provides no single-proof opening
and verifier for the pointwise multiplication relation. The [tensor-core
kernel](../../../TensorZKP/include/spmm/wgspmm/sumcheck_d3_tensor_test.cuh#L915-L916)
also requires at least 64 batches.

The [gate adapter](gate.cuh) uses the release's unmodified
[CUDA-core degree-three fold and reduction](../../../TensorZKP/include/spmm/wgspmm/sumcheck_d3_blake3.cuh#L69-L196)
at batch size one, along with its BabyBear8 arithmetic, BLAKE3 and Merkle
kernels. The surrounding argument, transcript chaining, first message,
final fold and [CPU verifier](main.cu) are benchmark code. The
[opening adapter](pcs.cuh) supplies Ligero-style row commitments and openings
using rate-1/4 Reed–Solomon encoding with 256 sampled columns per table.
There are no cross-gate copy constraints, permutation check, or hiding
masks. The timing describes this specialized construction. No production
security or zero-knowledge guarantee is made.

## What is checked

The transcript starts with a protocol tag, input length exponent k, column
sample count, public result and the Merkle roots of A, B and C in order.
From this state, derive a point r of k extension-field elements. Absorb the
claimed multilinear extension C(r) **before** drawing a random scalar ρ.
The prover then proves this degree-three sumcheck identity over the Boolean cube.

$$
\sum_{x\in\{0,1\}^k}
\big(\mathrm{eq}(r,x)+\rho\,\mathrm{eq}(0,x)\big)
A(x) B(x)
= C(r) + \rho\cdot 32 .
$$

The equality polynomial selects a random evaluation of the product table.
The second term independently tests the public result at the first index.
The verifier replays the BLAKE3 transcript, checks all k rounds at the
kernel's actual four interpolation points 0, 1, −1 and 2, and computes the
terminal equality factors. Three polynomial openings authenticate A(z)
and B(z) at the sumcheck point z, and C(r) at the first random point.
The verifier has no witness or GPU access. At every size, separate tests
change the public result, a sumcheck message and a Merkle path. A fourth
test recomputes the commitments and proof on a witness with an incorrect
last product. The verifier must reject all four.

## Timing and reproduction

Run from the workspace root on one H100. Build with nvcc 13.2.86, SM 90
and GCC 13.3. Set `NVCC` to override the compiler path. The default path
uses the compiler subset installed by the sumcheck benchmark.

```bash
# If the compiler subset is absent
bash benchmarks/sumcheck/flash/get_cuda.sh
bash benchmarks/protocols/tensor_full/build.sh
# Reproduce the TensorZKP comparison on its own
TRIALS=3 benchmarks/protocols/build/tensor_full/tensor 10 12 14 16 18 20 22
# Additional sensitivity sweeps
bash benchmarks/protocols/tensor_full/run.sh
TRIALS=9 bash benchmarks/protocols/tensor_full/run.sh
```

The [comparison script](../run_proofs.sh) uses one warmup and three measured
proofs per size. It collects the TensorZKP run in `build/final/tensor.csv` and
`build/final/tensor.log` relative to `benchmarks/protocols`. Each sample reports
synchronized host wall time from the three prepared host arrays through
the complete proof object on the host. This includes uploads, encoding,
commitments, Fiat–Shamir draws, sumcheck, openings and proof data downloads.
Input generation, workspace allocation, twiddle preparation, verification,
negative checks and logging are outside timing. The byte count is the sum
of the fixed-width proof fields and excludes allocator and container metadata.

The additional sensitivity samples go to `benchmarks/protocols/build/tensor_full/` as
`proof.csv` and `proof.log` for three trials or `proof9.csv` and
`proof9.log` for nine. The reported domain exponent is k, the dimension
of the sumcheck cube. Each table has 4N encoded elements.

## Larger inputs

The binary accepts explicit exponents, including odd ones, from 10 through
28. To run larger sizes with enough free device memory, pass the exponents
directly, for example `TRIALS=3 benchmarks/protocols/build/tensor_full/tensor 23 24 25`.
It emits measured rows to stdout and diagnostics to stderr. Each size
uses the same warmup, timing and verification procedure as smaller runs.

For k up to 22, both layouts build the entire Merkle tree in one
shared scratch area. For k above 22, the code hashes contiguous chunks of
2²² leaves with the same kernels, retains all column roots in order, then
builds the upper tree. Every chunk contains whole columns. This reduces
temporary storage to 256 MiB and preserves the commitment, transcript,
proof and timing boundaries.

The default **resident** configuration keeps all three original tables,
all three encoded matrices and four separate gate arrays on the GPU. These
large buffers occupy 19N field elements. The **compact** configuration
(`TENSOR_COMPACT=1`) keeps the three original tables and shares one 4N
buffer across commitments, the gate and openings. Each commitment saves
its own upper Merkle tree. The gate then uses four disjoint quarters of
the shared buffer. Each opening re-encodes one original table after the
query positions are known, and reads the authentication paths from the
retained tree. The large buffers occupy 7N field elements.

Both configurations upload three tables and copy three tables within
device memory. Compact mode adds **three Reed–Solomon encodings inside
the timer**. Report compact and resident timings separately. Both modes
use the same CSV schema and protocol identifier. The per-size stderr
line records `mode=resident` or `mode=compact`. Compact sensitivity runs
via `run.sh` append `_compact` to each output stem.

| k | Resident GPU | Compact GPU | Three host input arrays |
|---:|---:|---:|---:|
| 22 | 3,478 MiB | 1,942 MiB | 384 MiB |
| 23 | 5,157 MiB | 2,085 MiB | 768 MiB |
| 24 | 10,027 MiB | 3,883 MiB | 1,536 MiB |
| 25 | 19,786 MiB | 7,498 MiB | 3,072 MiB |
| 26 | 39,254 MiB | 14,678 MiB | 6,144 MiB |
| 27 | 78,228 MiB | 29,076 MiB | 12,288 MiB |
| 28 | 156,076 MiB | 57,772 MiB | 24,576 MiB |

These are computed allocation sizes. Leave room for the CUDA context,
allocation rounding, host proof and verifier workspaces, and other processes.
The program compares the requested device allocations with available memory
before creating the host witness. With the entire 95,830 MiB H100
available, the resident layout fits through k = 27 and compact fits
through k = 28. A signed 32-bit encoded length of 4N sets the indexing
limit at k = 28. No out-of-core execution is used.

Run the cross-configuration test and a compact measurement from the
workspace root. The test generates and verifies one proof per layout in
sequence, releases the first GPU workspace before creating the second and
compares every proof byte on the host. It checks the three roots, C(r),
all sumcheck messages, the two terminal evaluations, the response
polynomials, opened symbols and Merkle paths. It emits no timing rows.

```bash
bin=benchmarks/protocols/build/tensor_full
"$bin/tensor" --check-compact 23 2> "$bin/compare-compact.log"
TENSOR_COMPACT=1 TRIALS=3 "$bin/tensor" 26 > "$bin/compact26.csv" 2> "$bin/compact26.log"
```

## Sensitivity measurements

The first two sweeps are kept separately from the matched comparison.
All 84 measured proofs and 14 warmups verified. Both sweeps rejected the
four negative cases at all seven sizes. At 2²² the median of three trials
was 179.727 ms and the median of nine trials was 118.734 ms. The combined
12-trial median of the sensitivity samples was 119.252 ms. All measured samples are retained, including
the slower first sweep on this shared H100. The output held 9,833,408 bytes.

The current harness also records start and end times in microseconds since
the Unix epoch in the corresponding `.windows` file. The first sweep ran
before this logging was added. Its log covered approximately 01:04:48–53 UTC
on December 12. The second sweep recorded each interval from 01:05:18 to
01:05:26 UTC that day. Both sweeps used the same monotonic duration timer.

## Independent commitment checks

The [opening test](pcs_test.cu) uses pseudorandom inputs and points with
all eight extension coefficients populated at 2¹⁰, 2¹⁶ and 2²². It commits
a second, unrelated matrix using shared tree scratch, then opens the
original matrix. It checks the claimed value against an independent CPU
fold of all inputs and verifies the authenticated openings. The verifier
must reject changes to each of the claimed value, either response
polynomial, one queried symbol and one Merkle sibling. All five mutations
were rejected at every test size.

Run the following commands from the workspace root.

```bash
bash benchmarks/protocols/tensor_full/test_pcs.sh
benchmarks/protocols/build/tensor_full/pcs_test > benchmarks/protocols/build/tensor_full/pcs_test_shared.log
```
