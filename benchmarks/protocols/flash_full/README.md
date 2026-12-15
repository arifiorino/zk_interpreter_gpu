# FlashProve pointwise multiplication proofs

The [comparison report](../README.md) covers the coordinated sweep. The
earlier 12 trials per length on a shared H100 are **sensitivity data**. In
that sample the 2²² GPU sumcheck variant produced a complete proof in a
median of **83.37 ms** with a median size of **473,016 bytes**. The private
example with CPU sumcheck had a median of **5,410.86 ms** at that length.
At 2¹⁸ the GPU sumcheck trials spanned 18.92 to 352.95 ms.

The [native product example](../../../FlashProve/blocks/toy/product.h) proves
a[i] × b[i] = c[i] at every index. It commits to three witness rows and masks,
samples a challenge, runs an equality-weighted masked sumcheck, then proves the
remaining linear claims with the proximity protocol and Merkle openings. The
[GPU engine](../../../FlashProve/prover/engine/engine_gpu.cuh) handles encoding,
commitment trees, folding, evaluations and openings. This is the library's
pointwise product protocol, independent of any model inference run.

Two paths use identical synthetic witness tables. For i starting at zero,
a[i] = 1 + (17i + 3) mod 65521 and b[i] = 1 + (31i + 7) mod 65521.
The input and output rows use Goldilocks. Challenges use its cubic extension.

* **flash** binds C[0] = 32 in the first transcript query and adds its
  evaluation at the all-zero point as a fourth linear claim against the same
  oracle. [adapt.py](adapt.py) makes these changes to a disposable header and
  updates the planner's row count. The native masking and proximity protocols
  and the CPU verifier check the augmented statement. [gpu.cu](gpu.cu)
  specializes the inner product-relation sumcheck for the H100, using the
  library's weights, bind kernels and field arithmetic. Each round computes
  three coefficients of the weighted product residual. Partial sums return to
  the host for final reduction, masking and transcript updates.
* **flash_native** calls the unchanged example's `toy_prove` and `toy_verify`.
  All three witness rows are private. Like the native GPU example it performs
  the inner sumcheck with `SumcheckCpu`, even when using `EngineGpu`. The cost
  of the reference CPU computation grows substantially at large sizes.

Each proof uses the default planning target of 128 and zero proof-of-work
bits. These are library parameter choices, with no independent security claim
for this benchmark. The main row has N products and a first code length of 4N.
The [driver](bench.cpp) specifies the later folding stages, groups and mask
code lengths. The native planner sizes the random tails and query counts. The
in-memory verifier receives the plan derived from those dimensions and
parameters. This avoids the separate example text parser's cap of 2²⁰. The
library rejects plans that fail its checks.

The timer spans witness upload through completed proof bytes, synchronizing the
GPU on both sides. Witness creation, plan sizing, input digest, fresh randomness
seed initialization, engine construction and verification are excluded. The
native `CardStreamCoins` generates masks and salts during proof generation.
Both variants use the engine's lean tree representation, regenerate salts on
opening and keep encoder workspace during a proof. Each proof uses a fresh
engine. No trial amortizes multiple proofs together.

All timed proofs and one warmup per size must pass CPU verification. Every
warmup also tests a corrupted proof. The public variant tests C[0] = 33 and
requires rejection. The comparison mode runs both inner sumchecks with
identical test randomness on the public relation and compares entire proof
byte strings. All seven even exponents from 10 to 22 matched byte for
byte in the initial sweep. Only those untimed comparisons use repeatable
randomness.
Neither variant binds the full tables to verifier-supplied input commitments.

## Sizes and memory

The driver accepts exponents 10 through 28. Both the
[GPU encoder](../../../FlashProve/prover/engine/encode_kernels.cuh) and
[Merkle tree](../../../FlashProve/prover/engine/tree.cuh) require the
first code length 4N to be at most 2³⁰. For code lengths above 2²⁴,
[encoder.py](encoder.py) changes a build copy of the encoder to allocate
temporary space only for rows in the current transform. Three rows are
active in the first commitment, out of 16 possible. Both variants use
this allocation change above 2²² products. Hashing, transforms, row layout,
proof format and verification use the same algorithms at every size.

Estimated GPU memory for the first commitment includes 24N witness bytes,
4N each of transform entries (8 bytes), salts (40 bytes) and lean-tree
digests (about 32.06 bytes), plus 16 or three temporary codewords at
32N bytes per codeword. Further workspace, CUDA overhead, other GPU jobs
and pool fragmentation affect the peak.

| log₂ N | 22 | 23 | 24 | 25 | 26 | 27 | 28 |
|---|---:|---:|---:|---:|---:|---:|---:|
| First commitment (GiB, estimated) | 3.34 | 3.44 | 6.88 | 13.76 | 27.52 | 55.03 | 110.06 |

The standard binary's first commitment at 2²⁸ exceeds 95,830 MiB.
The driver checks a lower bound against available memory before creating
the witness and exits with status 3 if it cannot fit. It also logs peak
CUDA pool usage and reservation for the process. Run one exponent per
process to isolate the memory numbers for that size. The public-output
runs at 2²³ and 2²⁴ used 3,522 and 7,044 MiB of pool memory respectively.
These figures exclude the CUDA context.

### Compact GPU workspace

`bench_compact` is a separate build for larger inputs. The [build adapter](compact.py)
changes disposable copies of four GPU headers. It uses the same prover,
verifier, proof parameters and random stream order. It performs the initial
commitment's last encoder pass in 16 batches, each covering complete
256-leaf tiles. Each batch uses the global tile number for the transform,
mask positions, Merkle tags and digest output. The salt input alone uses
the local tile index in a reusable buffer.

The initial tree still draws 40 bytes for each of 4N leaves. Its draw is
registered once. FlashProve's GPU ChaCha20 generator fills each batch from
the corresponding word offset of that draw. After hashing the leaves, the
same CUDA stream checks every salt word against a second generation at
its original offset before reusing the buffer. The prover regenerates
opening salts from the original draw as usual. It also releases encoder
workspace after commitments and openings. The time includes the batched
launches and all GPU comparisons. The CPU reads the comparison counters
after timing and checks both the draw totals and the streamed word count.

Above 2²² products, the compact initial commitment needs approximately
290.25 bytes per product. The salt buffer drops from 160 to 10 bytes per
product. The main GPU sumcheck allocations then total about 310.25 bytes
per product, including the retained witness (24), transform table (32),
lean Merkle tree (128.25), extension-field maps (108) and weights (18).
The native CPU sumcheck variant omits the GPU maps and weights.

| log₂ N | 23 | 24 | 25 | 26 | 27 | 28 |
|---|---:|---:|---:|---:|---:|---:|
| Compact initial commitment (GiB, estimated) | 2.27 | 4.54 | 9.07 | 18.14 | 36.28 | 72.56 |
| Compact GPU sumcheck (GiB, estimated) | 2.42 | 4.85 | 9.70 | 19.39 | 38.78 | 77.56 |

These are phase estimates. Additional folding and opening workspaces,
pool fragmentation and device overhead can increase peak usage.

In the shared H100 run, the full-buffer and compact paths produced
byte-identical verified proofs with test coins at 2¹⁴, 2²² and 2²³
products. Every GPU salt and tail check passed. At **2²⁶** products
the compact public-output proof reached **20,753 MiB** of CUDA pool
usage (20,800 MiB reserved), or about 324.27 bytes per product. All
seven timed proofs verified with a median of **1,588.57 ms**. The
discarded warmup verified and the verifier rejected both the altered
public output and the damaged proof.

## Reproduce

The measured build used GCC 13.3, nvcc 13.2.86 and the cluster CUDA 12.8
cuBLAS library. Set `FLASH_NVCC` or `CUBLAS_ROOT` for different paths.
From the workspace root on a machine with one visible H100, run

```bash
# If needed, install the pinned compiler into the sumcheck build directory.
bash benchmarks/sumcheck/flash/get_cuda.sh
bash benchmarks/protocols/flash_full/build.sh

# Direct examples. The arguments are the variant, measured count and log₂ N.
benchmarks/protocols/build/flash_full/bench proof 7 24
benchmarks/protocols/build/flash_full/bench native 3 24

# Compact build. The untimed test generates and verifies both full-buffer
# and compact proofs with identical test coins, and checks every proof byte.
bash benchmarks/protocols/flash_full/build.sh compact
benchmarks/protocols/build/flash_full/bench_compact --check-compact 0 14 22 23
benchmarks/protocols/build/flash_full/bench_compact proof 7 26

# Earlier sensitivity runs and bytewise cross-check.
bash benchmarks/protocols/flash_full/run.sh compare
bash benchmarks/protocols/flash_full/run.sh 3
bash benchmarks/protocols/flash_full/run.sh 9
```

The [coordinated runner](../large.py) invokes the same binary for
`flash` and `flash_native`. The comparison writes `crosscheck.log` in
the build directory. The two sensitivity
sweeps each discard a warmup and keep all three or nine samples.
Results go to `benchmarks/protocols/build/flash_full/{proof,native}.csv`
and `{proof9,native9}.csv`. Companion logs contain proof sizes and checks.
The CSV's domain field records the unencoded row length exponent.
