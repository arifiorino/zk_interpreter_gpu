# Sumcheck proof generation on one H100 NVL

FlashProve and TensorZKP both provide GPU kernels for a degree-2 inner-product sumcheck.
At 4,194,304 entries per table, FlashProve took **0.866 ms** and TensorZKP took
**3.628 ms** with the inputs already on the GPU. Moving the tables from host memory
and returning the proof messages and challenges raised the medians to **23.50 ms**
and **33.53 ms**. These differences include each implementation's field arithmetic
and transcript. They apply to one proof at a time.

![Median latency of a single proof with and without host transfers](../../outputs/sumcheck_h100/latency.png)

## Results

All values are medians in milliseconds. The two resident columns isolate the prover rounds.
The last column is a supplemental measurement of the standalone Blitzar library.

| Entries per table | FlashProve resident | TensorZKP resident | FlashProve with transfers | TensorZKP with transfers | Blitzar with transfers |
|---:|---:|---:|---:|---:|---:|
| 2¹⁰ | 0.220 | 0.490 | 0.255 | 0.528 | 1.613 |
| 2¹¹ | 0.237 | 0.540 | 0.283 | 0.591 | 1.818 |
| 2¹² | 0.257 | 0.594 | 0.298 | 0.639 | 2.062 |
| 2¹³ | 0.276 | 0.646 | 0.330 | 0.707 | 2.470 |
| 2¹⁴ | 0.296 | 0.702 | 0.376 | 0.799 | 3.213 |
| 2¹⁵ | 0.318 | 0.755 | 0.460 | 0.939 | 4.707 |
| 2¹⁶ | 0.339 | 0.814 | 0.578 | 1.127 | 7.485 |
| 2¹⁷ | 0.362 | 0.879 | 0.794 | 1.477 | 13.259 |
| 2¹⁸ | 0.393 | 0.970 | 1.189 | 2.054 | 24.494 |
| 2¹⁹ | 0.434 | 1.152 | 1.955 | 3.199 | 31.884 |
| 2²⁰ | 0.534 | 1.533 | 3.524 | 6.225 | 46.617 |
| 2²¹ | 0.656 | 2.238 | 11.539 | 17.172 | 66.490 |
| 2²² | 0.866 | 3.628 | 23.504 | 33.533 | 106.937 |

[Full precision medians](../../outputs/sumcheck_h100/medians.csv) ·
[Quartiles and range](../../outputs/sumcheck_h100/summary.csv) ·
[All samples](../../outputs/sumcheck_h100/samples.csv) ·
[Verification log](../../outputs/sumcheck_h100/run.log)

The final sweep ran on December 11, 2026 in 13.35 seconds including setup and
verification. The NVIDIA H100 NVL had 95,830 MiB of memory and driver 580.196.11.
Both native adapters used nvcc 13.2.86, GCC 13.3.0, `-O3` and `sm_90`.
Another process held GPU memory. [One-second GPU samples](../../outputs/sumcheck_h100/gpu_activity.csv)
show activity for each benchmark. A dash means the monitor reported no value.
The GPU was shared, so short interference remains possible.

The [cross-check](../../outputs/sumcheck_h100/crosscheck.csv) records two sweeps
with matching compilers and an earlier TensorZKP build using CUDA 12.8.
At 2²², TensorZKP's 12.8 build measured 4.467 ms. Two runs of the 13.2 build
measured 3.635 and 3.628 ms. The table uses the last complete
sweep with both adapters built by the same compiler and no reported competing
activity. All nine trials per size are included.

## Workload and timing

For each k from 10 through 22, generate two multilinear evaluation tables of
length n = 2ᵏ. Prove the claim `sum_i f[i] * g[i]` in k rounds, binding the
most significant index bit first. The same small integers are embedded into
each native field, with indices starting at zero.

```text
f[i] = 1 + ((17*i + 3) % 65521)
g[i] = 1 + ((31*i + 7) % 65521)
```

Run the implementations sequentially. Each size has two warmups followed by
nine timed proofs. The clocks use monotonic host time and CUDA synchronization,
so kernel launch and synchronization costs count. The paired timings for each
native proof cover two intervals.

* **Resident** starts after copying both tables to the GPU and synchronizing.
  It includes all round polynomials, Fiat–Shamir draws and folds, through the
  final two multilinear evaluations on the device.
* **With transfers** starts before those two copies from pageable host memory.
  It ends when the raw messages and evaluation point have returned to host memory.
  At 2²², FlashProve uploads 192 MiB and TensorZKP uploads 256 MiB.

Both timings exclude input generation, initial claim calculation, adapter
allocation, transcript and mask preparation, proof serialization, verification,
commitments, openings and any enclosing circuit or model. These are synthetic
protocol measurements. The benchmark seeds and test masks are for reproducibility.

## What each adapter measures

* [FlashProve](flash/bench.cu), revision `9e2bdd8f`. The build extracts the
  [unaltered CSumcheck definitions](../../FlashProve/prover/head/claims_lib.cuh#L259)
  from the larger model header. It runs one pair with the native masked
  degree-2 rounds, cubic Goldilocks extension and BLAKE2b transcript. The
  host replays every transcript and checks the masked claim. For the last
  trial at every size it independently folds both original tables on the CPU.
* [TensorZKP](tensor/bench.cu), vendored tree `01cc73eb`. The
  [native CUDA-core kernel](../../TensorZKP/include/spmm/wgspmm/sumcheck_d2_blake3.cuh#L83)
  fuses a fold with the following message. The released driver seeds the first
  fold, so the adapter adds the initial polynomial on the original tables,
  derives challenges with the native GPU BLAKE3 routine and adds the final
  fold. It skips empty blocks. The field is the degree-8 extension of BabyBear.
  The CPU checks the actual evaluation points 0, 1 and −1, every challenge and
  both final values. All trials must reproduce the same messages. The
  [tensor-core comparison](../../TensorZKP/include/spmm/wgspmm/sumcheck_d2_tensor_test.cuh#L971)
  requires at least 64 batches, so this single-proof result measures CUDA cores.
* [Blitzar](blitzar/prove.cpp), standalone GPU C API `1.109.0`. The
  [Proof of SQL dependency](../../sxt-proof-of-sql/Cargo.toml#L30) specifies
  Blitzar 4.3.0, whose packaged lockfile resolves this C API version.
  The GPU prover uses Scalar255 and a host SHA-256 challenge callback.
  Its public API allocates workspace and uploads both tables internally, so
  only a transfer-inclusive time is available. It returns the last challenge
  without the final fold. An independent GMP check verifies the initial sum,
  each round, challenges and terminal product on the first warmup. All later
  proofs and points must match it byte for byte.

## Other pinned repositories

| Checkout | Why a native H100 time is unavailable |
|---|---|
| Proof of SQL `f28544df` | [SumcheckProof::create](../../sxt-proof-of-sql/crates/proof-of-sql/src/proof_primitive/sumcheck/proof.rs#L30) calls the [Rust CPU/Rayon round prover](../../sxt-proof-of-sql/crates/proof-of-sql/src/proof_primitive/sumcheck/prover_round.rs#L16). The separate Blitzar measurement cannot be attributed to this path. |
| ICICLE `aacec3f7` | The pinned [2.8.0 tree](../../icicle/wrappers/rust/Cargo.toml#L21) has no sumcheck. An optional 4.0.0 CUDA comparison stopped twice at [license checkout](../../outputs/sumcheck_h100/icicle4.log). No CPU timing was substituted. |
| MegaZK `9729ad3a` | Its [lookup sum check](../../MegaZK/era-boojum/src/cs/implementations/verifier.rs#L1241) compares subsums of openings at zero. It has no corresponding k-round GPU multilinear prover. |
| cuZK `88e3295c` | The Groth16 prover has no matching sumcheck round protocol. |
| Halo2 `96d9bde9` and Halo2 GPU `30f8ef55` | Neither pinned PLONK prover provides this multilinear sumcheck. |

## Reproduce

From the repository root on a node with one visible H100, run the following
commands. The scripts keep compilers, libraries and executables in the ignored
`benchmarks/sumcheck/build/` directory and leave submodule sources unchanged.

```bash
git submodule update --init --depth 1 FlashProve
bash benchmarks/sumcheck/flash/get_cuda.sh
bash benchmarks/sumcheck/flash/build.sh
bash benchmarks/sumcheck/tensor/build.sh
bash benchmarks/sumcheck/blitzar/build.sh
python3 benchmarks/sumcheck/run.py outputs/sumcheck_rerun
python3 benchmarks/sumcheck/plot.py outputs/sumcheck_rerun
```

The compiler download is optional with nvcc 13.2.86 on PATH. Set `FLASH_NVCC`
and `NVCC` to absolute paths to override the two compilers. The Blitzar
adapter uses the published Linux x86-64 binary, OpenSSL, GMP, Boost and CUDA
runtime headers. Its build script accepts `GMP_ROOT`, `BOOST_ROOT` and
`CUDA_HOME` to override the cluster paths. Skip its build and pass
`--native-only` to the runner for just the two native adapters. Choose a new
output directory per run. Plotting requires Matplotlib. The runner creates
the three timing CSVs and run log. The cross-check and GPU activity files
record the additional runs and external `nvidia-smi pmon` sampling.

The optional ICICLE 4 attempt is separate. With a working ICICLE CUDA license,
run `bash benchmarks/sumcheck/icicle/build.sh` and then
`benchmarks/sumcheck/build/icicle`. Its verifier passed a small CPU fixture
but the GPU path could not be validated on this node.
