# FlashProve protocol interpreter

`mul.protocol` proves that three private vectors over Goldilocks satisfy
`A[i] * B[i] = C[i]` at every index and that `C[0]` equals a verifier-supplied
public value. The other public input, `n`, sets the vector length to `2^n`.
The FlashProve backend supports `10 <= n <= 27`, subject to available GPU memory.
The proof statement covers vectors supplied by the prover. Binding them to a
separately published dataset would require an additional input commitment.

The Rust frontend comes from `arifiorino/zk_graphs` at
`42c82cc56a80b4a5622d30d7ffb4c4ad79cddec5`. It parses the DSL and checks
the product relation, challenge, table bindings, openings, and public output
assertion before dispatching to a precompiled backend. The FlashProve backend
accepts the instruction patterns in `mul.protocol` and `poseidon.protocol`,
including consistent renamings. It checks every instruction before selecting
the corresponding native proof. Unsupported programs return an error. The older CPU multiplication
program is in `legacy/mul.protocol`.

FlashProve commits the three rows together and derives the challenge from the
transcript. On the H100, CUDA performs the table encoding, Merkle tree construction, product
sumcheck, and large folds. The host handles the transcript and checks the
completed proof with FlashProve's verifier. Each proof uses fresh private
randomness. See [the pinned sources](vendor/flashprove/UPSTREAM.md) and the
[original multiplication benchmark](../benchmarks/protocols/flash_full/README.md).

## Build

Run in `flash_interpreter/` on Linux x86-64. The CUDA build targets Hopper
(`sm_90`) and uses the upstream compiler version check. The H100 measurements
used nvcc 13.2.86, GCC 13.3, and cuBLAS from CUDA 12.8.

```sh
cargo build --release --locked
bash native/build.sh
```

Set `FLASH_NVCC` to the absolute path of nvcc and `CUBLAS_ROOT` to the
directory containing the cuBLAS `include` and `lib64` directories if they
use different installations. The local benchmark checkout can use
`FLASH_NVCC="$PWD/../benchmarks/sumcheck/build/flash-cuda/bin/nvcc"` and
`CUBLAS_ROOT=/sw/apps/cuda/12.8`.

## Prove and verify

```sh
bin=target/release/flash_interpreter
work=$(mktemp -d)
"$bin" generate_data mul 10 --seed 7 --output "$work/input.json"
"$bin" prove mul.protocol "$work/input.json" --pcs flash --proof "$work/mul.proof"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps({k:d[k] for k in ("n","first")}))' "$work/input.json" > "$work/public.json"
"$bin" verify mul.protocol "$work/public.json" "$work/mul.proof"
```

The example uses the generator's seed only for the input data. Verification
uses the expected public parameters and the proof. For large external inputs,
`prove mul.protocol public.json --pcs flash --witness-bin rows.bin --proof mul.proof`
reads the rows directly. The binary file contains exactly three consecutive
rows in declaration order, each containing `2^n` little-endian unsigned
64-bit integers below the Goldilocks modulus `0xffffffff00000001`. The JSON
witness format accepts canonical integers or their decimal strings.

For development on a host without CUDA, build the CPU reference with
`bash native/build.sh cpu` and set
`FLASH_MUL_BIN="$PWD/native/build/flash_mul_cpu"` in the environment of the
Rust executable. Both builds implement the same proof format. Each trial reports
which proving engine ran.


## Poseidon proofs on a GTX 1060

[`poseidon.protocol`](poseidon.protocol) proves a batch of `2^n` independent,
fixed-length eight-to-four Goldilocks Poseidon hashes. Each input consists of
eight private field words; the permutation starts with those eight words and
four zero capacity words, and its first four output words form the digest.
This matches Plonky2's original `PoseidonHash::hash_no_pad` for exactly eight
field elements. The profile uses width 12, an `x^7` S-box, four full rounds,
22 partial rounds, then four full rounds. Constants and known answers are
pinned to [Plonky2 commit 5d9da5a](https://github.com/0xPolygonZero/plonky2/tree/5d9da5a65bbcba2c66eb29c035090eb2e9ccb05f).

The verifier supplies `n` and `digest0` through `digest3`, the four words of
hash zero's expected digest. All input and output rows are committed; the
other hashes remain private. JSON witnesses contain `X0` through `X7` and
`H0` through `H3`, each with `2^n` canonical Goldilocks integers. Binary
witnesses contain those twelve rows in that order as little-endian `u64`s.
The supported batch exponent is `0 <= n <= 14`, subject to memory.

The protocol's `poseidon_goldilocks8` assertion is a FlashProve relation
builtin. Its lowering checks the full circuit: 472 S-box multiplication gates
plus twelve input/output identity gates, padded to 512 slots per hash. GPU
sumcheck proves every multiplication. Two separately challenged affine
checks enforce both gate inputs, including round constants, matrix mixing,
and every connection between rounds. Those checks and the four public
digest openings are tested by FlashProve's proximity proof. The verifier
therefore checks the permutation relation without receiving the witness.

The Pascal build uses the GPU for trace generation, multiplication sumcheck,
encoding, Merkle commitments, and proximity folding. Transcript processing,
opening extraction, and verification retain their existing CPU paths.
Build both the GPU prover and the independent CPU verifier, then run the
known-answer and end-to-end tests:

```sh
cargo build --release --locked
bash native/build.sh pascal
bash native/build.sh cpu
python3 tests/pascal_poseidon.py --output-dir native/build/poseidon-demo
```

The test saves `public.json`, `rows.bin`, and a verified `poseidon.proof` in
the output directory. It also checks all four public digest words, altered
witness inputs and outputs, damaged proofs, and CPU verification. Two further
checks keep every multiplication valid while separately corrupting the left
and right wiring arguments, and require the verifier to reject both. Reuse these
inputs through the interpreter:

```sh
export FLASH_POSEIDON_BIN="$PWD/native/build/flash_poseidon_pascal"
target/release/flash_interpreter prove poseidon.protocol \
  native/build/poseidon-demo/public.json --pcs flash \
  --witness-bin native/build/poseidon-demo/rows.bin \
  --proof native/build/poseidon-demo/poseidon.proof
target/release/flash_interpreter verify poseidon.protocol \
  native/build/poseidon-demo/public.json native/build/poseidon-demo/poseidon.proof
target/release/flash_interpreter benchmark poseidon.protocol 10 --trials 3
```

For CPU verification, set `FLASH_POSEIDON_BIN` to
`native/build/flash_poseidon_cpu`. The default native executable name is
`native/build/flash_poseidon`; select the Pascal or CPU build explicitly with
the environment variable. The new Poseidon target is built by the `pascal`
and `cpu` modes. The existing Hopper build remains the multiplication target.

Trial JSON reports `protocol: "poseidon"`, the trace/commitment/folding
backends, the hash count, `prove_ms`, and `hashes_per_second`. Proof time
includes construction of the internal multiplication trace; `trace_ms` is
included within it. Input reading, setup, and verification are measured
separately. A hash means one complete eight-input/four-output Poseidon hash,
rather than one multiplication gate.

On the personal GTX 1060 6GB (driver 570.133.07, CUDA 12.6.77), the full
1,024-hash correctness test produced a CPU-verified 347,528-byte proof in
0.962 seconds. Three further trials after one warmup had a median proof time
of **0.868 seconds**, or **1,180 complete Poseidon hashes proved per second**.
Median trace generation was 5.10 ms and verification was 17.26 ms. All four
public digest changes, altered input/output witnesses, both isolated wiring
attacks, and damaged proof bytes were rejected. The single-hash boundary
also passed CUDA memcheck with zero errors. See the
[raw trials and validation report](benchmarks/gtx1060_poseidon.json).

## Multiplication proofs on a GTX 1060

The Pascal build runs finite-field encoding, Merkle leaf and tree hashing,
large commitment-salt byte expansion, the multiplication sumcheck, and
proximity-proof folding on the GPU. Folding includes structured coefficient
preparation, exact hint checks, round reductions, and row interpolation;
the large fold buffers stay on the GPU until the final rows are returned.
Its CUDA kernels use ordinary integer arithmetic
supported by the GTX 1060 (`sm_61`), including exact Goldilocks butterflies
in place of newer matrix instructions. Entropy collection, private-key
derivation, and field-element sampling remain on the CPU, as do
table evaluation, openings, the transcript, and verification. GPU salt
expansion reproduces the existing private byte streams; it does not change
the randomness scheme. The proof format, public statement, and verifier are
the same as in the CPU and H100 builds.

From this directory on a Linux x86-64 machine with a Pascal-capable CUDA 12.x
toolkit (tested here with CUDA 12.6.77) and a compatible NVIDIA driver, run

```sh
cargo build --release --locked
bash native/build.sh pascal
python3 tests/pascal_mul.py
```

Check the installed toolkit with `nvcc --version`. The CUDA version shown by
`nvidia-smi` describes the driver's CUDA support. Set `PASCAL_NVCC` to an
absolute compiler path if nvcc is outside your PATH. The test compares all ten
GPU sumcheck rounds and the final evaluations with the CPU reference, and runs
`native/build/flash_mul_pascal commit-self-test` to compare GPU encoding,
Merkle roots, and openings against the CPU engine. The additional
`native/build/flash_mul_pascal coins-self-test` compares GPU salt-byte
expansion with the CPU generator. The `fold-self-test` compares every
proximity round and final folded message, coefficient, and randomness table
against the CPU engine. It covers extension-field arithmetic, padded and
borrowed tables, frozen forms, dense factors, altered hints, and engine
thread handoffs. The Python test then proves 1,024 products, including
products that wrap modulo the Goldilocks prime, verifies the saved proof using just the expected public parameters, and checks that
changing the first product causes rejection.

For other inputs, set `FLASH_MUL_BIN="$PWD/native/build/flash_mul_pascal"`
in the Rust executable's environment. The trial JSON keeps
`"backend":"cuda_pascal_sumcheck"` and reports
`"commitment_backend":"cuda_pascal"` and `"fold_backend":"cuda_pascal"`
when GPU commitments and proximity folding are enabled.
Set `FLASH_PASCAL_CPU_COMMITMENTS=1` for a comparison using the same binary
with CPU commitments and CPU private-coin generation, retaining GPU sumcheck;
the commitment field then reads `"cpu_reference"`. Independently, set
`FLASH_PASCAL_CPU_FOLDS=1` for CPU proximity folding; the fold field then reads
`"cpu_reference"`. Both switches retain GPU multiplication sumcheck. The Python
test supports these comparisons and always exercises the GPU self-tests.

On the personal GTX 1060, start with 1,048,576 products (`n=20`):

```sh
FLASH_MUL_BIN="$PWD/native/build/flash_mul_pascal" \
  target/release/flash_interpreter benchmark mul.protocol 20 --trials 1

FLASH_PASCAL_CPU_FOLDS=1 FLASH_MUL_BIN="$PWD/native/build/flash_mul_pascal" \
  target/release/flash_interpreter benchmark mul.protocol 20 --trials 1
```

Each command performs one warmup and one measured proof. Calculate products
proved per second as `1048576 * 1000 / prove_ms` from the measured trial.
Increase the size only while both GPU and host memory permit it.

By default, the Pascal backend writes a `phase_timing` JSON record to standard
error for each proof, including the warmup (`trial: -1`). It reports commitment
randomness, encoding, Merkle leaves and parent nodes, proximity folds,
openings, and sumcheck phases. Commitment CUDA-event timings distinguish
uploads, kernels, and downloads, including salt-byte expansion.
`commit_total_ms` includes its commitment subphases; those subphases and nested GPU timings must not be added to the
total again. `other_prove_ms` covers proving time outside the measured phases.
The separate `native_setup_ms` is excluded from `prove_ms`, as are verification
and witness generation. Set `FLASH_PHASE_TIMING=0` to disable phase timing.
Timing mode synchronizes sumcheck and proximity binds so their GPU work is
attributed to the correct phase. `fold_prepare_ms` includes coefficient
materialization and uploads; `fold_finish_ms` includes final downloads and
host table storage. Encoded rows, salts, and opening trees remain in host
memory; GPU hashing and salt generation use bounded chunks. Larger runs
therefore remain subject to host-memory limits as well as GPU memory.

Before the proximity-folding port, a GTX 1060 6GB with driver 570.133.07 and
CUDA 12.6.77 measured the following at `n=20`, using three trials after one
warmup in each mode:

| Commitments | Median proof time | Products proved per second |
| --- | ---: | ---: |
| CPU, with GPU sumcheck | 14.775 s | 70,971 |
| Pascal GPU, including salt expansion | 4.202 s | 249,557 |

That is a 3.52x improvement. Commitment time fell from 11.50 s to 0.89 s;
CPU proximity folding was the largest phase at about 2.86 s. These rates
measure proof generation, excluding setup and verification. See the
[raw trials, phase timings and validation](benchmarks/gtx1060_commitments.json).


With GPU proximity folding enabled, a new comparison on the same machine
keeps GPU commitments and sumcheck in both modes:

| Proximity folding | Products | Median proof time | Products proved per second |
| --- | ---: | ---: | ---: |
| CPU | 1,048,576 | 4.187 s | 250,447 |
| Pascal GPU | 1,048,576 | 1.580 s | 663,636 |
| Pascal GPU | 4,194,304 | 6.466 s | 648,633 |

The matched million-product comparison is **2.65x faster overall**.
The four folding phases together fall from 2.828 s to
0.256 s (**11.04x faster**). GPU round reductions take about
8.5 ms and row interpolation 4.4 ms; coefficient preparation,
uploads, and final host storage account for most of the remaining fold time.
Commitment work is now the largest phase (0.90 s), followed by CPU table
evaluation (0.35 s). The larger batch verifies successfully but has slightly
lower throughput; these results do not establish the maximum supported size.
See [raw trials, phase timings, memory samples and validation](benchmarks/gtx1060_folding.json).

## Measure products proved per second

On an allocated H100, from this project directory, run

```sh
target/release/flash_interpreter benchmark mul.protocol 26 --trials 3
```

This parses the protocol, creates the historical multiplication fixture in
memory, and runs the same prover used for external inputs. It performs one
warmup and three measured proofs. Each JSON output row contains the proof
generation time in milliseconds, CPU verification time, and proof size.
The proving timer includes witness upload through final proof bytes and a GPU
synchronization. Witness generation, initial witness digest, engine creation,
and verification are outside that timer. Standard error includes separate
preparation, setup, and interpreter wall times. Compute throughput in millions
of products per second as `2^26 / (1000 * median(prove_ms))`.

For a same-device comparison, build the original standard reference with
`bash benchmarks/protocols/flash_full/build.sh` from the outer repository,
then run this from `flash_interpreter/`

```sh
python3 benchmarks/compare_mul.py
```

The comparison runs both executables in sequence and prints both medians,
wall times, raw samples, and throughput ratios. The archived H100 NVL
reference measured 769.207 ms, or 87.244 million products/s, at this size.
Those values come from the [original H100 measurements](../outputs/protocols_h100/isolated/proof_rates.csv).

At integration time, the original benchmark's CPU verifier accepted a saved
1,024-product proof from this interpreter's CPU reference backend and
rejected a changed public first product. Comparing the linked CUDA binaries
at the benchmark's compiler settings gave identical machine instructions in
all 122 Hopper device-code sections (5,064,448 bytes). The original executable
matched its [recorded SHA-256](../outputs/protocols_h100/isolated/binaries.sha256).
Timing the new executable on an H100 is still required to measure host overhead
and confirm throughput.
