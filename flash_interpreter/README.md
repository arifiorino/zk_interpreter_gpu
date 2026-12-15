# FlashProve multiplication interpreter

`mul.protocol` proves that three private vectors over Goldilocks satisfy
`A[i] * B[i] = C[i]` at every index and that `C[0]` equals a verifier-supplied
public value. The other public input, `n`, sets the vector length to `2^n`.
The FlashProve backend supports `10 <= n <= 27`, subject to available GPU memory.
The proof statement covers vectors supplied by the prover. Binding them to a
separately published dataset would require an additional input commitment.

The Rust frontend comes from `arifiorino/zk_graphs` at
`42c82cc56a80b4a5622d30d7ffb4c4ad79cddec5`. It parses the DSL and checks
the product relation, challenge, table bindings, openings, and public output
assertion before dispatching to a precompiled backend. This first backend
accepts the instruction pattern in `mul.protocol`, including consistent
renamings. Unsupported programs return an error. The older CPU multiplication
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

## Small multiplication tests on a GTX 1060

The Pascal build runs the multiplication sumcheck and its table folds on the
GPU. FlashProve's CPU engine handles the encoded commitments, Merkle openings,
and proximity proof. The proof uses the same public statement and verifier as
the H100 build. This mode is intended for small correctness tests.

From this directory on a Linux x86-64 machine with a Pascal-capable CUDA 12.x
toolkit (tested with CUDA 12.6 and 12.8) and a compatible NVIDIA driver, run

```sh
cargo build --release --locked
bash native/build.sh pascal
python3 tests/pascal_mul.py
```

Check the installed toolkit with `nvcc --version`. The CUDA version shown by
`nvidia-smi` describes the driver's CUDA support. Set `PASCAL_NVCC` to an
absolute compiler path if nvcc is outside your PATH. The test first compares
all ten GPU sumcheck rounds and the final evaluations with the CPU reference.
It then proves 1,024 products, including products that wrap modulo the Goldilocks
prime. It then verifies the saved proof using just the expected public
parameters and checks that changing the first product causes rejection.
For other inputs, set `FLASH_MUL_BIN="$PWD/native/build/flash_mul_pascal"`
in the Rust executable's environment. The trial JSON identifies this build as
`cuda_pascal_sumcheck`.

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
