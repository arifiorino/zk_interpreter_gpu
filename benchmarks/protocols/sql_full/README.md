# Complete Proof of SQL multiplication proofs

The [harness](bench.rs) uses the pinned Proof of SQL checkout `f28544df`.
Each proof covers one table of N rows with two committed BIGINT columns.
For zero-based row i the values are 1 + ((17i + 3) mod 65521) and
1 + ((31i + 7) mod 65521). The largest possible integer product fits
in 64 bits. The output uses the prover's exact decimal representation
with scale zero.

| CSV label | Equivalent SQL | Public results |
|---|---|---|
| `sql_first` | `SELECT a * b AS c FROM sxt.products LIMIT 1` | One product, 32 |
| `sql` | `SELECT a * b AS c FROM sxt.products` | All N products |

In both cases the harness constructs the native plan directly. It performs
no SQL parsing or optimizer pass. The LIMIT 1 measurement includes a slice
argument after the full projection. The input commitments bind the entire
table. The number of public results alone does not imply zero knowledge.

## Why both plans compute N products

1. [SliceExec](../../../sxt-proof-of-sql/crates/proof-of-sql/src/sql/proof_plans/slice_exec.rs#L201-L235)
   calls its child on the complete input before it constructs the selection.
2. [ProjectionExec](../../../sxt-proof-of-sql/crates/proof-of-sql/src/sql/proof_plans/projection_exec.rs#L155-L191)
   evaluates the expression on the full row set and preserves its length.
3. [MultiplyExpr](../../../sxt-proof-of-sql/crates/proof-of-sql/src/sql/proof_exprs/multiply_expr.rs#L71-L102)
   computes the entire product column, registers it as an intermediate
   multilinear extension, and contributes the identity c − a·b to sumcheck.
4. For the first-product variant the [slice verifier](../../../sxt-proof-of-sql/crates/proof-of-sql/src/sql/proof_plans/slice_exec.rs#L74-L137)
   verifies its child and checks the length, offset and filter argument.

The native verifier takes commitments to the input columns and the proof
with the declared result table. The harness additionally checks every
returned integer against the corresponding product. During each discarded
warmup it changes the first product to 33 and requires verification to fail.

## Timer and GPU work

A single synchronized wall-clock interval encloses
[VerifiableQueryResult::new](../../../sxt-proof-of-sql/crates/proof-of-sql/src/sql/proof/verifiable_query_result.rs#L76-L95).
It includes result construction, intermediate commitments, sumcheck,
transcript and the HyperKZG evaluation proof through the returned Rust
objects. The setup, plan construction, table insertion with the original
[benchmark accessor](../../../sxt-proof-of-sql/crates/proof-of-sql-benches/src/utils/benchmark_accessor.rs#L17-L42),
verification and network serialization are excluded. Initial database
commitments are computed once per size, as in the upstream benchmark.
The test SRS is generated with Nova's benchmark setup and is unsuitable
for production.

This is a hybrid prover. Eight CPU Rayon threads execute the
[native sumcheck rounds](../../../sxt-proof-of-sql/crates/proof-of-sql/src/proof_primitive/sumcheck/prover_round.rs#L17-L35).
The [BN254 intermediate commitments](../../../sxt-proof-of-sql/crates/proof-of-sql/src/proof_primitive/hyperkzg/commitment.rs#L180-L205)
call Blitzar. The [HyperKZG opening](../../../sxt-proof-of-sql/crates/proof-of-sql/src/proof_primitive/hyperkzg/commitment_evaluation_proof.rs#L82-L108)
uses Nova 0.41.0 with its Blitzar MSM path enabled. The build checks the
resolved Cargo features for GPU selection. Both the C library and CUDA
runtime are linked, and the harness requires exactly one visible device
and synchronizes CUDA before and after each proof.

The short-vector latency change between 4,096 and 16,384 inputs coincides
with a Blitzar MSM dispatch change. Its short-vector bucket method accepts
at most 4,096 entries, while a different bucket path accepts at least 10,000.
The GPU was shared. A difference between the two query timings cannot
isolate the cost of the slice argument because they use different outputs
and ran at different times.

## Reproduction

From the workspace root on a machine with one visible H100, run

```bash
bash benchmarks/protocols/sql_full/build.sh
bash benchmarks/protocols/sql_full/run.sh
REPS=9 bash benchmarks/protocols/sql_full/run.sh first all
```

The build uses Rust nightly (tested with 1.94.0-nightly f57eac1bf), the
CUDA 12.8 runtime, a locked manifest and the pinned SQL parser patch.
Set `CUDA_HOME` to change the CUDA directory. The temporary build tree holds
the unmodified upstream benchmark accessor and Blitzar bindings. The only
dependency build change replaces the bindings' HTTP download with a
checksum-verified copy of the official Blitzar 1.109.0 shared library.
Blitzar Rust 4.4.2 satisfies both Proof of SQL and Nova. The initial build
requires Git, crates.io and GitHub access.

Use `GPU_LOCK` to specify a common lock file for cooperating benchmark
processes. CPU setup happens before lock acquisition. Each run discards
one warmup and times `REPS` single proofs per size (default three).
The two arguments `first` and `all` select the plans individually or in order.
The script stages sensitivity runs under `benchmarks/protocols/build/sql_full`.
These include the initial three-trial `proof_first.csv` and `proof.csv`, plus
the nine-trial `proof_first9.csv` and `proof9.csv`. The
[main comparison](../README.md) uses a separate three-trial sweep coordinated
across implementations under `benchmarks/protocols/build/final`.

Each timing row gives the implementation, operation, log₂(N), log₂(domain size),
trial and milliseconds. The nine-trial runs also save `.windows` files with
the implementation, size, trial and UTC epoch microseconds immediately before
and after the timed work. Rep 0 marks a warmup.

### Larger tables

The standard sweep uses log₂(N) = 10, 12, …, 22. Supply space-separated
exponents to run other sizes, for example

```bash
SIZES="23 24" REPS=3 bash benchmarks/protocols/sql_full/run.sh first all
```

Custom sizes write only to the unique `run.*` directory printed by the
script. The binary accepts the same sizes directly as `sql first 3 23 24`
or `sql all 3 23 24` with the environment from [run.sh](run.sh).
The larger runs retain the full N-row relation, setup, warmup, proof
and verification procedure. The harness does no application-level batching.

The minimum exponent is 10. The upper limit depends on memory. The
harness checks for integer overflow and, when Linux reports `MemAvailable`,
budgets 2 KiB of host RAM per row before setup. The estimate covers the
SRS, field vectors, prover scratch space and result copies. At exponents
23, 24, 25 and 26 this check requests 16, 32, 64 and 128 GiB respectively.
It cannot account for subsequent allocation by other processes or lower
job memory limits. Actual peak usage may differ.

The CPU retains the table and setup. Blitzar 1.109.0 divides large MSMs
into chunks with a target maximum of ceil(2²⁰ / number of outputs) rows
in both its [bucket accumulation](https://github.com/spaceandtimelabs/blitzar/blob/v1.109.0/sxt/multiexp/bucket_method/accumulation.h#L111-L159)
and [general curve path](https://github.com/spaceandtimelabs/blitzar/blob/v1.109.0/sxt/multiexp/curve/multiexponentiation.h#L169-L195).
Concurrent chunks, partial reductions and library scratch buffers still
need GPU memory. The harness imposes no fixed device-memory cutoff.
