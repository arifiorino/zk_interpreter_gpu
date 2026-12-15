# cuZK on the H100

These adapters use the BN254 code in the cuZK checkout. Compile with CUDA 12.8
and GMP 6.3, overriding `NVCC` and `GMP_ROOT` for other installations. Run
on a single visible H100. cuZK's MSM divides the work across all visible
devices, so a partial device set would give an incomplete result.

```bash
cd benchmarks/protocols/cuzk
bash build.sh bench
bash build.sh proof
cd ../build/cuzk
./bench 10 22 > cuzk-raw.log 2> cuzk.log
grep '^cuzk,' cuzk-raw.log > cuzk.csv
./proof 10 22 > proof.csv 2> proof.log
```

Each argument pair gives the minimum and maximum exponent in steps of two.
Append `ntt`, `quotient` or `msm` to `./bench` to run just one operation.
Use `all` to run all three. An optional trial count follows the operation
for primitives or the two exponents for proofs.
Times are synchronized wall time in milliseconds, with one discarded warmup
and by default five measured trials for MSM and NTT or three for the quotient
and proof.
Input generation, test key construction, correctness checks and proof export
are outside the timer.

The stock prover depends on CUDA dynamic parallelism with device-side
synchronization, unavailable on Hopper. The adapters call the host-launched
variants of cuZK's CUDA routines. The compatibility header traps if the legacy
device-side path is reached. The build also guards out-of-bounds writes in
a private copy of the native CSR prefix scan. No submodule files change.

- **MSM** uses the native windowed sparse matrix implementation on G1 with
  affine bases `(i+1)G` and the common dense scalars. It leaves the result on
  device. The reference is the weighted scalar sum times G.
- **NTT** uses the radix-2 Fr domain, checks the constant output and reverses
  the transform to recover every input.
- **Quotient** takes three resident vectors over an exact size-N domain,
  performs the seven QAP transforms including coset division, and checks the
  degree bound, constant coefficient and the full identity at X = 7 via
  independent Lagrange interpolation. The check logs the first three field
  values and interpolation weights after the timer. Keep those diagnostics
  enabled for reproducibility. A build with the diagnostic prints removed
  failed the separate X = 7 check at size 1024, although its constant and
  degree checks succeeded. The cause remains unresolved and its timings
  are excluded. These independent gates need neither R1CS parsing nor
  extra domain rows.
- **Specialized Groth16** constructs proof points A, B and C from the QAP
  quotient, four G1 MSMs, one G2 MSM and the final group operations. All
  3N witness variables are private and identically zero query entries are
  omitted. The benchmark starts with the witness and proving key on device.
  It includes copying the witness columns to scratch space, stopping when
  the three projective proof points are available on device. This is a new
  host driver over cuZK kernels for the specified relation. It does not time
  cuZK's original general-purpose prover or proof serialization.

The test key uses known trapdoor values. All blinding values are deterministic.
These choices permit an independent check of each proof point from the inputs
evaluated at the test trapdoor. Never use this setup for real proofs. The log
records affine point coordinates in canonical hexadecimal form for the
separate pairing check. Each `points` line holds k, repetition, A.x, A.y,
B.x.c0, B.x.c1, B.y.c0, B.y.c1, C.x and C.y. Repetition zero is the warmup.

The first trial with cuZK's combined curve-membership check failed despite
matching the expected test-key points. The final build checks the two G1
points with cuZK and checks the B point directly against the BN254 twist
equation with coefficient 3 / (9 + u), where u² = −1. Use the separate
[CPU pairing check](../pairing/verify.rs) to validate subgroup membership
and the complete Groth16 equation on the exported affine points.

```bash
# From benchmarks/protocols/build/cuzk
cargo build --locked --release --manifest-path ../../pairing/Cargo.toml --target-dir ../pairing
../pairing/release/check-cuzk-proof 22 < proof.log
```

## Larger inputs and workspace

The adapters accept exponents 10 through 26. The maximum keeps the signed
32-bit expression `31*i + 7` in range. Use equal exponents to select a
single size. The `proof_large` target enables reuse of quotient buffers
for runs whose maximum exponent is at least 24. The regular `proof` target
keeps them separate. The build installs each executable atomically after
a successful link.

```bash
# From benchmarks/protocols/cuzk
bash build.sh bench
bash build.sh proof_large
cd ../build/cuzk
./bench 24 24 all 3 > bench24-raw.log 2> bench24.log
grep '^cuzk,' bench24-raw.log > bench24.csv
./proof_large 24 24 3 > proof24.csv 2> proof24.log
# Pairing verifier argument order is maximum k, minimum k, trials
../pairing/release/check-cuzk-proof 24 24 3 < proof24.log
```

The following MiB figures are the main device tables plus the serial arena,
excluding context, driver overhead and small state objects. They describe
the updated adapters' allocations for single-size `bench` and `proof_large`
runs. They do not measure peak GPU usage.
Check the available memory before each run, especially on a shared GPU.

| k | NTT or quotient only | MSM only | All primitives | Proof tables | Proof arena | Proof total |
|---:|---:|---:|---:|---:|---:|---:|
| 23 | 1,248 | 2,658 | 2,978 | 9,216 | 2,180 | 11,396 |
| 24 | 2,368 | 4,706 | 5,346 | 16,512 | 3,720 | 20,232 |
| 25 | 4,608 | 9,220 | 10,500 | 33,024 | 5,640 | 38,664 |
| 26 | 9,088 | 18,184 | 20,744 | 66,048 | 11,152 | 77,200 |

The [workspace calculation](common.cuh) follows the upstream allocation
lifetimes. A field element occupies 40 bytes, G1 occupies 128 and G2
occupies 272. One proof stores three witness field elements, five G1
points and one G2 point per row, plus three field elements of quotient
scratch per row. Each FFT releases its N/2 twiddles.
The [native MSM](../../../cuZK/depends/libff-cuda/scalar_multiplication/multiexp.cu#L474-L690)
keeps buckets for all scalar windows and reuses its sparse matrix scratch
space across windows. The arena includes those buckets, row pointers, an
allowance of 48 bytes per G1 input (40 with buffer reuse) or 64 bytes per
G2 input for sparse matrix scratch, and 128 MiB for overhead. The five MSMs in the proof run in
sequence. Their shared arena fits the larger of the 3N-point G1 and
N-point G2 calls. A single-operation primitive run skips unused tables.

The [matrix transpose](../../../cuZK/depends/libmatrix-cuda/transpose/transpose_ell2csr.cu#L358-L489)
stores an 8-byte ELL index, a 16-byte CSR entry and an 8-byte offset per
input. It releases offsets before the [sparse matrix-vector multiplication](../../../cuZK/depends/libmatrix-cuda/spmv/csr-balanced.cu#L1659-L1808).
For a large row the latter allocates 16,384 partial group elements per
row of at least 163,840 entries. Medium rows use at most one partial group
element and two indices per 320 entries. The two row classes are disjoint.
The worst-case per-entry allowance for G1 is therefore 24 + 128/10 = 36.8
bytes before fixed overhead. For G2 the equivalent figure is 51.2 bytes.
For example, the 3N-point G1 call at k = 24 uses 13 windows of 2²⁰ buckets.
The compact arena reserves 1,664 MiB for these buckets, 8 MiB for row
pointers, 1,920 MiB for sparse matrices and 128 MiB for overhead.

With buffer reuse enabled, [the proof driver](proof.cu) puts the three
quotient columns in the arena. After quotient computation it releases
the last two, runs the N-point quotient MSM first, copies its 128-byte
result to a separate device allocation and releases the first column.
The remaining four MSMs then use the entire scratch region. Both resets
and the device copy are inside the proof timer. No inputs or outputs move
to the host for reuse. The arena also fits all three columns plus FFT
twiddles and the first column plus the N-point MSM workspace.

The harness checks device count and available memory before allocating.
The build patches the two allocation paths in a private copy of cuZK's
serial allocator to trap on arena exhaustion. Treat any CUDA error,
failed proof or failed independent verification as an invalid run.

### Optional lower-memory proof variant

The separate `proof_split` target reuses all three quotient columns at
every exponent. It partitions the private 3N-point G1 MSM into one
2N-point MSM over a and b, followed by one N-point MSM over c. Both calls
use contiguous views of the same resident witness and key. One device
kernel adds the partial points. This preserves the relation and proof
format, while changing the window selection and launch schedule. Report
which variant produced each timing. The extra call and addition are timed.

At k = 24, the 2N-point MSM uses 14 windows of 2¹⁹ buckets. Its 896 MiB
of buckets, 4 MiB of row pointers, 1,280 MiB of sparse matrix scratch
and 128 MiB of reserve total 2,308 MiB. The largest workspace is then
the 2,368 MiB for the three columns, FFT twiddles and reserve. Together
with the 16,512 MiB of persistent tables this requests **18,880 MiB**,
compared with 20,232 MiB for `proof_large`. Both totals exclude CUDA
overhead. The same allocation calculation for `proof_split` gives
9,918 MiB at k = 23, 37,632 MiB at k = 25 and 75,136 MiB at k = 26.

The following check compares all deterministic proof coordinates against
an existing standard sweep and verifies the pairings separately.

```bash
# From benchmarks/protocols/cuzk
bash build.sh proof_split
cd ../build/cuzk
./proof_split 14 14 3 > split14.csv 2> split14.log
diff <(grep '^points 14 ' proof.log) <(grep '^points 14 ' split14.log)
../pairing/release/check-cuzk-proof 14 14 3 < split14.log
```
