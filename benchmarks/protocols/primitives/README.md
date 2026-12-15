# BN254 primitive benchmarks

From the repository root, build for SM90 and run with a single H100 visible
via `CUDA_VISIBLE_DEVICES`. The build uses CUDA 12.8 by default and accepts
`CUDA_HOME`. Use the same GPU lock as the other benchmark runners.

```bash
bash benchmarks/protocols/primitives/build.sh
bin=benchmarks/protocols/build/primitives
lock=${GPU_LOCK:-/tmp/zk-protocols-h100-${SLURM_JOB_ID:-local}.lock}
flock -w 300 "$lock" "$bin/ntt" --only 23 > "$bin/ntt23.csv" 2> "$bin/ntt23.log"
flock -w 300 "$lock" "$bin/msm" --only 24 > "$bin/msm24.csv" 2> "$bin/msm24.log"
flock -w 300 "$lock" "$bin/msm" --only 26 halo_gpu > "$bin/halo26.csv" 2> "$bin/halo26.log"
```

Both binaries default to the original sweep at even exponents 10 through 22.
A positional `max_k` changes the upper bound of that sweep. `--only k` runs
one size, including odd exponents. Both accept 10 through 27. The MSM command
also accepts one optional backend after `--only k`, either `icicle`, `halo_gpu`
or `blitzar`. The NTT command runs both backends for cross-checks.

Each operation has one warmup and five measured calls, all verified. The
clock measures wall time with device synchronization before and after the
call. Input generation, setup and verification are outside the timer. The
CSV on stdout has no header and uses
`backend,operation,k,domain_k,rep,ms`, with `domain_k=k` and reps 1 through 5.
Check exit status and stderr before importing a file. Cross-backend checks
can fail after individual rows have been written. A successful single size
produces 40 NTT-suite rows and 25 MSM-suite rows, or 10 each for ICICLE or
Halo2-GPU alone and 5 for Blitzar alone.

## Workloads and checks

- `msm` uses resident inputs and a host result. `msm_host` calls each
  backend with host inputs and a host result. Blitzar exposes only the host
  path here. Each backend receives the same deterministic full-width
  scalars from `scalars.h` and distinct points `P[i] = (i+1)G`. The CPU sums
  scalar suffix sums to obtain the expected generator multiple and checks
  the full affine result. These related bases are synthetic test data.
- `mul` and `ntt` use resident input and output. `ntt_host` includes host
  transfers. With zero-based indices the vectors are
  `A[i] = 1 + (17*i + 3) % 65521`, `B[i] = 1 + (31*i + 7) % 65521` and
  `C[i] = A[i] * B[i]` in BN254 Fr. Verification checks every product, the
  forward transform's DC term, a full inverse round trip, host versus device
  equality, and coefficient equality across backends after conversion.
- `bare_quotient` computes the coefficients of
  `H = (A B - C)/(X^N - 1)` using three inverse transforms, shifts and
  forward transforms, coset division, one final inverse transform and an
  unshift. Verification checks the constant term, zero highest coefficient,
  exact repeatability and every coefficient across backends. This operation
  excludes commitments, transcript, openings and other proof work.
- ICICLE uses the fast-twiddle domain for the requested maximum exponent,
  which equals `k` for a single size. Halo2-GPU receives a preallocated
  workspace and generates twiddles inside its native calls. The adapters
  allocate device inputs for the active MSM path and hold quotient
  temporaries only during the quotient step. The last ICICLE domain is
  released before allocating the final Halo2-GPU workspace.

## Capacity planning

Approximate device memory in GiB for one exponent, excluding runtime and
allocator overhead. These are estimates from buffer sizes. Leave headroom
for native scratch allocation and other GPU users.

| k | NTT suite | ICICLE MSM | Halo2-GPU MSM | Blitzar input setup |
|---|---:|---:|---:|---:|
| 23 | 3.75 | 3.38 | 2.27 | 0.75 |
| 24 | 7.50 | 6.38 | 4.41 | 1.50 |
| 25 | 15 | 12.75 | 8.79 | 3 |
| 26 | 30 | 24 | 16.56 | 6 |
| 27 | 60 | 48 | 33.06 | 12 |

The NTT peak includes ten Fr vectors plus five vectors for ICICLE domain
tables. The quotient uses a primitive root of order `2^(k+1)`, limiting
`k` to 27 for BN254 Fr. At this bound `31*(N-1)+7` fits a 32-bit unsigned
integer. ICICLE MSM estimates use `96N` bytes of inputs and about
`24N ceil(254/(k-4))` bytes of radix sort data, including an estimated CUB
temporary buffer. The exponent cap keeps the number of sort items below
`2^31`. Halo2-GPU workspace sizes come from the native preflight plus
resident inputs. Blitzar's column covers generation of Montgomery inputs
only. Its native large-vector bucket path uses chunks up to `2^20` points
and additional GPU scratch. Single-size host buffers reach about 32 GiB
for the NTT suite and 33 GiB for all MSM adapters at k=27, before library
temporaries.
