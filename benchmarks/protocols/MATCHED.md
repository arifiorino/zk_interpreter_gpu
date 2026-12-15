# Pointwise multiplication on the shared H100 NVL

[Latest full sweep](INTERLEAVED.md) ·
[Median times and trial ranges](../../outputs/protocols_h100/matched/proof_rates.csv) ·
[Individual trials](../../outputs/protocols_h100/matched/samples.csv)

This shared-device sweep was paused before all sizes completed. Its
partial results are separate from the interleaved proof measurements.

## What the points measure

The December 12 rerun uses one verified warmup and three timed, verified
proofs per point. All three timings count. Each trial produces a single proof
for N individual products, using the same input formulas as the
[original comparison](README.md). Each rate is N divided by the median
prover time in seconds. The bars span the slowest to fastest trial. The
timers exclude setup, waiting for the GPU and verification. The Halo2 and
MegaZK quotient measurements in the trial file are part of proving time.

Each series keeps one prover configuration across the full range.

| Implementation | Configuration | What the verifier sees |
|---|---|---|
| [FlashProve](flash_full/README.md) | `flash`, masked proof with GPU sumcheck | First product |
| [TensorZKP](tensor_full/README.md) | `tensor`, adapted single-proof protocol, resident buffers, no masks | First product |
| [MegaZK](mega/README.md) | `mega_sync`, synchronized commitment copies | First product |
| [Halo2-GPU](halo/README.md) | `halo_gpu_public`, standard GPU layout | First product |
| [Proof of SQL](sql_full/README.md) | `sql_first`, full projection and slice, CPU sumcheck and GPU MSMs | Input commitments and first product |
| [cuZK](cuzk/README.md) | `cuzk_split`, specialized Groth16, split private MSM | No public products |
| [Halo2 CPU](halo/README.md) | `halo_cpu`, eight proof threads | No public products |

The first product is 32. Each proof checks all N products. Statements,
fields, commitments, witness preparation and masking differ across
implementations. The adapted TensorZKP protocol has no security audit.
cuZK uses deterministic test parameters and a device-resident witness.
The [binary hashes](../../outputs/protocols_h100/matched/binaries.sha256)
identify the executables, including the independent cuZK verifier.

## Why the 2²² controls matter

![Previous and current proof times and new rates at 2²² and 2²³](../../outputs/protocols_h100/matched/comparison.png)

The GPU tests started at 2²³. The 2²² measurements in the previous graph
came from a different sweep. For example, the original FlashProve median
was 68.47 ms at 2²², and a repeat in the [earlier extension](LARGE.md)
took 417.55 ms. In this run it took 190.65 ms at 2²² and 225.28 ms at 2²³.
Using the original 2²² result would exaggerate the effect of doubling N.

The [comparison CSV](../../outputs/protocols_h100/matched/comparison.csv)
keeps earlier medians beside the new results. Only rows marked `verified`
feed the graphs. Six additional groups marked `control` checked sensitivity
at 2²² and 2²³. Repeating the pair in reverse order changed the 2²³
FlashProve median from 225.28 to 177.69 ms and TensorZKP from 296.98 to
284.01 ms. cuZK with an unsplit private MSM went from 3.71 to 7.08 s as
N doubled. The graph uses the split version at every size.

Doubling N in the new sweep multiplied median proof time by 1.18 for
FlashProve, 2.16 for TensorZKP, 1.77 for MegaZK, 1.86 for Halo2-GPU,
1.90 for Proof of SQL and 1.21 for cuZK. The control runs show why a
single change in slope, particularly for FlashProve, is weak evidence
about scaling.

## GPU sharing

Before starting, [61 one-second samples](../../outputs/protocols_h100/matched/baseline_utc.csv)
showed 9,609 MiB in use out of 95,830 MiB and median utilization of 70%.
During the earlier large sweep a separate process held about 72,170 MiB.
Memory pressure was lower this time. Utilization measures how often the
whole device was busy. It cannot attribute slowdown to a specific job.

The provers used a common GPU lock. CPU setup, verification and the CPU
reference could run concurrently. The collector checks the recorded
[GPU intervals](../../outputs/protocols_h100/matched/gpu_intervals.csv)
for overlap among these benchmarks. MegaZK acquires the lock once per trial
after CPU preparation. Other implementations hold it across the group.
The [run log](../../outputs/protocols_h100/matched/runs.csv) reports free
memory and utilization just before handoff where available.

The [device trace](../../outputs/protocols_h100/matched/gpu_activity.csv)
uses server time (UTC−6). It starts with a short 200 ms pilot trace and
resumes at 500 ms intervals. The [compute process trace](../../outputs/protocols_h100/matched/gpu_contexts.csv)
starts after the pilot and uses UTC. Process labels are anonymous and
include waiting provers with allocated contexts. A context alone does
not indicate active computation. Load from other work could change
between trials, even when the method stayed fixed.

The 2²² runs illustrate the sensitivity. Values are median milliseconds per
proof, followed by the measured range. All three columns used the same
prover mode within each row.

| Prover | Lighter sweep, 3 trials | Shared rerun, 3 trials | Busy repeat, 7 trials |
|---|---:|---:|---:|
| FlashProve | 68.47 (68.43–68.81) | 190.65 (183.59–196.54) | 417.55 (415.98–433.66) |
| TensorZKP | 120.78 (119.08–130.96) | 137.50 (135.52–169.58) | 212.39 (211.39–213.25) |

The [original device trace](../../outputs/protocols_h100/gpu_activity.csv)
sampled 0–45% utilization during the [two short sweeps](../../outputs/protocols_h100/comparison_intervals_utc.txt).
The [busy repeat](../../outputs/protocols_h100/extended/runs.csv)
started each group at 100%. The new groups started at 80% and 84%.
Compared with the lighter sweep, the busy medians were 6.10× and 1.76×
as long. The ranges do not overlap. These are comparisons across runs.
None of the three sweeps established exclusive GPU access, so these
ratios cannot isolate a causal penalty for sharing the GPU.

## Interleaved runs with a GPU inactivity check

[interleave.py](interleave.py) starts each implementation at 2²³, then
alternates small and large sizes. It keeps the CPU reference, Proof of SQL
and the remaining GPU provers on separate CPU sets. The SQL worker can
prepare parameters while another prover runs. A common lock serializes GPU
work. To use this runner on the dual-NUMA server, supply a fresh directory
and a wall-time limit in seconds. Passing the same directory again retains
only fully verified groups with a valid trace and matching configuration.

```bash
python3 benchmarks/protocols/interleave.py --run-dir "$RUN_DIR" --seconds "$BUDGET"
python3 benchmarks/protocols/interleave.py --run-dir "$RUN_DIR"
```

Before each GPU group, the [NVML monitor](gpu_watch.py) requires at least
10 continuous seconds at 0% utilization, no compute processes and no visible
graphics processes where the driver supports that check. During warmup and
the three timed proofs, it samples roughly every 100 ms. An extra process
invalidates the group. There is no pause between trials within a group.
The audit requires observations of the intended CUDA process and rejects
gaps above 750 ms. It cannot rule out short activity between observations
or all other host activity. The CPU-only Halo2 reference has no GPU gate.
The interleaved collector keeps its own results in the run directory and
requires all sizes to pass before drawing a graph. See the
[setup instructions](INTERLEAVED.md) for its parallel MegaZK build.

## Checking the results

The [verification log](../../outputs/protocols_h100/matched/verification.log)
includes warmups, individual proof checks and the available negative tests.
The independent cuZK pairing checks use the
[exported proof points](../../outputs/protocols_h100/matched/cuzk_points.txt).
An initial Halo2-GPU 2²⁵ process stopped during CPU setup before its GPU
interval started. Two MegaZK groups at 2¹⁸ and 2²⁶ also stopped early and
appear as incomplete in the run log. Each restarted from a new warmup.
No partial trials entered the medians.

To recheck the saved measurements and regenerate the graph without GPU
access, run this command from the workspace root.

```bash
python3 benchmarks/protocols/paired.py
```

To measure a fresh campaign, use the [base builds](README.md) and the
[additional builds](LARGE.md) for `proof_split`, `proof_large` and
`large_sync`. Use a separate directory for each campaign. For example,
the following runs one GPU pair and the CPU reference. Use the same
`PROTOCOL_RUN_DIR` and GPU lock for all workers in a campaign.

```bash
p=benchmarks/protocols
export PROTOCOL_RUN_DIR=$(mktemp -d "$PWD/$p/build/matched-XXXXXX")
export TRIALS=3 HALO_SETUP_THREADS=24
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,clocks.sm,power.draw,temperature.gpu \
    --format=csv,nounits -lms 500 > "$PROTOCOL_RUN_DIR/activity.csv" &
sampler=$!
python3 "$p/large.py" flash:23:3:6500 flash:22:3:4000
bash "$p/large_cpu.sh" 23 22 16 18 20
# Add the remaining sizes and configurations before stopping the sampler.
kill "$sampler"
python3 "$p/paired.py" --collect "$PROTOCOL_RUN_DIR" --out "$PROTOCOL_RUN_DIR/report"
```

The runner takes `configuration:log2_N:trials:minimum_free_MiB`.
See the run log for the measured combinations. MegaZK handles GPU
locking internally and skips the minimum-memory check. Optional
diagnostics belong in a `checks/` subdirectory. The collector refuses
to combine different configurations within a series, requires a fresh
measurement for every point in the previous rate graph and checks
continuity at larger sizes. Partial collections produce tables while
the full graphs wait for complete coverage.
