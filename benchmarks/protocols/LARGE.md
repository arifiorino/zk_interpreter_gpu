# Extended pointwise multiplication benchmarks

For a single sweep with the same number of trials at every point, use the
[latest products per second graph](../../outputs/protocols_h100/isolated/proof_rates.png)
and its [measurement notes](INTERLEAVED.md). The earlier extension below combined
two sweeps under different GPU loads.

[Proof scaling](../../outputs/protocols_h100/extended/proof_scaling.png) ·
[Rates from 2¹⁶ to 2²⁸](../../outputs/protocols_h100/extended/proof_rates.png) ·
[Rates from 2²³ to 2²⁸](../../outputs/protocols_h100/extended/proof_rates_large.png) ·
[Proofs and primitives](../../outputs/protocols_h100/extended/large_latency.png) ·
[Timing tables](../../outputs/protocols_h100/extended/tables.md) ·
[Full range with original 2²² values](../../outputs/protocols_h100/extended/medians.csv) ·
[Large sizes with 2²² repeats](../../outputs/protocols_h100/extended/large_medians.csv)

The [original comparison](README.md) ends at 2²² products on the H100.
The extension doubles N at each step. It also fills gaps in the slower
CPU reference. Every point measures a single proof. All the measured
proofs in a run must pass verification, including a separate warmup.
The timings exclude setup, verification and time waiting for the GPU.

The largest common measurement is **2²³ products** (8,388,608). All seven
implementations completed at least three timed proofs at this size.
The extension includes 134 timed, verified proofs above 2²² across the
seven primary configurations and three variants. FlashProve with GPU
rounds and adapted TensorZKP each ran seven trials per size through 2²⁶.
At that size the medians were 1.589 and 4.693 seconds, respectively.

The endpoints reflect a two-hour budget and available memory. Another
process held about 72,170 MiB on the 95,830 MiB H100 NVL during the
extension, leaving roughly 21–22 GiB for many runs. The device was
still busy when the largest proofs started. At 2²⁷, even the smaller
TensorZKP allocation requires 29,076 MiB and the initial compact
FlashProve commitment would require an estimated 36.28 GiB.
The [memory checks](../../outputs/protocols_h100/extended/deferred.csv)
list sizes skipped before launch. These thresholds include headroom.
A later attempt at the same size can succeed when more memory is free.

![Single proof medians and trial ranges](../../outputs/protocols_h100/extended/proof_scaling.png)

## Reading the charts

The two large-size panels use the remeasured 2²² reference when available.
The original 2²² numbers remain in the left panel and the full-range
spreadsheet. Comparing these measurements illustrates how sensitive the
GPU timings are to concurrent work. For example, across seven additional
proofs with the H100 at 100% utilization just before each run, the 2²²
FlashProve and TensorZKP medians were 417.55 ms and 212.39 ms. Their
earlier medians were 68.47 ms and 120.78 ms. Use the data as latency
estimates for these configurations on a shared node. The percentage
measures how often the device was active. It does not measure throughput.

[Proof rates](../../outputs/protocols_h100/extended/proof_rates.csv) give N
divided by median single-proof latency, in millions of products per second.
These are single-proof rates. Parallel jobs and throughput under batching
were outside the experiment. The 2²⁰ and 2²² CPU reference rows are also
included in the base comparison. Count those samples only once.

The combined rate graph uses the original comparison at 2¹⁶, 2¹⁸, 2²⁰
and 2²². The shaded region covers the later sweep from 2²³ through 2²⁸.
Each line ends at that implementation's largest verified proof. Only
Proof of SQL reached 2²⁸, with one public product from the full projection.
For context, FlashProve measured 61.26 million products per second at 2²²
in the original comparison and 10.04 million in the repeat. TensorZKP
measured 34.73 and 19.75 million respectively.

![Single-proof rates from 2¹⁶ through 2²⁸ products](../../outputs/protocols_h100/extended/proof_rates.png)

![Single-proof rates for the extension and maximum tested sizes](../../outputs/protocols_h100/extended/proof_rates_large.png)

The new [trial file](../../outputs/protocols_h100/extended/samples.csv)
records individual timings. [Ranges by run](../../outputs/protocols_h100/extended/run_summary.csv)
include trial counts. The [run list](../../outputs/protocols_h100/extended/runs.csv)
gives start and end times in UTC and the GPU's free MiB and utilization just
before each GPU handoff. A blank is an unavailable reading. These intervals
include warmups and verification. CPU and interleaved MegaZK intervals also
include setup. The [device trace](../../outputs/protocols_h100/extended/gpu_activity.csv)
samples the whole H100 once per second in local time (UTC−6). It includes
other processes and can miss short peaks.

## What changed at long lengths

The proof graph marks the reduced-memory variants with an asterisk. All
changes run inside the timed proof when they do work for that proof. Each
prover still produces a single proof over the entire requested table.

* [FlashProve](flash_full/README.md) sizes encoder scratch for three rows
  above 2²². The compact 2²⁶ run generates salts in chunks and releases
  encoder workspace before sumcheck. At 2¹⁴, 2²² and 2²³ the two paths
  returned identical proof bytes and consumed identical random draws under
  fixed test coins. The 2²⁶ process recorded 20,753 MiB of CUDA pool usage.
* [TensorZKP](tensor_full/README.md) builds temporary Merkle subtrees in
  chunks above 2²². The compact 2²⁶ run reuses the code buffer for sumcheck
  and recomputes three encodings when opening columns. It requires 14,678 MiB
  of device arrays. The compact and original proof bytes matched at 2²³.
* [Halo2-GPU](halo/README.md) uses a restricted layout at 2²⁴. This circuit
  has no lookups or permutations. The compact layout omits unused storage
  and processes the quotient and MSMs in smaller batches. A paired proof
  test at 2¹⁶ using the same number of batches returned identical verified
  bytes with the standard and compact layouts.
* [MegaZK](mega/README.md) rejected initial proofs at 2²³ and 2²⁴.
  CPU checks of the transforms passed. The GPU and CPU had different
  transcript challenges. The revised build clears the quotient accumulator
  and explicitly waits for asynchronous copies of commitment data to pinned
  host memory before reading it. The wait and clear count toward proving time.
  The native verifier was unchanged. Only successful sweeps appear in charts.
  At 2²⁵ the first process stopped during the lock wait before trial three.
  The [restart option](mega/README.md) rebuilds the circuit for that trial.
  The log retains the interruption, both binary hashes and each verification.
  The restarted worker outlived its parent shell. Its exit code is blank.
  The collector uses the final GPU lock release after verification as its
  end time and requires all three measurements plus the verified warmup.
* [cuZK](cuzk/README.md) uses a smaller scratch arena with bounds checks.
  Initial key setup attempts at 2²³ and 2²⁴ failed with CUDA errors. At 2²³
  the revised layout passed every independent pairing test. At 2²⁴ the
  compact build additionally reuses the quotient scratch space and splits
  the private MSM into 2N and N terms, then adds the two results on device.
  Four smaller test proofs matched all reference coordinates. The 2²⁴
  warmup and all three trials passed [pairing verification](pairing/verify.rs)
  using the [exported points](../../outputs/protocols_h100/extended/cuzk_points.txt).
* [Proof of SQL](sql_full/README.md) uses the same plan and native proof
  code throughout the range. It prepares parameters and input commitments
  before timing, performs sumcheck on eight CPU threads and uses GPU MSMs.
  The full projection followed by `LIMIT 1` reached 2²⁸ products. The three
  verified proofs took 447.10, 445.71 and 438.71 seconds after a separate
  446.47-second warmup. The plan returning all results reached 2²⁶ products
  with a median of 87.73 seconds. It skips the final slice argument.

The [verification records](../../outputs/protocols_h100/extended/verification.log)
include warmups, checks and failed attempts. [GPU intervals](../../outputs/protocols_h100/extended/gpu_intervals.csv)
allow an overlap check between verified runs. GPU contexts can reserve
memory while a driver prepares CPU parameters or waits for its turn. Intervals for MegaZK
include only the portion under the GPU lock. The driver releases the lock
during CPU preprocessing between proofs. A partially completed run is
excluded in full. For example, a private FlashProve run at 2²⁴ stopped
after one measured trial, so the report uses its complete replacement.
The 2²⁵ cuZK primitive run reached the time limit during MSM. Although
its NTT and quotient checks passed, the whole group was excluded. The
last complete cuZK primitive group was 2²⁴. Halo2-GPU and ICICLE completed
both MSM and NTT at 2²⁵. Blitzar completed the host MSM at that size.

## Reproducing the larger workloads

Start with the [base builds](README.md). Run these commands from the
repository root to build the compact and synchronized variants. The
examples below illustrate individual workloads. The run list gives the
configuration, length exponent and trial count for each measurement.

```bash
p=benchmarks/protocols
bash "$p/cuzk/build.sh" proof_large
bash "$p/cuzk/build.sh" proof_split
bash "$p/halo/build_compact.sh"
bash "$p/flash_full/build.sh" compact
bash "$p/mega/build.sh" large_sync
python3 "$p/large.py" flash:23:7:6500 tensor:23:7:7300
python3 "$p/large.py" halo_gpu_public:23:5:20000 sql_first:23:5:10000 sql:23:3:10000
python3 "$p/large.py" ntt:23:5:6000 msm:23:5:7000 coset:23:5:3000
python3 "$p/large.py" cuzk_ops:23:5:5000 mega_ops:23:5:4000
python3 "$p/large.py" ntt:25:5:18000 msm:25:5:16200 coset:25:5:6400 mega_ops:25:5:6500 cuzk_ops:25:5:12500
python3 "$p/large.py" mega_sync:23:3:0 cuzk:23:5:13900 halo_compact:24:3:21500
python3 "$p/large.py" mega_sync:24:3:0 cuzk_split:24:3:21600 mega_sync:25:3:0
python3 "$p/large.py" sql_first:26:5:15500 sql_first:27:3:16000 sql_first:28:3:16000
python3 "$p/large.py" flash_compact:26:7:21700 tensor_compact:26:7:17000
bash "$p/large_cpu.sh" 20 22 23
```

Each argument to [large.py](large.py) gives the configuration, log₂(N),
number of timed trials and minimum free GPU memory in MiB, separated by
colons. Set `WAIT_FREE` in seconds to wait for memory. The runner serializes
GPU work with a shared `GPU_LOCK`. The cuZK split check needs the
base build's `build/cuzk/proof.log` with the 2¹⁴ reference points. The large MegaZK adapter takes that
lock internally on each trial after building the circuit, bypassing
the generic free-memory threshold and wait. Check available memory before
launching that variant. SQL and Halo2 can prepare CPU parameters concurrently. The adapters are described in
[FlashProve](flash_full/README.md), [TensorZKP](tensor_full/README.md),
[Proof of SQL](sql_full/README.md), [Halo2](halo/README.md),
[cuZK](cuzk/README.md) and [MegaZK](mega/README.md). See also the
[BN254 primitive](primitives/README.md) and [coset transform](flash/README.md)
instructions.

To collect new runs, save a GPU activity log as shown below for the duration
of the sweep. The collector reads completed run directories under
`benchmarks/protocols/build/large/`, validates proof and primitive evidence,
and excludes failed runs. Keep different experiments in distinct build
directories. Each successful invocation is treated as an additional sample
set. The supplied CSVs and logs suffice to regenerate the plots without
CUDA or access to the build directory.

```bash
mkdir -p benchmarks/protocols/build/large
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,clocks.sm,power.draw,temperature.gpu \
    --format=csv,nounits -l 1 > benchmarks/protocols/build/large/activity.csv
# Stop monitoring when all runs are complete.
python3 benchmarks/protocols/report.py --collect
python3 benchmarks/protocols/scale_report.py --collect
# Redraw from saved outputs only.
python3 benchmarks/protocols/report.py
python3 benchmarks/protocols/scale_report.py
```
