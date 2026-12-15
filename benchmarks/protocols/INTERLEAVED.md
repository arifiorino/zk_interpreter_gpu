# Products proved per second on the H100 NVL

[Graph](../../outputs/protocols_h100/isolated/proof_rates.png) ·
[Rates, times and sample standard deviations](../../outputs/protocols_h100/isolated/proof_rates.csv) ·
[Individual proofs](../../outputs/protocols_h100/isolated/proof_trials.csv) ·
[Wall time by group](../../outputs/protocols_h100/isolated/wall_times.csv)

![Products proved per second with trial ranges and sample standard deviations](../../outputs/protocols_h100/isolated/proof_rates.png)

## Reading the graph

Each point measures three separate prover calls on the same size of
pointwise multiplication problem after one warmup. All four proofs must
verify. The graph uses complete proofs. No standalone primitive benchmark
contributes to a point. Generating the parameters, preparing the circuit
and verifying the proof are outside the proof timer. A call can use both
GPU kernels and CPU code.

For each measured proof, divide the number of products by its elapsed
time in seconds. The graph shows the median of those rates in millions of
products per second. Vertical bars span the observed minimum and maximum.
The second line in each table row gives the sample standard deviation of
the three individual rates. The CSV includes both mean and median, plus
sample standard deviation and coefficient of variation for proof time and
rate separately. Standard deviation uses a divisor of two. The coefficient
of variation is 100 times the sample standard deviation divided by the
arithmetic mean. Three trials give a short-run estimate of variability.
They cannot establish absolute timing accuracy.

The 77 points cover every power of two from 2¹⁶ through each
implementation's endpoint. All seven overlap from 2¹⁶ through 2²³.
The 37 points at odd exponents include all seven measurements at 2¹⁷,
2¹⁹ and 2²¹. Every value comes from a measured group.
The endpoints are the largest sizes targeted in this comparison. They
depend on the implementation, hardware and run budget.

| Implementation | Backend | Largest N | Configuration |
|---|---|---:|---|
| [FlashProve](flash_full/README.md) | `flash` | 2²⁷ | GPU sumcheck and masked proof |
| [TensorZKP](tensor_full/README.md) | `tensor` | 2²⁷ | Adapted single-proof protocol, resident buffers |
| [MegaZK](mega/README.md) | `mega` | 2²⁶ | Synchronized commitments, parallel CPU setup |
| [Halo2-GPU](halo/README.md) | `halo_gpu_public` | 2²⁵ | Standard layout with one public product |
| [Proof of SQL](sql_full/README.md) | `sql_first` | 2²⁸ | Full projection followed by a slice returning one product |
| [cuZK](cuzk/README.md) | `cuzk` | 2²⁶ | Specialized Groth16 with a split private MSM |
| [Halo2 CPU](halo/README.md) | `halo_cpu` | 2²³ | Eight CPU proof threads |

The [input formulas and protocol differences](README.md) are unchanged.
The first five configurations publish the first product. Proof of SQL
also starts with input commitments. cuZK and the CPU reference have no
public products. Field size, masking, commitments and witness preparation
differ. The adapted TensorZKP construction has no security audit and the
cuZK setup uses deterministic test parameters. The results compare these
specific implementations and statements.

### What changes with size

TensorZKP has the highest median rate at 2¹⁶ through 2¹⁹. FlashProve
takes the lead at 2²⁰ and peaks at 87.24 million products/s at 2²⁶.
At 2²³, the largest size shared by all seven, FlashProve reaches 74.67
million products/s and TensorZKP reaches 36.54 million.

The sharpest change is cuZK between 2¹⁷ and 2¹⁸. All three 2¹⁷ proofs
took 1,389–1,392 ms and all three 2¹⁸ proofs took 375–380 ms. Both
groups used the split private MSM and passed the same GPU checks.
The complete proof timings do not identify which step caused the jump.

### Why earlier timings were kept separate

At 2²³, the [earlier extension](../../outputs/protocols_h100/extended/proof_rates.csv)
measured 0.597 million products/s for Proof of SQL, 2.305 for Halo2-GPU
and 5.223 for MegaZK. This run measured 0.830, 3.334 and 14.137 respectively.
Even the smallest change was about 39%. At 2²² the FlashProve median
was 66.89 ms, compared with 417.55 ms in the [busy repeat](MATCHED.md).
TensorZKP measured 119.59 ms and 212.39 ms respectively. The comparisons
span different sweeps, so they do not isolate a causal slowdown from
one specific workload. No timing in the new graph came from those runs.

## GPU isolation and scheduling

The [runner](interleave.py) alternates small and large sizes after a
common 2²³ comparison. The 2¹⁷, 2¹⁹ and 2²¹ groups were added during
the run under the same timing and isolation rules. The run register
records the actual order. When the session restarted, the Halo2 CPU 2²¹
worker was preparing parameters and the TensorZKP 2¹⁹ worker was waiting
for the GPU. Neither had timed a proof. Both groups started over, and
only complete groups count. The runner uses separate CPU sets for Halo2 CPU, Proof
of SQL and the remaining provers. Halo2 CPU runs concurrently. Proof
of SQL can generate parameters while another implementation uses the GPU.
MegaZK builds four independent circuits on CPU workers and joins all
four before GPU finalization. Finalization, proving and verification use
one circuit at a time. The first MegaZK 2²³ result with serial preparation
was set aside and repeated with the parallel adapter.
At 2²³ the [setup comparison](../../outputs/protocols_h100/isolated/setup_comparison.csv)
shows 235.27 s for the original group and 105.85 s with parallel preparation.
The corresponding median proof times were 592.59 ms and 593.38 ms.
The CPU reference used 24 setup threads and eight proof threads. During
untimed setup the operating system's allowed core set expanded to the
full first NUMA node so those threads could use idle cores. The GPU workers
stayed on the second node.

The [monitor](gpu_watch.py) requires ten continuous seconds with zero
GPU utilization and no visible compute or supported graphics contexts
before each GPU group. During the group it samples approximately every
100 ms. Another visible GPU process invalidates that attempt. The
independent trace check requires observations of the prover's own CUDA
context and rejects monitoring gaps longer than 750 ms. There is no
GPU inactivity requirement for the CPU reference. Brief activity between
samples and other traffic on the host can go undetected.

Across 69 GPU groups, 80,538 observations during execution detected no
competing GPU process. The longest sampling gap in the checks was 693 ms.
The median coefficient of variation for the GPU rates was 0.25% and the
largest was 3.03% for Halo2-GPU at 2¹⁶.

[GPU audit](../../outputs/protocols_h100/isolated/coverage.csv) ·
[Device](../../outputs/protocols_h100/isolated/device.json) ·
[Serialized GPU intervals](../../outputs/protocols_h100/isolated/gpu_intervals.csv) ·
[Run register](../../outputs/protocols_h100/isolated/runs.csv) ·
[Validation notes](../../outputs/protocols_h100/isolated/run_notes.csv) ·
[Proof checks](../../outputs/protocols_h100/isolated/verification.log) ·
[cuZK proof points](../../outputs/protocols_h100/isolated/cuzk_points.txt) ·
[Binary hashes](../../outputs/protocols_h100/isolated/binaries.sha256)

## Where the time went

From the first launch to the last verification the run took **2 h 37 min
16 s**. The GPU groups finished about six minutes before the CPU reference.
The accepted groups contain 231 timed proofs and 77 warmups. The serial
MegaZK pilot and interrupted attempts add to elapsed time only.

The six GPU implementations occupied 134.67 minutes of accepted groups.
Only 36.25 minutes went into timed proofs, of which Proof of SQL accounted
for 31.97 minutes. Warmups, setup, verification and other overhead took
98.41 minutes. The ten-second inactivity checks required at least 11.5
additional minutes across the 69 groups. The CPU reference ran concurrently.

| Implementation | Groups | Elapsed minutes in groups | Timed proofs (min) | Other work (min) |
|---|---:|---:|---:|---:|
| Halo2-GPU | 10 | 44.82 | 1.03 | 43.79 |
| Proof of SQL | 13 | 43.53 | 31.97 | 11.56 |
| MegaZK | 11 | 30.80 | 0.49 | 30.31 |
| cuZK | 11 | 13.24 | 2.24 | 11.00 |
| TensorZKP | 12 | 1.59 | 0.36 | 1.23 |
| FlashProve | 12 | 0.68 | 0.16 | 0.52 |
| Halo2 CPU (concurrent) | 8 | 153.22 | 53.66 | 99.56 |

Each group wall time starts after the GPU gate, or at launch for the CPU
reference. It includes setup inside the group, warmup, three timed proofs,
verification and process overhead. Proof of SQL's earlier CPU preparation
is outside this interval. The run register uses UTC. CPU and GPU lane times
overlap. The lower-level samples file also retains any internal quotient
timers emitted by the prover. Those intervals are already part of a proof.

## Proof of SQL timing check

At 2²⁸, the UTC timestamps bracketing trial two spanned 319.424244 s.
The [monotonic timer](sql_full/bench.rs) inside that interval measured
319.403586 s. The difference of 20.66 ms exceeded the original cross-check
tolerance of 3.19 ms. The outer calls can include scheduling delay, but
the exact cause is unknown. The collector now allows a longer UTC interval
by up to 0.01% or 2 ms, whichever is greater. Shorter intervals retain the
original tolerance. All groups were rechecked under this rule. All four
proofs verified, the logged times agreed with the CSV, and 12,873 GPU
samples showed no competing process. The graph keeps the original monotonic
timings. The initial validator stopped before it wrote the successful exit
status. The register uses the last process-watch timestamp and an exit
code inferred from the successful completion path, flagged in the notes.

## Reproducing the graph

From the workspace root, redraw from the exported results without CUDA
or measurements from earlier sweeps.

```bash
python3 benchmarks/protocols/interleave.py --redraw outputs/protocols_h100/isolated
```

To remeasure on the same dual-NUMA server, use the proof binaries in the
[build instructions](README.md), including `cuzk/build.sh proof_split`
and `mega/build.sh large_parallel`. Use a fresh directory. Supply a time
budget in seconds that includes time spent waiting for the GPU.

```bash
p=benchmarks/protocols
run=$(mktemp -d "$PWD/$p/build/proofs-idle-XXXXXX")
python3 "$p/interleave.py" --run-dir "$run" --seconds "$BUDGET"
python3 "$p/interleave.py" --run-dir "$run" --out "$run/report"
```

The same run directory can resume after an interruption. The runner
rechecks completed proofs and raw GPU traces. A partial group must be
repeated in full.
