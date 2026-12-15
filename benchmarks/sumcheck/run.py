"""Run verified H100 provers sequentially and save timings in milliseconds."""

import argparse
import csv
import math
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIZES = range(10, 23)
REPS = range(1, 10)
SERIES = {
    "flash": ("flash_resident", "flash_host"),
    "tensor": ("tensor_resident", "tensor_host"),
    "blitzar": ("blitzar_host",),
}


def gpu_snapshot():
    fields = "name,driver_version,memory.total,memory.used,utilization.gpu,clocks.current.sm,power.draw"
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv"], text=True
    )
    if len(info.splitlines()) != 2 or "H100" not in info:
        raise RuntimeError("Expected a single visible H100. Check the GPU allocation.")
    return info


def check_samples(output, series):
    values = {}
    for row in csv.reader(output.splitlines()):
        label, k, rep, ms = row
        key = (label, int(k), int(rep))
        duration = float(ms)
        if key in values or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid sample {row}")
        values[key] = duration
    expected = {(label, k, rep) for k in SIZES for label in series for rep in REPS}
    if values.keys() != expected:
        raise ValueError(f"Unexpected or missing samples {expected ^ values.keys()}")
    if len(series) == 2:
        resident, host = series
        for k in SIZES:
            for rep in REPS:
                if values[resident, k, rep] > values[host, k, rep]:
                    raise ValueError(f"Host interval shorter than resident interval at {k}, {rep}")
    return values


def write_results(out, values, labels):
    with (out / "samples.csv").open("w", newline="") as raw, \
         (out / "summary.csv").open("w", newline="") as stats, \
         (out / "medians.csv").open("w", newline="") as med:
        samples, summary, medians = (csv.writer(f, lineterminator="\n") for f in (raw, stats, med))
        samples.writerow(["series", "log2_n", "n", "rep", "ms"])
        summary.writerow(["series", "log2_n", "n", "trials", "min_ms", "p25_ms",
                          "median_ms", "p75_ms", "max_ms"])
        medians.writerow(["log2_n", "n"] + [s + "_ms" for s in labels])
        for k in SIZES:
            row = [k, 1 << k]
            for label in labels:
                x = [values[label, k, rep] for rep in REPS]
                for rep, ms in zip(REPS, x):
                    samples.writerow([label, k, 1 << k, rep, f"{ms:.6f}"])
                q = statistics.quantiles(x, n=4, method="inclusive")
                summary.writerow([label, k, 1 << k, len(x)] +
                                 [f"{v:.6f}" for v in (min(x), *q, max(x))])
                row.append(f"{q[1]:.6f}")
            medians.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory to receive CSV files and run log")
    parser.add_argument("--native-only", action="store_true", help="omit standalone Blitzar")
    args = parser.parse_args()
    programs = ["flash", "tensor"] if args.native_only else list(SERIES)
    args.out.mkdir(parents=True)
    values = {}
    start = time.monotonic()
    with (args.out / "run.log").open("w") as log:
        def record(message):
            print(message.rstrip(), file=log, flush=True)
            print(message.rstrip(), file=sys.stderr, flush=True)

        record("Two warmups, nine trials per size. Timings use synchronized wall clock.")
        for name in programs:
            record(f"{datetime.now(timezone.utc).isoformat()} before {name}")
            record(gpu_snapshot())
            run = subprocess.run([ROOT / "build" / name], text=True, capture_output=True, timeout=150)
            record(run.stderr)
            run.check_returncode()
            values.update(check_samples(run.stdout, SERIES[name]))
            record(f"{datetime.now(timezone.utc).isoformat()} after {name}")
            record(gpu_snapshot())
        record(f"Elapsed {time.monotonic() - start:.2f} s including setup and verification")
    labels = [s for name in programs for s in SERIES[name]]
    write_results(args.out, values, sorted(labels, key=lambda s: s.endswith("_host")))
    print((args.out / "medians.csv").read_text(), end="")


if __name__ == "__main__":
    main()
