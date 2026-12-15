"""Compare complete, verified multiplication proofs on one GPU allocation."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
HISTORY = REPO / "outputs/protocols_h100/isolated/proof_rates.csv"


def run(command):
    start = time.monotonic()
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE)
    if result.returncode:
        raise SystemExit(result.returncode)
    return result.stdout, time.monotonic() - start


def summary(times, products):
    if len(times) != 3 or any(not math.isfinite(ms) or ms <= 0 for ms in times):
        raise ValueError(f"expected three positive proof times, got {times}")
    median_ms = statistics.median(times)
    return {"prove_ms": times, "median_ms": median_ms,
            "million_products_per_second": products / (1000 * median_ms)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-n", type=int, choices=range(16, 28), default=26)
    parser.add_argument("--interpreter", type=Path, default=PROJECT / "target/release/flash_interpreter")
    parser.add_argument("--baseline", type=Path,
                        default=REPO / "benchmarks/protocols/build/flash_full/bench")
    args = parser.parse_args()
    with HISTORY.open() as file:
        historical = next(row for row in csv.DictReader(file)
                          if row["backend"] == "flash" and int(row["log2_n"]) == args.log_n)
    n = 1 << args.log_n
    baseline, baseline_wall = run([args.baseline, "proof", "3", str(args.log_n)])
    samples = list(csv.reader(baseline.splitlines()))
    if any(len(row) != 6 or row[:5] != ["flash", "proof", str(args.log_n), str(args.log_n), str(i)]
           for i, row in enumerate(samples, 1)):
        raise ValueError("unexpected reference prover output")
    baseline_stats = summary([float(row[5]) for row in samples], n)
    output, cli_wall = run([args.interpreter, "benchmark", PROJECT / "mul.protocol",
                           str(args.log_n), "--trials", "3"])
    trials = [json.loads(line) for line in output.splitlines() if line.strip()]
    if any(row["backend"] != "cuda" or row["verified"] is not True or row["trial"] != i
           for i, row in enumerate(trials)):
        raise ValueError("expected verified CUDA trials from the interpreter")
    interpreter_stats = summary([float(row["prove_ms"]) for row in trials], n)
    rate = interpreter_stats["million_products_per_second"]
    inventory = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total",
        "--format=csv,nounits",
    ], text=True)
    report = {
        "utc": datetime.now(timezone.utc).isoformat(), "host": platform.node(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_inventory": list(csv.DictReader(inventory.splitlines(), skipinitialspace=True)),
        "n": n, "untimed_warmups_per_program": 1,
        "historical_h100_nvl_million_products_per_second": float(historical["million_products_per_second"]),
        "baseline_binary_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        "same_device_reference": {**baseline_stats, "wall_s_including_setup_and_verification": baseline_wall},
        "interpreter": {**interpreter_stats, "trials": trials, "wall_s_including_setup_and_verification": cli_wall},
        "throughput_ratio_to_same_device_reference": rate / baseline_stats["million_products_per_second"],
        "throughput_ratio_to_historical_h100_nvl": rate / float(historical["million_products_per_second"]),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
