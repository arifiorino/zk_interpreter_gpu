"""Compare direct H100 reruns with the earlier controls without pooling sweeps."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re
from statistics import mean, median, stdev

from plot import PRIMARY, STYLE, INK, SUB, rule
from report import OUT, write
from scale_report import collect, intervals, iso, read_samples, validate
from scale_plot import RATE_NAMES, rate_overview
import matplotlib.pyplot as plt


def collect_contexts(build, dest):
    """Record compute contexts, including waiting provers, without publishing PIDs."""
    observations = []
    for trace in build.glob("contexts*.csv"):
        with trace.open() as file:
            for row in csv.DictReader(file):
                observations.append((row["timestamp_utc"], row["util_pct"], row["used_mib"],
                                     row["free_mib"], row["compute_pids"].split()))
    if not observations:
        return
    labels = {}
    rows = []
    for stamp, util, used, free, pids in sorted(observations):
        names = [labels.setdefault(pid, f"p{len(labels)+1}") for pid in pids]
        rows.append((stamp, util, used, free, len(names), " ".join(names)))
    write(dest / "gpu_contexts.csv", ["timestamp_utc", "util_pct", "used_mib", "free_mib",
                                     "compute_processes", "process_labels"], rows)


def read_runs(dest):
    with (dest / "runs.csv").open() as file:
        runs = {r["id"]: r for r in csv.DictReader(file)
                if r["status"] in ("verified", "control")}
    logs = dict(re.findall(
        r"^\[(\S+)\] (?:verified|control)\n(.*?)(?=^\[\S+\] (?:verified|control|excluded|incomplete)|\Z)",
        (dest / "verification.log").read_text(), re.MULTILINE | re.DOTALL))
    raw = defaultdict(list)
    for job, row in read_samples(dest / "samples.csv"):
        raw[job].append(row)
    assert raw.keys() == runs.keys() == logs.keys()
    results = {}
    points = []
    for job, r in runs.items():
        kind, k = r["configuration"], int(r["log2_n"])
        assert r["exit_code"] == "0" and int(r["trials_requested"]) == 3
        validate(kind, k, 3, raw[job], logs[job])
        points.extend(s for s in logs[job].splitlines() if s.startswith("points "))
        ts = [t for _, t in sorted((rep, t) for b, op, n, d, rep, t in raw[job] if op == "proof")]
        key = raw[job][0][0], k, r["status"]
        assert len(ts) == 3 and key not in results
        results[key] = (kind, ts)
    assert points == (dest / "cuzk_points.txt").read_text().splitlines()
    windows = intervals(runs, logs)
    write(dest / "gpu_intervals.csv", ["id", "start_utc", "end_utc"],
          ([name, iso(a), iso(b)] for a, b, name in windows))
    return results


def proof_rates(data, prior, dest, *, checked=False):
    """Require fresh coverage of the previous graph, plus any verified extensions."""
    if checked:
        # The interleaved runner has already checked its full, independent schedule.
        expected = {(b, k) for b, k, status in data if status == "verified"}
    else:
        expected = {(b, int(col[2:-3])) for b in PRIMARY for col, value in prior[b].items()
                    if col.startswith("2^") and col.endswith("_ms") and value and int(col[2:-3]) >= 16}
    previous_max = {b: max(k for name, k in expected if name == b) for b in PRIMARY}
    configurations = {}
    series = {}
    rows = []
    trials = []
    for (b, k, status), (kind, ts) in sorted(data.items()):
        if status != "verified":
            continue
        if b not in PRIMARY or configurations.setdefault(b, kind) != kind:
            raise ValueError(f"Unexpected configuration {kind} for {b} at 2^{k}")
        if k > previous_max[b]:
            expected.update((b, size) for size in range(previous_max[b]+1, k+1))
        elif (b, k) not in expected:
            raise ValueError(f"Unexpected size 2^{k} for {b}")
        values = [2**k / (1000 * t) for t in ts]
        series[b, "proof", k] = values
        row = [b, k, 2**k, kind, len(ts), median(ts), median(values), min(values), max(values)]
        if checked:
            row += [mean(ts), stdev(ts), 100*stdev(ts)/mean(ts),
                    mean(values), stdev(values), 100*stdev(values)/mean(values)]
            trials.extend([b, k, 2**k, kind, i, t, rate]
                          for i, (t, rate) in enumerate(zip(ts, values), 1))
        rows.append(row)
    extra = []
    if checked:
        extra = ["mean_ms", "sample_sd_ms", "time_cv_pct", "mean_million_per_second",
                 "sample_sd_million_per_second", "rate_cv_pct"]
        write(dest/"proof_trials.csv", ["backend", "log2_n", "n", "configuration", "rep",
              "proof_ms", "million_products_per_second"], trials)
    write(dest/"proof_rates.csv", ["backend", "log2_n", "n", "configuration", "trials", "median_ms",
          "million_products_per_second", "min_million_per_second", "max_million_per_second"] + extra, rows)
    if len(series) < len(expected):
        if (dest / "proof_rates.png").exists():
            raise ValueError("Incomplete campaign. Use a fresh output directory to avoid a stale graph.")
        print(f"{len(series)} of {len(expected)} points verified. Full graph pending.")
        return
    ks = sorted({k for b, k in expected})
    rate_overview({key: median(ts) for key, ts in series.items()}, ks,
                  dest / "proof_rates.png", set(), trials=series, checked=checked)


def chart(pairs, path):
    fig = plt.figure(figsize=(13.6, 6.3), dpi=150)
    fig.text(.05, .905, "Pointwise multiplication on the shared H100 server", fontsize=22,
             weight="bold", color=INK)
    fig.text(.052, .847, "Median time per verified proof    /    Each new measurement uses three trials after one warmup",
             fontsize=12, color=SUB)
    rule(fig, .81)
    cols = [.055, .342, .457, .566, .683, .812, .946]
    for x, label in zip(cols, ["Implementation", "Earlier 2²²", "New 2²²", "Earlier 2²³", "New 2²³", "New 2²² rate", "New 2²³ rate"]):
        fig.text(x, .746, label, ha="left" if x == cols[0] else "right", weight="bold", color=SUB, fontsize=11)
    rule(fig, .717)
    for i, (b, old22, a, old23, c) in enumerate(pairs):
        label, color, marker, _ = STYLE[b]
        y = .661 - i * .072
        fig.add_artist(plt.Line2D([.062], [y], color=color, marker=marker, ms=8))
        fig.text(.077, y, RATE_NAMES.get(b, label), va="center", color=INK, fontsize=11)
        values = [f"{t:,.1f} ms" for t in (old22, a, old23, c)]
        values += [f"{2**k / (1000*t):.3f} M/s" for k, t in [(22, a), (23, c)]]
        for x, value in zip(cols[1:], values):
            fig.text(x, y, value, ha="right", va="center", color=INK, fontsize=11)
    rule(fig, .174)
    fig.text(.052, .115, "Rates are millions of products per second. Both new columns use the same prover configuration within each row.", fontsize=10.5, color=SUB)
    fig.text(.052, .064, "GPU load varied. Earlier times are for reference. The new cuZK runs split the private MSM, and MegaZK uses synchronized commitments.",
             fontsize=10, color=SUB)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--out", type=Path, default=OUT/"matched")
    args = parser.parse_args()
    dest = args.out
    if args.collect:
        dest.mkdir(parents=True, exist_ok=True)
        collect(args.collect, dest, include_checks=True)
        collect_contexts(args.collect, dest)
    data = read_runs(dest)
    with (OUT / "extended/medians.csv").open() as file:
        prior = {r["backend"]: r for r in csv.DictReader(file) if r["operation"] == "proof"}
    records, pairs = [], []
    for (b, k, status), (kind, ts) in sorted(data.items()):
        ms = median(ts)
        previous = prior[b].get(f"2^{k}_ms")
        old = float(previous) if previous else None
        records.append([b, k, status, kind, len(ts), ms, min(ts), max(ts),
                        f"{2**k/(1000*ms):.6f}", old, f"{ms/old:.6f}" if old else ""])
    for b in PRIMARY:
        if all((b, k, "verified") in data for k in (22, 23)):
            (a, x), (c, y) = [data[b, k, "verified"] for k in (22, 23)]
            assert a == c
            pairs.append((b, float(prior[b]["2^22_ms"]), median(x), float(prior[b]["2^23_ms"]), median(y)))
    write(dest/"comparison.csv", ["backend", "log2_n", "status", "configuration", "trials",
          "median_ms", "min_ms", "max_ms", "million_products_per_second", "previous_ms",
          "new_over_previous_ms"], records)
    if pairs:
        chart(pairs, dest/"comparison.png")
    proof_rates(data, prior, dest)
    print(f"Checked {3*len(data)} measured proofs and {len(data)} warmups, {len(pairs)} complete pairs")


if __name__ == "__main__":
    main()
