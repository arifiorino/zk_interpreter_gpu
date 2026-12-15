"""Check the trial matrix and make tables. Default input is the saved CSV."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import argparse
import csv
import math
import re
import subprocess

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs/protocols_h100"
K = tuple(range(10, 23, 2))
FILES = ("primitives/msm", "primitives/ntt", "primitives/flash",
         "halo/gpu", "halo/gpu_public", "halo/cpu", "halo/ntt", "halo/msm",
         "halo/mul", "halo/bare_quotient", "cuzk/cuzk", "cuzk/proof",
         "mega/proof", "mega/primitives")
ADDED = {
    "flash": "flash_full/proof",
    "flash_native": "flash_full/native",
    "tensor": "tensor_full/proof",
    "sql": "sql_full/proof",
    "sql_first": "sql_full/proof_first",
}
# Each comparison has three trials. Preserve the two earlier sweeps as
# sensitivity data, keeping them separate from the matched comparison.
EXTRA = {"final/" + b: (b, 0, 3) for b in ADDED}
EXTRA.update({base + suffix: (b, offset, count) for b, base in ADDED.items()
              for suffix, offset, count in [("", 3, 3), ("9", 6, 9)]})
FILES += tuple(EXTRA)
LABELS = {
    "halo_gpu_public": "Halo2-GPU, one public product",
    "mega": "MegaZK",
    "flash": "FlashProve",
    "tensor": "TensorZKP, adapted",
    "sql_first": "Proof of SQL, one public product",
    "sql": "Proof of SQL, all products returned",
    "flash_native": "FlashProve, original product example",
    "halo_gpu": "Halo2-GPU",
    "halo_cpu": "Halo2, CPU",
    "cuzk": "cuZK",
    "icicle": "ICICLE",
    "blitzar": "Blitzar",
}
OPS = {
    "proof": "Proof generation",
    "quotient": "Quotient stage within the proof",
    "bare_quotient": "Isolated multiplication quotient",
    "mul": "Elementwise multiplication",
    "msm": "MSM with inputs resident",
    "msm_host": "MSM from host memory",
    "ntt": "Forward NTT with inputs resident",
    "ntt_host": "Forward NTT from host memory",
    "coset_ntt": "Forward coset NTT with inputs resident",
    "coset_ntt_host": "Forward coset NTT from host memory",
}
HEADER = ["backend", "operation", "log2_n", "n", "log2_domain", "domain_size"]


def write(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def cpu_extensions(build):
    """Include the later verified CPU runs for the two originally missing sizes."""
    for k in (20,22):
        matches = []
        for job in sorted((build/"large").glob(f"halo_cpu-{k}.*")):
            if (job/"end").exists() and (job/"end").read_text().split()[0]=="0":
                matches.append(job)
        if not matches:
            continue
        job=matches[0]
        from scale_report import validate
        with (job/"data.csv").open() as f:
            rows=[(b,op,int(power),int(d),int(r),float(t)) for b,op,power,d,r,t in csv.reader(f)]
        log=(job/"verify.log").read_text()
        validate("halo_cpu",k,3,rows,log)
        yield rows,log


def load_samples(build, out):
    if build:
        for rows,_ in cpu_extensions(build):
            yield from rows
        for name in FILES:
            with (build / (name + ".csv")).open() as f:
                checked = verified_trials(build, name) if name in EXTRA else {}
                for backend, op, k, domain, trial, ms in csv.reader(f):
                    trial = int(trial)
                    if name in EXTRA:
                        b, offset, count = EXTRA[name]
                        if (b, "proof") != (backend, op) or not 1 <= trial <= count:
                            raise ValueError(f"Unexpected row in {name}")
                        if abs(checked.pop((int(k), trial)) - float(ms)) > 1e-6:
                            raise ValueError(f"Sample and verification log disagree in {name}")
                        trial += offset
                    # The cuZK QAP quotient was run separately from its proof.
                    if backend == "cuzk" and op == "quotient":
                        op = "bare_quotient"
                    yield backend, op, int(k), int(domain), int(trial), float(ms)
                if checked:
                    raise ValueError(f"Missing CSV records in {name}")
    else:
        for filename in ("samples.csv", "sensitivity_samples.csv"):
            with (out / filename).open() as f:
                for rec in csv.DictReader(f):
                    k, d = int(rec["log2_n"]), int(rec["log2_domain"])
                    assert 2**k == int(rec["n"]) and 2**d == int(rec["domain_size"])
                    offset = {"comparison": 0, "initial": 3, "repeat": 6}[rec.get("sweep", "comparison")]
                    yield rec["backend"], rec["operation"], k, d, int(rec["rep"])+offset, float(rec["ms"])


def verified_trials(build, name):
    """Require one verified proof per trial, including the discarded warmup."""
    log = (build / (name + ".log")).read_text()
    backend, _, count = EXTRA[name]
    times = {}
    for k, rep, ms in re.findall(r"2\^(\d+) rep (\d+) verified [^\n]*?([\d.]+) ms", log):
        key = int(k), int(rep)
        if key in times:
            raise ValueError(f"Duplicate trial in {name}")
        times[key] = float(ms)
    if set(times) != {(k, i) for k in K for i in range(count + 1)}:
        raise ValueError(f"Missing verification evidence in {name}")
    for k in K:
        if f"2^{k} rejected" not in log:
            raise ValueError(f"No negative test in {backend} at 2^{k}")
        del times[k, 0]
    return times


def check(rows):
    groups = defaultdict(dict)
    for b, op, k, d, rep, ms in rows:
        assert b in LABELS and op in OPS and k in K and math.isfinite(ms) and ms > 0
        expected = k
        if op in ("proof", "quotient"):
            if b.startswith("halo"):
                expected += 1
            elif b == "mega":
                expected = max(10, k - 4)
        assert d == expected, (b, op, k, d, expected)
        group = groups[b, op, k, d]
        assert rep not in group, (b, op, k, rep)
        group[rep] = ms

    # Require every expected size and operation. A failed trial cannot silently
    # shorten a sweep or leave an unpaired proof/quotient record.
    matrix = {
        "halo_cpu": "proof quotient mul bare_quotient msm ntt",
        "halo_gpu": "proof quotient mul bare_quotient msm msm_host ntt ntt_host",
        "halo_gpu_public": "proof quotient",
        "mega": "proof quotient mul bare_quotient ntt ntt_host",
        "cuzk": "proof bare_quotient msm ntt",
        "icicle": "mul bare_quotient msm msm_host ntt ntt_host",
        "blitzar": "msm_host",
        "flash": "proof coset_ntt coset_ntt_host",
        "flash_native": "proof",
        "tensor": "proof",
        "sql": "proof",
        "sql_first": "proof",
    }
    wanted = {(b, op, k) for b, ops in matrix.items() for op in ops.split() for k in K
              if not (b == "halo_cpu" and op in ("proof", "quotient") and k > 18
                      and ("halo_cpu","proof",k,k+1) not in groups)}
    actual = {(b, op, k) for b, op, k, _ in groups}
    if actual != wanted:
        raise ValueError(f"Missing {wanted-actual}, unexpected {actual-wanted}")
    for (b, op, k, d), trials in groups.items():
        count = 3 if op in ("proof", "quotient") or (b, op) == ("cuzk", "bare_quotient") else 5
        if b in ADDED and op == "proof":
            count = 15
        assert set(trials) == set(range(1, count + 1)), (b, op, k, trials)
        if op == "quotient":
            for rep, t in trials.items():
                assert t < groups[b, "proof", k, d][rep]
    return groups


def collect_log(build, out):
    lines = []
    for name in (*FILES, "flash_full/crosscheck", "tensor_full/pcs_test_shared"):
        lines.append(f"\n[{name}]")
        with (build / (name + ".log")).open(errors="replace") as log:
            for line in log:
                if ("verified" in line.lower() or "rejected" in line or "GPU NVIDIA" in line) and len(line) < 300:
                    lines.append(line.rstrip())
    for _,log in cpu_extensions(build):
        lines.extend(["", "[halo_cpu extended reference]", log.rstrip()])
    if "cuzk/proof" in FILES:
        log = (build / "cuzk/proof.log").read_text()
        points = "".join(line for line in log.splitlines(keepends=True) if line.startswith("points "))
        checked = subprocess.run([build / "pairing/release/check-cuzk-proof"], input=points,
                                 text=True, capture_output=True, check=True)
        # All coordinates are valid curve points. A swapped C must fail
        # specifically at the pairing equation, before the coverage check.
        subset = [line.split() for line in points.splitlines() if line.startswith("points 10 ")]
        subset[0][9:11] = subset[1][9:11]
        corrupted = "\n".join(" ".join(row) for row in subset)
        rejected = subprocess.run([build / "pairing/release/check-cuzk-proof", "10"],
                                  input=corrupted, text=True, capture_output=True)
        if rejected.returncode == 0 or "bad Groth16 pairing" not in rejected.stderr:
            raise ValueError("cuZK negative pairing test failed")
        lines.extend(["", "[cuZK independent pairing check]", checked.stdout.rstrip(),
                      "Rejected a proof with the C point from a different trial."])
        (out / "cuzk_points.txt").write_text(points)
    (out / "verification.log").write_text("\n".join(lines).strip() + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, nargs="?", const=HERE / "build",
                        help="read the raw benchmark CSVs and verification logs")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    groups = check(load_samples(args.collect, out))
    out.mkdir(parents=True, exist_ok=True)
    samples, sensitivity, summary, medians, sweeps = [], [], [], {}, []
    for (b, op, k, d), trials in sorted(groups.items()):
        key = [b, op, k, 2**k, d, 2**d]
        if op == "proof" and b in ADDED:
            for tag, offset, count in (("initial", 3, 3), ("repeat", 6, 9)):
                part = [trials[offset+i] for i in range(1, count+1)]
                sensitivity.extend(key + [tag, i, f"{t:.6f}"] for i,t in enumerate(part, 1))
                sweeps.append([b, k, 2**k, tag, count,
                               *(f"{v:.6f}" for v in (median(part), min(part), max(part)))])
            trials = {i: trials[i] for i in (1, 2, 3)}
        samples.extend(key + [i, f"{t:.6f}"] for i, t in sorted(trials.items()))
        vals = list(trials.values())
        summary.append(key + [len(vals), *(f"{v:.6f}" for v in (median(vals), min(vals), max(vals)))])
        medians[b, op, k] = median(vals)
        if op == "proof":
            sweeps.append([b, k, 2**k, "comparison", len(vals),
                           *(f"{v:.6f}" for v in (median(vals), min(vals), max(vals)))])
    if args.collect:
        collect_log(args.collect, out)
        write(out / "samples.csv", HEADER + ["rep", "ms"], samples)
        write(out / "sensitivity_samples.csv", HEADER + ["sweep", "rep", "ms"], sensitivity)
        (out / "comparison_intervals_utc.txt").write_text((args.collect / "final/intervals.txt").read_text())
    write(out / "summary.csv", HEADER + ["trials", "median_ms", "min_ms", "max_ms"], summary)
    write(out / "proof_sweeps.csv", ["backend", "log2_n", "n", "sweep", "trials",
                                     "median_ms", "min_ms", "max_ms"], sweeps)
    table = []
    for op in OPS:
        for b in LABELS:
            if (b, op, 10) in medians:
                table.append([op, b] + [f"{medians[b, op, k]:.6f}" if (b, op, k) in medians else "" for k in K])
    write(out / "medians.csv", ["operation", "backend"] + [f"2^{k}_ms" for k in K], table)
    lines = ["# Median milliseconds per call", "",
             "Each column gives the number of products, scalars or field elements. "
             "A dash marks an unmeasured size. [Methods and limitations](../../benchmarks/protocols/README.md)", ""]
    for op, title in OPS.items():
        lines.extend(["## " + title, "", "| Implementation | " + " | ".join(f"2^{k}" for k in K) + " |",
                      "|---|" + "---:|" * len(K)])
        for operation, backend, *values in table:
            if op != operation:
                continue
            label = LABELS[backend]
            if op in ("proof", "quotient"):
                label = {"cuzk": "cuZK, specialized Groth16", "mega": "MegaZK, one public product",
                         "tensor": "TensorZKP, adapted, one public product",
                         "flash": "FlashProve, GPU sumcheck, one public product",
                         "halo_gpu": "Halo2-GPU, no public products",
                         "halo_cpu": "Halo2, CPU, no public products"}.get(backend, label)
            numbers = [f"{float(v):.4f}" if v else "—" for v in values]
            lines.append("| " + label + " | " + " | ".join(numbers) + " |")
        lines.append("")
    (out / "tables.md").write_text("\n".join(lines))
    print(f"Checked {len(samples)} comparison samples in {len(summary)} groups "
          f"and {len(sensitivity)} sensitivity samples")
    from plot import plot, proof_plot
    plot(medians, out / "latency.png")
    proof_plot(medians, out / "proof_generation.png")


if __name__ == "__main__":
    main()
