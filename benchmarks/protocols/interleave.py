"""Interleave proof sizes and reject GPU trials with a competing context.

Run on the dual-NUMA H100 server with --run-dir and --seconds. Workers use
disjoint CPU sets. Proof of SQL can prepare parameters before its GPU turn.
Reusing a run directory resumes only groups with a complete audit.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from gpu_watch import Watch, Contention, audit
from large import BUILD, LOCK, invocation
from paired import read_runs, proof_rates
from report import write
from scale_report import collect, verified_rows


MAXIMA = dict(flash=27, tensor=27, mega_sync=26, halo_gpu_public=25,
              cuzk_split=26, sql_first=28, halo_cpu=23)


class IncompleteTrace(ValueError):
    """A proof finished but its GPU isolation could not be checked."""


def order(kind):
    """Start with the common pilot, then alternate between small and large."""
    sizes = [k for k in range(16, MAXIMA[kind]+1) if k != 23]
    yield 23
    while sizes:
        yield sizes.pop(0)
        if sizes:
            yield sizes.pop()


def schedule(kinds):
    plans = {name: list(order(name)) for name in kinds}
    for i in range(max(map(len, plans.values()))):
        for kind, sizes in plans.items():
            if i < len(sizes):
                yield kind, sizes[i]


def cpu_sets():
    """Separate the CPU reference, SQL and other GPU workers on this host."""
    allowed = os.sched_getaffinity(0)
    nodes = []
    for node in (0, 1):
        root = Path(f"/sys/devices/system/node/node{node}")
        cpus = {int(p.name[3:]) for p in root.glob("cpu[0-9]*")}
        nodes.append(sorted(allowed & cpus))
    if len(nodes[0]) < 24 or len(nodes[1]) < 48:
        raise RuntimeError("Expected ≥24 node-0 CPUs and 48 node-1 CPUs")
    # The CPU reference uses 24 setup threads and eight proof threads. Let
    # them move around the full node, separate from both GPU worker pools.
    return nodes[0], nodes[1][:24], nodes[1][24:48]


def check(job, kind, k):
    log = (job / "verify.log").read_text()
    verified_rows(job, kind, k, 3, log)
    if kind == "mega_sync" and f"MegaZK parallel CPU setup k={k} circuits=4 " not in log:
        raise ValueError(f"{job.name} did not use four independently prepared circuits")
    if kind == "halo_cpu":
        return None
    pid, start, end = (job / "watched").read_text().split()
    try:
        info = audit(job / "nvml.csv", expected_pid=int(pid))
    except ValueError as exc:
        raise IncompleteTrace(str(exc)) from exc
    first, last = (datetime.fromisoformat(info[key]).timestamp()
                   for key in ("start_utc", "end_utc"))
    if abs(first-float(start)) > .75 or abs(last-float(end)) > .75:
        raise IncompleteTrace(f"GPU samples do not span {job.name}")
    return info


@contextmanager
def worker(job, kind, k, cpus, deadline):
    program, env = invocation(kind, str(k), "3")
    if kind == "mega_sync":
        program[0] = "mega/mega_large_parallel"
        env.pop("PLONKY2_GPU_DUMP_DIR", None)
    cpu_list = ",".join(map(str, cpus))
    (job / "cores").write_text(cpu_list)
    with (job/"data.csv").open("w") as dat, (job/"verify.log").open("w") as err, \
            (job/"gate").open("a") as gate:
        proc = None

        def spawn():
            nonlocal proc
            proc = subprocess.Popen(["taskset", "-c", cpu_list, *program], cwd=BUILD,
                                    env=env, stdout=dat, stderr=err)
            return proc

        try:
            if kind == "sql_first":
                fcntl.flock(gate, fcntl.LOCK_EX)
                env["GPU_LOCK"] = str(job / "gate")
                spawn()
                while "setup took" not in (job/"verify.log").read_text():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("SQL setup budget expired")
                    if proc.poll() is not None:
                        raise RuntimeError(f"{job.name} failed during SQL setup")
                    time.sleep(.25)

            def launch():
                if proc is None:
                    return spawn()
                fcntl.flock(gate, fcntl.LOCK_UN)
                return proc

            def finish(status):
                if status == 0 and kind == "cuzk_split":
                    with (job/"verify.log").open() as src:
                        status = subprocess.run(["pairing/release/check-cuzk-proof", str(k),
                                                 str(k), "3"], cwd=BUILD, stdin=src,
                                                stdout=err, stderr=err).returncode
                if status:
                    raise RuntimeError(f"{job.name} exited {status}")

            yield launch, finish
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                proc.wait()


def trial(root, kind, k, cpus, deadline):
    job = Path(tempfile.mkdtemp(prefix=f"{kind}-{k}.", dir=root))
    print(datetime.now().isoformat(), "preparing", job.name, flush=True)
    with worker(job, kind, k, cpus, deadline) as (launch, finish):
        if kind == "halo_cpu":
            (job/"start").write_text(f"{kind} {k} 3 {time.time()} 0\n")
            finish(launch().wait(timeout=deadline-time.monotonic()))
        else:
            with open(LOCK, "a") as lock, Watch(job/"nvml.csv") as monitor:
                (job / "device.json").write_text(json.dumps(monitor.device))
                # Wait without reserving a busy GPU or blocking another runner.
                monitor.idle(timeout=deadline-time.monotonic(), quiet_seconds=.5)
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("GPU acquisition budget expired")
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(.25)
                # Do not hold the lock for long if another process initialized
                # a GPU context between the initial idle check and acquisition.
                try:
                    free, util = monitor.idle(timeout=min(13, deadline-time.monotonic()), quiet_seconds=10)
                except TimeoutError as exc:
                    raise Contention("GPU did not stay idle before launch") from exc
                (job/"start").write_text(f"{kind} {k} 3 {time.time()} {free} {util}\n")
                start = time.time()
                proc = launch()
                status = monitor.watch(proc, deadline=deadline)
                (job/"watched").write_text(f"{proc.pid} {start} {time.time()}\n")
                (job/"process_status").write_text(f"{status}\n")
                finish(status)
    check(job, kind, k)
    (job/"end").write_text(f"0 {time.time()}\n")
    print(datetime.now().isoformat(), "accepted", job.name, flush=True)


def accepted(root):
    jobs = {}
    devices = set()
    bindings = {}
    for path in root.glob("*/end"):
        job = path.parent
        kind, exponent, count, *_ = (job/"start").read_text().split()
        key = kind, int(exponent)
        if count != "3" or key in jobs or path.read_text().split()[0] != "0":
            raise ValueError(f"Unexpected group {job}")
        lane = kind if kind in ("halo_cpu", "sql_first") else "gpu"
        cpus = set(map(int, (job/"cores").read_text().split(",")))
        if len(cpus) < 24 or cpus != bindings.setdefault(lane, cpus):
            raise ValueError(f"CPU affinity changed for {job}")
        if any(cpus & mask for other, mask in bindings.items() if other != lane):
            raise ValueError(f"Overlapping CPU pools for {job}")
        info = check(job, *key)
        if info:
            devices.add(json.loads((job/"device.json").read_text())["uuid"])
        jobs[key] = (job, info)
    if len(devices) > 1:
        raise ValueError("Different GPUs in one campaign")
    return jobs


def render(dest):
    """Regenerate the proof-rate chart solely from this run's saved evidence."""
    data = read_runs(dest)
    with (dest/"runs.csv").open() as file:
        runs = {row["id"]: row for row in csv.DictReader(file) if row["status"] == "verified"}
    with (dest/"coverage.csv").open() as file:
        traces = {row["id"]: row for row in csv.DictReader(file)}
    if traces.keys() != {key for key, row in runs.items() if row["configuration"] != "halo_cpu"}:
        raise ValueError("GPU audit coverage does not match the accepted proof groups")
    for key, row in traces.items():
        if (float(row["idle_seconds"]) < 10 or int(row["context_samples"]) < 1
                or float(row["max_gap_seconds"]) > .75 or int(runs[key]["gpu_util_before_pct"]) != 0):
            raise ValueError(f"Insufficient GPU isolation evidence for {key}")
    # For the SQL lane the group starts after CPU-only parameter generation.
    # The CPU reference can overlap any of the GPU groups.
    timings = []
    for row in runs.values():
        kind, k = row["configuration"], int(row["log2_n"])
        start, stop = (datetime.fromisoformat(row[col]) for col in ("start_utc", "end_utc"))
        elapsed = (stop-start).total_seconds()
        (backend, values), = [(name, ts) for (name, power, _), (config, ts) in data.items()
                              if (config, power) == (kind, k)]
        timed = sum(values) / 1000
        if timed > elapsed:
            raise ValueError(f"Timed proofs exceed elapsed time at {row['id']}")
        timings.append([backend, k, row["id"], "cpu" if kind == "halo_cpu" else "gpu",
                        elapsed, timed, elapsed-timed])
    write(dest/"wall_times.csv", ["backend", "log2_n", "id", "lane", "group_seconds",
          "timed_proofs_seconds", "setup_warmup_verification_and_other_seconds"], timings)
    plan = set(schedule(MAXIMA))
    measured = {(kind, k) for (_, k, status), (kind, _) in data.items() if status == "verified"}
    if measured != plan:
        print(f"{len(measured)} of {len(plan)} accepted", flush=True)
        return
    proof_rates(data, None, dest, checked=True)


def report(root, dest=None):
    jobs = accepted(root)
    dest = dest or root / "report"
    dest.mkdir(exist_ok=True, parents=True)
    for job, info in jobs.values():
        if info:
            shutil.copyfile(job/"device.json", dest/"device.json")
            break
    for name in ("binaries.sha256", "setup_comparison.csv"):
        if (root/name).is_file():
            shutil.copyfile(root/name, dest/name)
    write(dest/"run_notes.csv", ["id", "exit_code_source", "revalidation", "cpu_affinity_change"],
          ([job.name, "inferred" if (job/"revalidation.txt").exists() else "worker",
            (job/"revalidation.txt").read_text().strip() if (job/"revalidation.txt").exists() else "",
            (job/"affinity_change").read_text().strip() if (job/"affinity_change").exists() else ""]
           for job, info in sorted(jobs.values())))
    write(dest/"coverage.csv", ["id", "start_utc", "end_utc", "idle_seconds", "samples",
                                "context_samples", "max_gap_seconds"],
          ([job.name, info["start_utc"], info["end_utc"], info["quiet_seconds"],
            info["samples"], info["context_samples"], info["max_gap_seconds"]]
           for job, info in sorted(jobs.values()) if info))
    collect(root, dest, activity=False)
    render(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path)
    source.add_argument("--redraw", type=Path, help="Redraw from an exported report without a GPU")
    parser.add_argument("--out", type=Path, help="Export the checked report to this directory")
    parser.add_argument("--seconds", type=int, help="Total run budget, including waits")
    parser.add_argument("--sizes", type=int, nargs="+", help="Run only these log2 sizes from the schedule")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gpu-only", action="store_true",
                      help="Leave the independent CPU reference for a later invocation")
    mode.add_argument("--lane", choices=("sql", "other-gpu", "cpu"),
                      help="Resume a single worker while the other two are still running")
    args = parser.parse_args()
    if args.redraw:
        if args.seconds or args.out:
            parser.error("--redraw accepts only a saved report directory")
        render(args.redraw)
        return
    root = args.run_dir.resolve()
    if not args.seconds:
        report(root, args.out)
        return
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.seconds
    done = accepted(root)
    cpu, sql, others = cpu_sets()

    def lane(kinds, cpus):
        for kind, k in schedule(kinds):
            if (kind, k) in done or (args.sizes and k not in args.sizes):
                continue
            gaps = 0
            while time.monotonic() < deadline:
                try:
                    trial(root, kind, k, cpus, deadline)
                    break
                except Contention:
                    print("Rejected competing GPU activity, retrying", kind, k, flush=True)
                except IncompleteTrace as exc:
                    gaps += 1
                    print("Rejected incomplete GPU trace", kind, k, exc, flush=True)
                    if gaps >= 3:
                        raise
                except (TimeoutError, subprocess.TimeoutExpired):
                    return

    with ThreadPoolExecutor(max_workers=3) as executor:
        gpu = [kind for kind in MAXIMA if kind not in ("sql_first", "halo_cpu")]
        lanes = {"sql": (["sql_first"], sql), "other-gpu": (gpu, others)}
        if not args.gpu_only:
            lanes["cpu"] = (["halo_cpu"], cpu)
        futures = [executor.submit(lane, kinds, cpus) for name, (kinds, cpus) in lanes.items()
                   if args.lane in (None, name)]
        for task in as_completed(futures):
            if task.exception() is not None:
                print("Lane failed:", repr(task.exception()), flush=True)
                task.result()
    report(root, args.out)


if __name__ == "__main__":
    main()
