"""Read-only NVML sampling for serial benchmarks on a single H100 NVL.

Check visible compute and graphics contexts. Sampling can miss work
shorter than the sampling interval.
"""
import csv
import ctypes as ct
from datetime import datetime, timedelta, timezone
import math
import subprocess
import time


_FIELDS = ["timestamp_utc", "util_pct", "used_mib", "free_mib",
           "expected_pid", "compute_pids", "foreign_pids"]
_MAX_GAP = .75
_INTERVAL = .1


class Contention(RuntimeError):
    """A competing process was observed during a benchmark."""


# Layouts from nvml.h. Memory v2 reports device allocations separately
# from the driver's own reserved memory, as in nvidia-smi.
class _Memory(ct.Structure):
    _fields_ = [("version", ct.c_uint), ("total", ct.c_ulonglong),
                ("reserved", ct.c_ulonglong), ("free", ct.c_ulonglong),
                ("used", ct.c_ulonglong)]


class _Process(ct.Structure):
    _fields_ = [("pid", ct.c_uint), ("used", ct.c_ulonglong),
                ("gpu_instance", ct.c_uint), ("compute_instance", ct.c_uint)]


class Watch:
    def __init__(self, log_path):
        self.path = log_path

    def _call(self, name, *args):
        status = getattr(self.nvml, name)(*args)
        if status == 3 and name == "nvmlDeviceGetGraphicsRunningProcesses_v3":
            # NVML_ERROR_NOT_SUPPORTED on compute-only hardware.
            self.graphics = False
            return
        if status:
            raise RuntimeError(f"{name} failed with NVML status {status}")

    def __enter__(self):
        self.nvml = ct.CDLL("libnvidia-ml.so.1")
        self._call("nvmlInit_v2")
        self.file = None
        try:
            count = ct.c_uint()
            self._call("nvmlDeviceGetCount_v2", ct.byref(count))
            if count.value != 1:
                raise RuntimeError(f"Expected one physical GPU, found {count.value}")
            self.handle = ct.c_void_p()
            self._call("nvmlDeviceGetHandleByIndex_v2", 0, ct.byref(self.handle))
            self.graphics = hasattr(self.nvml, "nvmlDeviceGetGraphicsRunningProcesses_v3")
            name, uuid = ct.create_string_buffer(128), ct.create_string_buffer(128)
            self._call("nvmlDeviceGetName", self.handle, name, len(name))
            self._call("nvmlDeviceGetUUID", self.handle, uuid, len(uuid))
            if b"H100 NVL" not in name.value or not uuid.value:
                raise RuntimeError(f"Expected a single H100 NVL, found {name.value!r}")
            self.device = dict(name=name.value.decode(), uuid=uuid.value.decode(),
                               total_mib=self._memory().total >> 20)
            self.file = open(self.path, "x", newline="", buffering=1)
            self.log = csv.writer(self.file)
            self.log.writerow(_FIELDS)
            return self
        except BaseException:
            self._close()
            raise

    def _close(self):
        try:
            if self.file is not None:
                self.file.close()
        finally:
            self._call("nvmlShutdown")

    def __exit__(self, *exc):
        self._close()

    def _memory(self):
        mem = _Memory(version=ct.sizeof(_Memory) | (2 << 24))
        self._call("nvmlDeviceGetMemoryInfo_v2", self.handle, ct.byref(mem))
        return mem

    def _sample(self, expected=None):
        # nvmlUtilization_t is two unsigned ints (GPU and memory activity).
        utilization = (ct.c_uint * 2)()
        self._call("nvmlDeviceGetUtilizationRates", self.handle, utilization)
        mem = self._memory()
        processes = (_Process * 64)()
        count = ct.c_uint(len(processes))
        self._call("nvmlDeviceGetComputeRunningProcesses_v3", self.handle,
                   ct.byref(count), processes)
        compute = {p.pid for p in processes[:count.value]}
        pids = compute.copy()
        if self.graphics:
            count.value = len(processes)
            self._call("nvmlDeviceGetGraphicsRunningProcesses_v3", self.handle,
                       ct.byref(count), processes)
            if self.graphics:
                pids.update(p.pid for p in processes[:count.value])
        # Keep compute_pids specific to CUDA so the audit can confirm the
        # target had a compute context. foreign_pids also includes graphics.
        foreign = sorted(pids - {expected})
        self.log.writerow([datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                           utilization[0], mem.used >> 20, mem.free >> 20, expected,
                           " ".join(map(str, sorted(compute))), " ".join(map(str, foreign))])
        if utilization[0] > 100 or (mem.total >> 20) != self.device["total_mib"]:
            raise RuntimeError("Invalid GPU utilization or memory observation")
        if foreign and expected is not None:
            raise Contention(f"Competing GPU PIDs during run {expected}: {foreign}")
        return mem.free >> 20, utilization[0], sorted(pids)

    def idle(self, timeout=10, *, quiet_seconds=0):
        """Require a continuous idle interval with at least two observations."""
        if not math.isfinite(quiet_seconds) or quiet_seconds < 0:
            raise ValueError("quiet_seconds must be finite and nonnegative")
        deadline = time.monotonic() + timeout
        first = previous = None
        while True:
            free, util, pids = self._sample()
            now = time.monotonic()
            if pids or util:
                first = None
            elif first is None or now - previous > _MAX_GAP:
                first = now
            elif now - first >= quiet_seconds:
                return free, util
            if now >= deadline:
                raise TimeoutError(f"GPU still busy ({util}% utilization, PIDs {pids})")
            previous = now
            time.sleep(_INTERVAL)

    def watch(self, proc, *, deadline=None):
        """Sample through exit. The caller owns cleanup if monitoring fails."""
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("GPU run budget expired")
            self._sample(proc.pid)
            try:
                status = proc.wait(timeout=_INTERVAL)
            except subprocess.TimeoutExpired:
                continue
            self._sample(proc.pid)
            return status


def audit(log_path, expected_pid=None, *, quiet_seconds=10, max_gap=_MAX_GAP,
          require_context=True):
    """Check one idle interval and one child from a saved CSV, without NVML.

    The final contiguous quiet period before launch counts. An earlier
    busy period is allowed. For a CPU-only reference, require_context=False
    requires a completely idle device for the entire watched process.
    """
    if not (math.isfinite(quiet_seconds) and quiet_seconds >= 0 and
            math.isfinite(max_gap) and max_gap > 0):
        raise ValueError("Invalid audit bounds")
    previous = quiet_start = start = None
    samples = contexts = 0
    longest = 0.
    with open(log_path, newline="") as src:
        reader = csv.reader(src)
        if next(reader, None) != _FIELDS:
            raise ValueError("Missing or incorrect GPU log header")
        for stamp, util, used, free, target, compute, foreign in reader:
            now = datetime.fromisoformat(stamp)
            if now.utcoffset() != timedelta(0) or (previous and now <= previous):
                raise ValueError(f"Invalid or non-increasing UTC time {stamp}")
            gap = (now - previous).total_seconds() if previous else 0.
            util = int(util)
            if not 0 <= util <= 100 or min(int(used), int(free)) < 0:
                raise ValueError(f"Invalid GPU reading at {stamp}")
            pids = set(map(int, compute.split()))
            others = set(map(int, foreign.split()))
            if not target:
                if start:
                    raise ValueError("Unexpected idle check after launch")
                if util or pids or others:
                    quiet_start = None
                elif quiet_start is None or gap > max_gap:
                    quiet_start = now
                    longest = 0.
                else:
                    longest = max(longest, gap)
            else:
                pid = int(target)
                if pid <= 0 or (expected_pid is not None and pid != expected_pid):
                    raise ValueError(f"Unexpected benchmark PID {pid}")
                if start is None:
                    if quiet_start is None or quiet_start == previous:
                        raise ValueError("Missing prelaunch idle checks")
                    quiet = (previous - quiet_start).total_seconds()
                    if quiet < quiet_seconds:
                        raise ValueError(f"Only {quiet}s of prelaunch inactivity")
                    start, expected_pid = now, pid
                if gap > max_gap:
                    raise ValueError(f"GPU monitoring gap of {gap}s at {stamp}")
                longest = max(longest, gap)
                if others or pids - {pid} or (not require_context and (pids or util)):
                    raise Contention(f"Unexpected GPU activity at {stamp}")
                samples += 1
                contexts += pid in pids
            previous = now
    if samples < 2:
        raise ValueError("Insufficient monitoring during the benchmark")
    if require_context and not contexts:
        raise ValueError("No sample captured the benchmark compute context")
    return dict(pid=expected_pid, quiet_seconds=quiet, samples=samples,
                context_samples=contexts, max_gap_seconds=longest,
                start_utc=start.isoformat(), end_utc=previous.isoformat())


if __name__ == "__main__":
    import argparse
    import json
    from statistics import median

    parser = argparse.ArgumentParser(description="Sample H100 NVL contention without launching GPU work.")
    parser.add_argument("--seconds", type=int, default=10, help="number of one-second samples")
    parser.add_argument("--log", required=True, help="new CSV file for observations")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    with Watch(args.log) as watch:
        readings = []
        for _ in range(args.seconds):
            if readings:
                time.sleep(1)
            readings.append(watch._sample())
        free, utilization, pids = zip(*readings)
        print(json.dumps(dict(device=watch.device, samples=len(readings),
                              min_free_mib=min(free), median_util_pct=median(utilization),
                              max_util_pct=max(utilization), busy_samples=sum(map(bool, pids)))))
