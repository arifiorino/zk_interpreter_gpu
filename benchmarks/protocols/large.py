"""One process per verified proof size. Serialize GPU work, allow CPU setup to overlap.

Usage: python3 benchmarks/protocols/large.py backend:k:reps:minimum_free_MiB ...
Set WAIT_FREE to the maximum seconds to wait for sufficient GPU room per job.
Set PROTOCOL_RUN_DIR to keep a new campaign separate from past measurements.
"""
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import os
import subprocess
import sys
import tempfile
import time

BUILD = Path(__file__).resolve().parent / "build"
TOP = BUILD.parents[2]
OUT = Path(os.getenv("PROTOCOL_RUN_DIR", BUILD / "large")).resolve()
OUT.mkdir(exist_ok=True, parents=True)
LOCK = os.getenv("GPU_LOCK", "/tmp/zk-protocols-h100-"+os.getenv("SLURM_JOB_ID","local")+".lock")


def gpu():
    stats = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.free,utilization.gpu",
                                     "--format=csv,noheader,nounits"], text=True)
    name, free, util = stats.strip().split(", ")
    assert "H100" in name
    return int(free), int(util)


@contextmanager
def acquire(minimum):
    until = time.monotonic()+int(os.getenv("WAIT_FREE","0"))
    with open(LOCK, "a") as f:
        while True:
            fcntl.flock(f, fcntl.LOCK_EX)
            free, usage = gpu()
            if free >= minimum:
                yield free, usage
                return
            fcntl.flock(f, fcntl.LOCK_UN)
            if time.monotonic() >= until:
                raise TimeoutError(f"available {free} MiB, requested {minimum} MiB")
            time.sleep(5)


def invocation(backend, k, count):
    """Share identical executable and environment selection between runners."""
    env = os.environ.copy()
    for key in ("BLITZAR_BACKEND","HALO_PUBLIC","GPU_LOCK","HALO_GPU_LOCK",
                "HALO_CHECK_COMPACT","TENSOR_COMPACT","MEGA_RESUME_REP"):
        env.pop(key, None)
    env.update(TRIALS=count, RAYON_NUM_THREADS="8")
    if backend in ("halo_gpu_public","halo_compact"):
        env["HALO_PUBLIC"] = "1"
    cuda = Path(env.get("CUDA_HOME","/sw/apps/cuda/12.8"))
    env["LD_LIBRARY_PATH"] = f"{TOP}/benchmarks/sumcheck/build/deps:{cuda}/lib64:" + env.get("LD_LIBRARY_PATH","")
    if backend in ("msm","msm_halo","msm_icicle","msm_blitzar","ntt","coset"):
        assert count == "5"
    program = {
        "tensor": ["tensor_full/tensor",k],
        "flash": ["flash_full/bench","proof",count,k],
        "flash_compact": ["flash_full/bench_compact","proof",count,k],
        "flash_native": ["flash_full/bench","native",count,k],
        "sql": ["sql_full/sql","all",count,k],
        "sql_first": ["sql_full/sql","first",count,k],
        "halo_cpu": ["halo/halo_cpu",k],
        "halo_gpu_public": ["halo/halo_gpu",k],
        "halo_compact": ["halo/halo_gpu_compact",k],
        "halo_gpu": ["halo/halo_gpu",k],
        "mega": ["mega/mega","proof",count,k],
        "mega_large": ["mega/mega_large","proof",count,k],
        "mega_sync": ["mega/mega_large_sync","proof",count,k],
        "mega_zero": ["mega/mega_large_zero","proof",count,k],
        "tensor_compact": ["tensor_full/tensor",k],
        "cuzk": ["cuzk/proof_large",k,k,count],
        "cuzk_split": ["cuzk/proof_split",k,k,count],
        "cuzk_ops": ["cuzk/bench",k,k,"all",count],
        "mega_ops": ["mega/mega","primitives",count,k],
        "coset": ["primitives/flash",k],
        "ntt": ["primitives/ntt","--only",k],
        "msm": ["primitives/msm","--only",k],
        "msm_halo": ["primitives/msm","--only",k,"halo_gpu"],
        "msm_icicle": ["primitives/msm","--only",k,"icicle"],
        "msm_blitzar": ["primitives/msm","--only",k,"blitzar"],
    }[backend]
    if backend == "halo_cpu":
        env["HALO_SETUP_THREADS"] = "24"
    return program, env


def check_split_reference(program, env, err):
    test = subprocess.run([program[0],"14","14","3"],cwd=BUILD,env=env,
                          capture_output=True,text=True,check=True)
    reference = (BUILD/"cuzk/proof.log").read_text()
    def points(text):
        return [ln for ln in text.splitlines() if ln.startswith("points 14 ")]
    assert len(points(test.stderr))==4 and points(test.stderr)==points(reference)
    print("cuZK 2^14 matched all four reference proofs",file=err,flush=True)


def run(spec):
    backend, k, count, minimum = spec.split(":")
    program, env = invocation(backend, k, count)
    job = Path(tempfile.mkdtemp(prefix=f"{backend}-{k}.",dir=OUT))
    print(datetime.now(timezone.utc).isoformat(), job.name, spec, flush=True)
    log = job / "verify.log"
    child = None
    with (job/"gate").open("a") as gate, (job/"data.csv").open("w") as dat, log.open("w") as err:
        def spawn():
            return subprocess.Popen(program,env=env,cwd=BUILD,stdout=dat,stderr=err)
        try:
            if backend == "tensor_compact":
                env["TENSOR_COMPACT"]="1"
            if backend in ("mega_large","mega_zero","mega_sync"):
                # This driver serializes each trial after CPU-only circuit construction.
                env["GPU_LOCK"] = LOCK
                (job/"start").write_text(f"{backend} {k} {count} {time.time()} -1 -1\n")
                child = spawn()
                status = child.wait()
                (job/"end").write_text(f"{status} {time.time()}\n")
                print(job.name, "exit", status, log.read_text()[-300:], flush=True)
                return
            # These two drivers explicitly acquire the gate after setup,
            # before GPU keygen or input commitments. Contexts may exist already.
            if backend.startswith(("halo","sql")):
                fcntl.flock(gate,fcntl.LOCK_EX)
                env["HALO_GPU_LOCK" if backend.startswith("halo") else "GPU_LOCK"] = str(job/"gate")
                child = spawn()
                while child.poll() is None:
                    if any(msg in log.read_text() for msg in ("parameters ready","setup took")):
                        break
                    time.sleep(.5)
            with acquire(int(minimum)) as (free,usage):
                (job/"start").write_text(f"{backend} {k} {count} {time.time()} {free} {usage}\n")
                if backend == "cuzk_split":
                    check_split_reference(program, env, err)
                if backend == "halo_compact":
                    check_env = dict(env, HALO_CHECK_COMPACT="1", TRIALS="1")
                    check_env.pop("HALO_GPU_LOCK")
                    subprocess.run([program[0],"16"],cwd=BUILD,env=check_env,
                                   stdout=err,stderr=err,check=True)
                if backend == "flash_compact":
                    subprocess.run([program[0],"--check-compact","0","14","22","23"],cwd=BUILD,env=env,
                                   stdout=err,stderr=err,check=True)
                if backend == "tensor_compact":
                    subprocess.run([program[0],"--check-compact","23"],cwd=BUILD,env=env,
                                   stdout=err,stderr=err,check=True)
                if child is None:
                    child = spawn()
                fcntl.flock(gate,fcntl.LOCK_UN)
                status = child.wait()
                if backend in ("cuzk","cuzk_split") and not status:
                    with log.open() as src:
                        status = subprocess.run(["pairing/release/check-cuzk-proof",k,k,count],cwd=BUILD,
                                                stdin=src,stdout=err,stderr=err).returncode
                (job/"end").write_text(f"{status} {time.time()}\n")
                print(job.name, "exit",status,(job/"data.csv").read_text()[-200:], flush=True)
                if status:
                    print(log.read_text()[-500:],flush=True)
        except TimeoutError as exc:
            print(job.name,exc,flush=True)
            (job/"deferred").write_text(str(exc))
        finally:
            if child and child.poll() is None:
                child.terminate()
                child.wait()


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        run(spec)
