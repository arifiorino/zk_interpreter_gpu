"""Prove fixed-length eight-to-four Poseidon hashes on the Pascal FlashProve backend.

Use --output-dir to keep the public inputs, binary witness and verified proof.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import tempfile

from poseidon_reference import P, permute, self_test

PROJECT = Path(__file__).resolve().parents[1]
CLI = PROJECT / "target/release/flash_interpreter"
PROTOCOL = PROJECT / "poseidon.protocol"


def fixture(log_hashes):
    count = 1 << log_hashes
    rows = [[0] * count for _ in range(12)]
    for i in range(count):
        for lane in range(8):
            rows[lane][i] = (0 if i == 0 else P - 1 if (i + lane) % 7 == 0
                            else (i ** 3 + lane * 5167 + i * (lane + 131)) % P)
        digest = permute([row[i] for row in rows[:8]] + [0] * 4)[:4]
        for lane, value in enumerate(digest):
            rows[8 + lane][i] = value
    public = {"n": log_hashes, **{f"digest{lane}": rows[8 + lane][0] for lane in range(4)}}
    return public, rows


def run(args, *, env, accepted=True):
    result = subprocess.run([str(x) for x in args], env=env, capture_output=True, text=True)
    if accepted and result.returncode != 0:
        raise RuntimeError(f"Failed command: {args}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}")
    if not accepted and result.returncode == 0:
        raise RuntimeError(f"Incorrectly accepted command: {args}\n{result.stdout}")
    return result


def check(work, log_hashes):
    backend = PROJECT / "native/build/flash_poseidon_pascal"
    env = dict(os.environ, FLASH_POSEIDON_BIN=str(backend))
    public, rows = fixture(log_hashes)
    count = 1 << log_hashes
    public_path, witness_path, proof_path = (work / name for name in ("public.json", "rows.bin", "poseidon.proof"))
    public_path.write_text(json.dumps(public) + "\n")
    witness_path.write_bytes(b"".join(struct.pack(f"<{count}Q", *row) for row in rows))
    native_test = run([backend, "self-test"], env=env)
    native_result = json.loads(native_test.stdout)
    expected = {"protocol": "poseidon", "backend": "cuda_pascal_sumcheck",
                "known_answers_checked": 4, "trace_cases_checked": 4,
                "active_gates": 484, "rounds_checked": 19}
    if any(native_result.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Incomplete Poseidon self-test: {native_result}")
    print(native_test.stdout.strip(), flush=True)
    (work / "self-test.stderr.log").write_text(native_test.stderr)

    command = [CLI, "prove", PROTOCOL, public_path, "--pcs", "flash", "--witness-bin", witness_path, "--proof", proof_path]
    result = run(command, env=env)
    (work / "prove.stderr.log").write_text(result.stderr)
    trial = json.loads(result.stdout)
    expected_commitment = "cpu_reference" if env.get("FLASH_PASCAL_CPU_COMMITMENTS") == "1" else "cuda_pascal"
    expected_fold = "cpu_reference" if env.get("FLASH_PASCAL_CPU_FOLDS") == "1" else "cuda_pascal"
    if (trial.get("protocol") != "poseidon" or trial.get("backend") != "cuda_pascal_sumcheck"
            or trial.get("verified") is not True or trial.get("hashes") != count
            or trial.get("commitment_backend") != expected_commitment
            or trial.get("fold_backend") != expected_fold
            or trial.get("trace_backend") != "cuda_pascal"):
        raise RuntimeError(f"Expected a verified Poseidon CUDA proof, got {trial}")
    if abs(trial["hashes_per_second"] - count * 1000 / trial["prove_ms"]) > 0.01:
        raise RuntimeError(f"Incorrect hash proof rate: {trial}")
    (work / "trial.json").write_text(json.dumps(trial, indent=2) + "\n")
    print(result.stdout.strip(), flush=True)

    verify = [CLI, "verify", PROTOCOL, public_path, proof_path]
    run(verify, env=env)
    # Each public word must be bound independently, not only the first word.
    altered = work / "altered-public.json"
    for lane in range(4):
        wrong = dict(public)
        wrong[f"digest{lane}"] = (wrong[f"digest{lane}"] + 1) % P
        altered.write_text(json.dumps(wrong))
        rejected = run([CLI, "verify", PROTOCOL, altered, proof_path], env=env, accepted=False)
        if "verification failed" not in rejected.stderr:
            raise RuntimeError(f"Public digest change failed for an unrelated reason: {rejected.stderr}")
    altered.unlink()

    # Verify with the separate CPU backend; no witness or GPU is needed.
    cpu = PROJECT / "native/build/flash_poseidon_cpu"
    if not cpu.is_file():
        raise RuntimeError("Build the independent CPU verifier with bash native/build.sh cpu")
    cpu_env = dict(env, FLASH_POSEIDON_BIN=str(cpu))
    run(verify, env=cpu_env)
    damaged = work / "damaged.proof"
    data = bytearray(proof_path.read_bytes())
    data[len(data) // 2] ^= 1
    damaged.write_bytes(data)
    rejected = run([CLI, "verify", PROTOCOL, public_path, damaged], env=cpu_env, accepted=False)
    if "verification failed" not in rejected.stderr:
        raise RuntimeError(f"Damaged proof failed for an unrelated reason: {rejected.stderr}")
    damaged.unlink()

    # Keep every multiplication valid while independently violating each
    # affine wiring argument. The verifier, not witness validation, must reject.
    wiring = []
    for side in ("left", "right"):
        rejected = run([backend, "invalid-wiring", side], env=env)
        result = json.loads(rejected.stdout)
        if (result.get("invalid_wiring_rejected") is not True or result.get("side") != side
                or "adversarial_trace_products_valid=true" not in rejected.stderr):
            raise RuntimeError(f"Missing {side} wiring rejection: {rejected.stdout}\n{rejected.stderr}")
        wiring.append({"case": f"{side}-wiring", "result": result, "stderr": rejected.stderr})

    # Change a non-public hash output and then an input, keeping all public
    # digest words unchanged. These must be rejected for the batch to be valid.
    bad_witness = work / "altered-rows.bin"
    original = witness_path.read_bytes()
    negative = wiring
    for label, row in (("output", 10), ("input", 5)):
        changed = bytearray(original)
        offset = (row * count + count - 1) * 8
        value, = struct.unpack_from("<Q", changed, offset)
        struct.pack_into("<Q", changed, offset, (value + 1) % P)
        bad_witness.write_bytes(changed)
        bad = run([CLI, "prove", PROTOCOL, public_path, "--pcs", "flash", "--witness-bin", bad_witness], env=env, accepted=False)
        if "psc: the round polynomial does not sum to the running claim" not in bad.stderr:
            raise RuntimeError(f"Altered {label} failed for an unrelated reason: {bad.stderr}")
        negative.append({"case": label, "returncode": bad.returncode, "stderr": bad.stderr})
    bad_witness.unlink()
    (work / "negative-tests.json").write_text(json.dumps(negative, indent=2) + "\n")
    print(f"Verified {count:,} Poseidon hashes with the CPU verifier; rejected altered public digests, witness inputs/outputs, and proof bytes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-hashes", type=int, default=10, choices=range(1, 15))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    print(json.dumps(self_test(), separators=(",", ":")), flush=True)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        check(args.output_dir.resolve(), args.log_hashes)
    else:
        with tempfile.TemporaryDirectory() as directory:
            check(Path(directory), args.log_hashes)


if __name__ == "__main__":
    main()
