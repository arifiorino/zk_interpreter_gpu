"""Run a 1,024-product proof and check its public output on a CUDA-capable Pascal GPU."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
CLI = PROJECT / "target/release/flash_interpreter"
PROTOCOL = PROJECT / "mul.protocol"
P = 0xFFFFFFFF00000001


def main():
    backend = PROJECT / "native/build/flash_mul_pascal"
    env = dict(os.environ, FLASH_MUL_BIN=str(backend))
    subprocess.run([backend, "self-test"], check=True)
    # Always exercise the GPU kernels, including when comparing CPU commitments.
    subprocess.run([backend, "commit-self-test"],
                   env=dict(env, FLASH_PASCAL_CPU_COMMITMENTS="0"), check=True)
    subprocess.run([backend, "coins-self-test"],
                   env=dict(env, FLASH_PASCAL_CPU_COMMITMENTS="0"), check=True)
    subprocess.run([backend, "fold-self-test"],
                   env=dict(env, FLASH_PASCAL_CPU_FOLDS="0"), check=True)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        public = work / "public.json"
        witness = work / "rows.bin"
        proof = work / "mul.proof"
        # Include products that require reduction modulo the Goldilocks prime.
        a = [P - 1 if i % 3 == 0 else i * 5167 + 131 for i in range(1024)]
        b = [i**3 + 7 for i in range(1024)]
        c = [x * y % P for x, y in zip(a, b)]
        witness.write_bytes(b"".join(struct.pack("<1024Q", *row) for row in (a, b, c)))
        public.write_text(json.dumps({"n": 10, "first": c[0]}))

        result = subprocess.check_output([
            CLI, "prove", PROTOCOL, public, "--pcs", "flash",
            "--witness-bin", witness, "--proof", proof,
        ], env=env, text=True)
        trial = json.loads(result)
        if trial["backend"] != "cuda_pascal_sumcheck" or trial["verified"] is not True:
            raise RuntimeError(f"Expected a verified Pascal CUDA trial, got {trial}")
        expected_commitments = "cpu_reference" if env.get("FLASH_PASCAL_CPU_COMMITMENTS") == "1" else "cuda_pascal"
        if trial.get("commitment_backend") != expected_commitments:
            raise RuntimeError(f"Unexpected commitment backend: {trial}")
        expected_folds = "cpu_reference" if env.get("FLASH_PASCAL_CPU_FOLDS") == "1" else "cuda_pascal"
        if trial.get("fold_backend") != expected_folds:
            raise RuntimeError(f"Unexpected fold backend: {trial}")
        print(result.strip(), flush=True)

        verify = [CLI, "verify", PROTOCOL, public, proof]
        subprocess.run(verify, env=env, check=True)
        public.write_text(json.dumps({"n": 10, "first": (c[0] + 1) % P}))
        wrong = subprocess.run(verify, env=env, capture_output=True, text=True)
        if wrong.returncode == 0 or "verification failed" not in wrong.stderr:
            raise RuntimeError(f"Expected rejection of altered public product: {wrong.stderr}")
        print("Verified 1,024 products and rejected the altered public product.")


if __name__ == "__main__":
    main()
