"""Collect the flat gradient or same-job extension benchmark.

From the private measurement directory, feed this file to
python3 -BS - JOB MANIFEST_SHA256. From the checkout, pipe that JSON
to this module with JOB MANIFEST_SHA256 --validate.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


def require(condition):
    if not condition:
        raise ValueError("Inconsistent benchmark receipt")


def read(path):
    require(
        path.is_file()
        and path.resolve(strict=True) == path
        and path.stat().st_size < 2**22
    )
    return path.read_bytes()


def extract(root, job, manifest):
    require(int(read(root / "id")) == job)
    source = read(root / "inputs.sha256")
    require(hashlib.sha256(source).hexdigest() == manifest)
    lines = [s.split("  ") for s in source.decode().splitlines()]
    files = [name for digest, name in lines]
    require(
        files
        in (
            ["flat_bench.py", "flat_bench.sbatch", "flat_postclip.py", "nodes"],
            [
                "gate_grad.py",
                "gate_kernel.py",
                "gate_vjp.py",
                "gate_grad.sbatch",
                "nodes",
            ],
            ["gate_grad.py", "gate_precise.py", "gate_precise.sbatch", "nodes"],
            ["gate_bench.py", "gate_bench.sbatch", "gate_kernel.py", "nodes"],
            ["warm_extensions.py", "warm_extensions.sbatch", "nodes"],
        )
    )
    for digest, name in lines:
        require(hashlib.sha256(read(root / name)).hexdigest() == digest)
    raw = read(root / "metrics.json")
    require(
        read(root / "measured.sha256")
        == f"{hashlib.sha256(raw).hexdigest()}  metrics.json\n".encode()
    )
    metrics = json.loads(raw)
    require(len(read(root / "nodes").splitlines()) == metrics.get("placement", [1])[0])
    probe = "gate_precise" if "gate_precise.sbatch" in files else files[0][:-3]
    return dict(job=job, manifest=manifest, probe=probe, metrics=metrics)


def validate(result, job, manifest):
    from scripts.openbind.profiling import flat_bench, warm_extensions

    require(result["job"] == job and result["manifest"] == manifest)
    metrics = result["metrics"]
    if result["probe"] in ("gate_grad", "gate_precise"):
        from scripts.openbind.profiling import gate_grad

        require(metrics["job"] == job)
        gate_grad.validate(metrics)
        return result
    if result["probe"] == "gate_bench":
        from scripts.openbind.profiling import gate_bench

        require(metrics["job"] == job)
        gate_bench.validate(metrics)
        return result
    if result["probe"] == "warm_extensions":
        require(metrics["job"] == job)
        warm_extensions.validate(metrics)
        pairs = []
        for i in range(0, len(metrics["samples"]), 2):
            pair = {r["arm"]: r for r in metrics["samples"][i : i + 2]}
            pairs.append(
                pair["load"]["wall_s"]
                - pair["init"]["wall_s"]
                + metrics["restore_verified_ms"] / 1000
            )
        return dict(**result, paired_restore_s=pairs)
    require(result["probe"] == "flat_bench")
    flat_bench.validate(metrics)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=int)
    cli.add_argument("digest")
    cli.add_argument("--validate", action="store_true")
    args = cli.parse_args()
    require(args.job > 10320 and re.fullmatch(r"[a-f0-9]{64}", args.digest))
    result = (
        validate(json.load(sys.stdin), args.job, args.digest)
        if args.validate
        else extract(Path.cwd(), args.job, args.digest)
    )
    print(json.dumps(result, indent=2, allow_nan=False))
