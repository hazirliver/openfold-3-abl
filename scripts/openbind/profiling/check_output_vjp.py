"""Repeat the BF16 gate benchmark with a fused VJP in the three trial arms."""

import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import check_output_gate as control
from scripts.openbind.profiling import hopper_checks as checks
from scripts.openbind.profiling import output_gate_receipt as receipt

EXPERIMENT = "output-vjp"
FILES = control.FILES + " check_output_vjp.py output_gate_vjp.py"
BASE = receipt.metadata()
require = control.require


def metadata():
    return dict(
        BASE,
        version=2,
        trial_backward="fused BF16 sigmoid and product",
        baseline_job=9596,
    )


def validate(row):
    require(type(row) is dict and "vjp_kernel" in row)
    body = row.copy()
    proof = body.pop("vjp_kernel")
    with patch.object(receipt, "metadata", metadata):
        receipt.validate(body)
    if row["cases"]:
        require(
            type(proof) is dict
            and proof.keys()
            == {
                "ptx_wgmma",
                "sass_hgmma",
                "registers",
                "shared_bytes",
                "spills",
                "local_ops",
            }
            and all(type(n) is int for n in proof.values())
            and 0 < proof["registers"] <= 255
            and 0 <= proof["shared_bytes"] <= 228 * 1024
            and proof["spills"] == proof["local_ops"] == 0
            and proof["ptx_wgmma"] == proof["sass_hgmma"] == 0
        )
    else:
        require(proof is None)
    return row


def run():
    import torch

    from scripts.openbind.profiling import output_gate, output_gate_vjp

    with (
        patch.object(output_gate, "_vjp", output_gate_vjp.fused),
        patch.object(receipt, "metadata", metadata),
    ):
        row = control.run()
    proof = None
    if row["cases"]:
        with torch.no_grad():
            buffers = [
                torch.zeros(control.SHAPE, device="cuda", dtype=torch.bfloat16)
                for _ in range(5)
            ]
            kernel = output_gate_vjp.launch(*buffers)
            proof = control.inspect_kernel(output_gate, kernel)
    return validate(dict(row, vjp_kernel=proof))


def export(root, job, digest):
    out = root / f"results-{job}"
    require(
        root.resolve() == root
        and out.resolve() == out
        and type(job) is int
        and job > 9596
        and re.fullmatch("[a-f0-9]{64}", digest)
    )
    for path in (
        root / "id",
        root / "selection",
        root / "job.log",
        root / "hopper.sha256",
        out / "verified",
        out / "check.log",
    ):
        require(path.is_file() and not path.is_symlink())
    require(
        (root / "id").read_text().strip() == str(job)
        and re.fullmatch(
            r"output-vjp 768 worker-(?:[0-9]|10)",
            (root / "selection").read_text().strip(),
        )
    )
    with patch.dict(checks.SOURCES, {EXPERIMENT: FILES}):
        require(checks.manifest(root, EXPERIMENT) == digest)
    lines = re.findall(
        r"(?m)^(NVIDIA [^,\n]*),\s*[0-9.]+,\s*([0-9.]+) W\s*$",
        (root / "job.log").read_text(),
    )
    require(len(lines) == 1 and lines[0][0] == checks.GPU and float(lines[0][1]) == 700)
    row = validate(
        json.loads((out / "check.log").read_bytes(), object_pairs_hook=checks.unique)
    )
    return dict(
        job_id=job,
        manifest_sha256=digest,
        experiment=EXPERIMENT,
        crop=768,
        records=[row],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=int)
    parser.add_argument("--manifest")
    args = parser.parse_args()
    require((args.export is None) == (args.manifest is None))
    data = (
        run() if args.export is None else export(Path.cwd(), args.export, args.manifest)
    )
    print(json.dumps(data, allow_nan=False))
