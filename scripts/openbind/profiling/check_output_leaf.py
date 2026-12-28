"""Keep the FP32 weight leaf through backward and cast transiently for dx."""

import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import check_output_vjp as previous
from scripts.openbind.profiling import hopper_checks as checks

EXPERIMENT = "output-leaf"
FILES = previous.FILES + " output_gate_leaf.py check_output_leaf.py"
require = previous.require
BASE = previous.metadata()


def metadata():
    return dict(
        BASE, version=3, baseline_job=9597, weight="FP32 leaf, transient BF16 casts"
    )


def validate(row):
    with patch.object(previous, "metadata", metadata):
        return previous.validate(row)


def run():
    from scripts.openbind.profiling import output_gate, output_gate_leaf

    with (
        patch.object(previous, "metadata", metadata),
        patch.object(output_gate, "project", output_gate_leaf.project),
    ):
        return previous.run()


def export(root, job, digest):
    out = root / f"results-{job}"
    require(
        root.resolve() == root
        and out.resolve() == out
        and type(job) is int
        and job > 9597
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
            r"output-leaf 768 worker-(?:[0-9]|10)",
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
