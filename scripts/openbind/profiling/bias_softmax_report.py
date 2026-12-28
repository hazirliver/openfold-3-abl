"""Authenticate the synthetic FP32 attention comparison without importing CUDA."""

import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import check_bias_softmax as probe
from scripts.openbind.profiling import hopper_checks as checks

EXPERIMENT = "bias-softmax"
FILES = (
    "hopper_checks.py check_bias_layout.py check_bias_adds.py "
    "bias_softmax.py check_bias_softmax.py bias_softmax_report.py"
)
require = checks.require


def validate(data, job, digest):
    require(
        type(job) is int
        and job > 9604
        and re.fullmatch("[0-9a-f]{64}", digest)
        and set(data) == {"job_id", "manifest_sha256", "experiment", "crop", "records"}
        and type(data["job_id"]) is type(data["crop"]) is int
        and data["job_id"] == job
        and data["manifest_sha256"] == digest
        and data["experiment"] == EXPERIMENT
        and data["crop"] == 768
        and type(data["records"]) is list
        and len(data["records"]) == 1
    )
    probe.validate(data["records"][0])
    return data


def export(root, job, digest):
    out = root / f"results-{job}"
    for p in (
        root / "selection",
        root / "job.log",
        root / "id",
        root / "hopper.sha256",
        out / "verified",
        out / "check.log",
    ):
        require(p.is_file() and p.resolve() == p)
    require(
        (root / "id").read_text().strip() == str(job)
        and re.fullmatch(
            r"bias-softmax 768 worker-(?:[0-9]|10)",
            (root / "selection").read_text().strip(),
        )
    )
    with patch.dict(checks.SOURCES, {EXPERIMENT: FILES}):
        require(checks.manifest(root, EXPERIMENT) == digest)
    info = re.findall(
        r"(?m)^(NVIDIA [^,\n]*),\s*[0-9.]+,\s*([0-9.]+) W\s*$",
        (root / "job.log").read_text(),
    )
    require(len(info) == 1 and info[0][0] == checks.GPU and float(info[0][1]) == 700)
    row = json.loads((out / "check.log").read_bytes(), object_pairs_hook=checks.unique)
    data = dict(
        job_id=job,
        manifest_sha256=digest,
        experiment=EXPERIMENT,
        crop=768,
        records=[row],
    )
    return validate(data, job, digest)


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 3)
        result = export(Path.cwd(), int(sys.argv[1]), sys.argv[2])
        print(json.dumps(result, allow_nan=False))
    except Exception as error:
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Softmax verification failed in {name} at line {tb.tb_lineno}")
