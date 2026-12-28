"""From a completed wave campaign use python3 -BS - JOB < wave_report.py.

Run --validate JOB locally on the resulting JSON after noting the manifest
printed by joint_counters or direct_layout. Keep all event
samples in the aggregate export.
"""

import argparse
import hashlib
import json
import runpy
import sys
import tempfile
from pathlib import Path

SWEEPS = {
    10334: "5736ee455a7653cfa42c29a606d47831b8ed231ebbb200daf8bc20da57534830",
    10336: "b202667831725533f973157a2f58439d50128370a40a065d4f2fbe5db5ba86a9",
    10388: "e62bbe5200314cabffacefee318deb7064104380abd97767525955f37cdd7c07",
    10398: "6b74845cb03811530b42312f808a810caa12e06ec9af075c9f25ccd553bff009",
    10483: "b0d4e8ff473f68bbedb901108a02bddeed575426aff4484b707bb0caa6528f7c",
}


def extract(root, job):
    def read(path):
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("Missing or linked evidence")
        return path.read_bytes()

    entries = read(root / "hopper.sha256")
    if hashlib.sha256(entries).hexdigest() != SWEEPS[job]:
        raise ValueError("Unexpected experiment")
    for row in entries.decode().splitlines():
        digest, name = row.split("  ", 1)
        if hashlib.sha256(read(root / name)).hexdigest() != digest:
            raise ValueError("Manifest changed")
    stage = root / f"results-{job}"
    if int(read(root / "id")) != job or read(stage / "verified") != b"":
        raise ValueError("Expected a verified replay")
    return json.loads(read(stage / "check.log").splitlines()[-1])


def validate(data, job):
    from scripts.openbind.profiling import joint_counters

    if job == 10483:
        from scripts.openbind.profiling import tpf_pipeline

        return dict(job=job, manifest=SWEEPS[job], **tpf_pipeline.validate(data))
    if job == 10398:
        from scripts.openbind.profiling import tpf_rescale

        return dict(job=job, manifest=SWEEPS[job], **tpf_rescale.validate(data))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if job == 10388:
            from scripts.openbind.profiling import direct_layout

            direct_layout.render(folder)
        else:
            joint_counters.render(folder, wave=job == 10334, wide=job == 10336)
        validate_sweep = runpy.run_path(str(folder / "tpf_wave.py"))["validate"]
        return dict(job=job, manifest=SWEEPS[job], **validate_sweep(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=tuple(SWEEPS), type=int)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.validate:
        result = validate(json.load(sys.stdin), args.job)
    else:
        result = extract(Path.cwd(), args.job)
    print(json.dumps(result, allow_nan=False, indent=2))
