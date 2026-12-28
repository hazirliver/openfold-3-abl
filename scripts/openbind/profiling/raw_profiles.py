"""Retrieve private Nsight artifacts from the exact replay attempts via SSH."""

import hashlib
import json
import re
import shlex
import subprocess
import tempfile
from pathlib import Path


def read_receipt(root):
    path = root / "cluster-id"
    if not path.is_file():
        return None
    experiment = path.read_text().strip()
    if not re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", experiment):
        raise ValueError("Invalid cluster-id")
    return experiment


def profiles(root):
    for arm in ("native", "candidate"):
        manifest = root / "observations" / f"{arm}-profile.json"
        if manifest.is_file():
            for trace in json.loads(manifest.read_text())["traces"]:
                rank = trace["rank"]
                if type(rank) is not int or rank < 0:
                    raise ValueError("Invalid profile rank")
                yield arm, rank


def download(root, host, stage):
    experiment = read_receipt(root)
    targets = list(profiles(root))
    if not targets:
        return
    if (
        not experiment
        or not host
        or host.startswith("-")
        or not re.fullmatch(r"/[A-Za-z0-9_./-]+", stage or "")
    ):
        raise ValueError("Need cluster-id, OF3_HOST and OF3_STAGE")
    out = root / "raw"
    out.mkdir(mode=0o700, exist_ok=True)
    (out / ".gitignore").write_text("*\n")
    for arm, rank in targets:
        job = str(
            json.loads((root / "observations" / f"{arm}-profile.json").read_bytes())[
                "job"
            ]
        )
        if not re.fullmatch("[0-9]+", job):
            raise ValueError("Invalid replay job")
        side = "baseline" if arm == "native" else arm
        for ext in ("nsys-rep", "sqlite"):
            path = out / f"{arm}-rank-{rank}.{ext}"
            script = f"""set -eu
cd {stage}/profiling/{experiment}
attempt=$(tail -1 {side}/plan/{arm}-profile)
[[ $(cat "$attempt/id") == {job} ]]
file=$(realpath "$attempt/rank-{rank}/window.{ext}")
[[ $file == "$PWD/"* && -s $file && -f $file ]]
"""

            def remote(command, stream, script=script):
                subprocess.run(
                    [
                        "ssh",
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        "StrictHostKeyChecking=yes",
                        host,
                        shlex.join(["bash", "-c", script + command]),
                    ],
                    stdout=stream,
                    check=True,
                )

            with tempfile.TemporaryFile() as check:
                remote('sha256sum < "$file"', check)
                check.seek(0)
                digest = check.read().decode().split()[0]

            def matches(file, digest=digest):
                with file.open("rb") as src:
                    return hashlib.file_digest(src, "sha256").hexdigest() == digest

            if not path.exists() or not matches(path):
                print(f"Downloading {path}", flush=True)
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    partial = Path(tmp) / "file"
                    with partial.open("wb") as stream:
                        remote('cat "$file"', stream)
                    if not matches(partial):
                        raise ValueError(f"Hash mismatch for {path}")
                    partial.replace(path)
            (out / (path.name + ".sha256")).write_text(f"{digest}  {path.name}\n")
