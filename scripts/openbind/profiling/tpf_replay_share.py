"""Compare three device copies with storage reuse on one captured call.

Specialize the pinned 9434 probe only in a private checkout. Both arms keep
the same detached outputs and the same public output clone. The ordinary
uncheckpointed kernel supplies the independent bitwise reference.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from scripts.openbind.profiling import rerun, tpf_slot60
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

PIN = "bbae4ef50a72d76726b8fffebfa27be04a6efab6292a2fc960dff733e359d48a"
LAUNCH = "3cd0562b5b0bbbd2d26da5fb39873549a94e683b83288d6e8d07f03fcda5939c"
CHECKS = "fa3253c1081452aeab74014dfcf15205bc696c471e46711039b394f158740745"
JOB = "4b556d49d7eee9a0466bd66dd67e22b7d9da187b19be428478d9509873d0018f"
NAME = "tpf-replay-share"
MANIFEST = "6190718d7d4b8149473154d9f095c1fb55d3b31c727fb1b581c7ebe427b457ae"
PAYLOAD = "tpf_replay_cache.py"
PROOF = """PROOF = {
    name: dict(forwards=1, restores=1, backwards=1, retained_bytes=KEPT,
               copies=3*int(name=="copy"), shared=3*int(name=="share"))
    for name in ARMS
}
"""
TRANSFER = """                require(dst._base is None and not dst.requires_grad
                        and not src.requires_grad
                        and dst.storage_offset()==src.storage_offset()==0
                        and dst.untyped_storage().nbytes()
                            ==src.untyped_storage().nbytes())
                before = dst._version
                if self.share:
                    dst.set_(src)
                    self.shared += 1
                else:
                    dst.copy_(src)
                    self.copies += 1
                require((dst.data_ptr()==src.data_ptr()) == self.share
                        and dst._version == before+1 and dst.stride()==src.stride())
            require(signature(self.saved)==self.metadata)
"""


def adapt(path):
    require(rerun.sha(path) == PIN)
    text = path.read_text()
    replace(
        path,
        PIN,
        [
            (
                text[: text.index("import gc")],
                '"""Capture 8138, paired device copies vs storage reuse."""\n\n',
                1,
            ),
            (
                text[text.index("PROOF = {") : text.index("require = checks.require")],
                PROOF,
                1,
            ),
            ('ARMS = ("stock", "cache")', 'ARMS = ("copy", "share")', 1),
            (
                "self.cache, self.verify = cache, verify",
                "self.cache, self.share, self.verify = True, cache, verify\n"
                "        self.shared = self.copies = 0",
                1,
            ),
            ('arm == "cache"', 'arm == "share"', 1),
            ("                dst.copy_(src)\n", TRANSFER, 1),
            (
                "retained_bytes=self.kept,",
                "retained_bytes=self.kept, copies=self.copies, shared=self.shared,",
                1,
            ),
            ("saving >= 1.6", "saving * 60 >= 10", 1),
            ('dispatch["cache"]', 'dispatch["copy"]', 1),
            ('memory["cache"]', 'memory["share"]', 1),
            ('memory["stock"]', 'memory["copy"]', 1),
            ("abs(delta - KEPT)", "abs(delta)", 1),
            ('80 * 2**30 - row["base_bytes"]', '71 * 2**30 - row["base_bytes"]', 1),
            ('exp == "tpf-replay-cache"', f'exp == "{NAME}"', 1),
        ],
    )


def stage(root):
    folder = tpf_slot60.checkout(Path(root))
    shell = rerun.HERE / "hopper_probe.sh"
    require(rerun.sha(shell) == LAUNCH)
    # Copy the exact import list required by hopper_probe.sh in its snapshot.
    readers = shell.read_text().split("readers=(", 1)[1].split(")", 1)[0].split()
    for filename in (
        *readers,
        PAYLOAD,
        "hopper.sbatch",
        "hopper_attention.py",
        "tpf_tune_sr.py",
        shell.name,
    ):
        src = rerun.HERE / filename
        require(src.resolve(strict=True) == src and not (folder / filename).exists())
        shutil.copy(src, folder / filename)
    adapt(folder / PAYLOAD)
    for filename, pin, n in (
        (shell.name, LAUNCH, 3),
        ("hopper_checks.py", CHECKS, 1),
        ("hopper.sbatch", JOB, 3),
    ):
        rules = [("tpf-replay-cache", NAME, n)]
        if filename == "hopper.sbatch":
            rules.append(("#SBATCH --time=00:30:00", "#SBATCH --time=00:10:00", 1))
        if filename == shell.name:
            rules.append(
                (
                    "dest=$(mktemp -d",
                    'pending=$(squeue -a -h -t PENDING -w "$4" -o %i)\n'
                    "[[ -z $pending ]]\ndest=$(mktemp -d",
                    1,
                )
            )
        replace(folder / filename, pin, rules)
    return folder


def validate(folder, data, job):
    require(type(job) is int and job > 9673)
    payload = data.copy()
    for k, v in dict(
        experiment=NAME, job_id=job, capture_job=8138, manifest_sha256=MANIFEST
    ).items():
        require(type(data[k]) is type(v) and payload.pop(k) == v)
    spec = spec_from_file_location("share_probe", folder / PAYLOAD)
    probe = module_from_spec(spec)
    spec.loader.exec_module(probe)
    probe.validate(payload)
    return data


def run(folder, worker, action):
    require(re.fullmatch(r"worker-([0-9]|10)", worker) and action in ("dry", "submit"))
    cmd = ["bash", str(folder / "hopper_probe.sh"), action, NAME, "8138", worker]
    subprocess.run(cmd, check=True, cwd=folder.parents[2])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker", nargs="?")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--submit", action="store_true")
    group.add_argument("--emit", action="store_true")
    group.add_argument("--validate", type=int)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        staged = stage(Path(tmp) / "snapshot")
        if args.emit or args.validate is not None:
            if args.worker:
                cli.error("No worker required")
            if args.emit:
                print((staged / PAYLOAD).read_text())
            else:
                data = validate(
                    staged,
                    json.load(sys.stdin, object_pairs_hook=unique),
                    args.validate,
                )
                print(json.dumps(data, allow_nan=False, indent=2))
        else:
            run(staged, args.worker or "", "submit" if args.submit else "dry")
