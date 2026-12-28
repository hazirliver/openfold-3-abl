"""Rehearse the seed-43 two-node indexing prefix. No submission by default.

Check 16 ranks for updates 201–205 against the original schedule and audit.
After a successful run use the staged index16_smoke.py reader, then send
the output to this local module with --validate JOB.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import index16_launch as base
from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling import stack16_seed_pair_reader as pair
from scripts.openbind.profiling import stack16_seed_smoke as seed
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

REFERENCE = "profiling/repeat-if4NAvsu/candidate/runs/compare-turbo-768-9695"
AUDIT = "9acaf2b4b05bfaf3b163cd125a9f455ac0d31f0e9015406123ebb0037c46345c"
PLAIN = "67e04d1a52de90c8cba0424586b94c3de6dbd2fb41250e5cd42b0c639f3ae67d"
RUNNER = "a800276cf2c8890a9e528ce3dda10a1536a457285e6fc89e0f78a311c120e113"
PREFIX = "87a4a9a97ebff35b811c75df259616bcf3c45dd1c10bd1e48d222b9a5f466ac0"
LAUNCH = "892a096ae6e4adcce4c9ae37c9fee7f92d843b7a50a63724486deda86b78451b"
ORIGINAL = "14765457405c12a571c0c425be7d7d481f1961aeb6c3ac9f5623b0f5a8678e34"
PLAN = "a880048c3edadc37c3c0de374f1bd0ddd5141cf51300503fd6a247a26db89e27"
HELPERS = "ff45dadedbe9d4ff93d979167982735484cf8dc58bc7a2923bc483a5686ec24d"
LAUNCHER = "020ad18ba0e58d4fbe57571857dfae73c969d6da576f01cb9f00e906cf4cba0a"

# This prefix itself supplies the indexing proof. Check the unmodified
# compiled run and the CPU audit without depending on optimizer batching.
CHECK = """
def _reference(root):
    base = root.parents[1]
    run = base / SMOKE
    plain = run.parents[2]
    require(root != plain and run.resolve(strict=True) == run, "Wrong smoke path")
    proof = stack16.extract(plain, 9695)
    require(
        proof["matched_prefix_heights"] == proof["matched_samples"] == 80
        and proof["backward_checks"] == 12480 and proof["compiled_calls"] == 2560
        and proof["audit_job"] == 9673 and proof["schedule_job"] == 9130,
        "Wrong 16-rank smoke",
    )
    for name in ("metrics.py","dispatch.py","pilot_rank.py","replay.py","turbo.py"):
        paths = [
            campaign / side / "src/scripts/openbind" / name
            for campaign, side in (
                (plain,"candidate"),(root,"baseline"),(root,"candidate"),
            )
        ]
        require(
            all(src.resolve(strict=True) == src for src in paths)
            and len({rerun.sha(src) for src in paths}) == 1,
            "Different measurement helper",
        )
    evidence = stack16.schedule(base)
    heights, hashes = _schedule(base, evidence)
    config = stack16.metrics(plain, run, evidence, True)[0]
    return evidence, read(run / "dispatch.json"), heights, config, hashes


"""


def pinned(path, sha):
    require(path.resolve(strict=True) == path and rerun.sha(path) == sha)
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def _reader(folder, receipt):
    path = folder / base.smoke.ENTRY
    schedule = pair.REFERENCE.split("def _reference(root):")[0]
    header = f"RANKS = range(16)\nCPU = {receipt!r}\nSMOKE = {REFERENCE!r}\n"
    replace(
        path,
        ORIGINAL,
        [
            ("9367 correctness check", "9695 correctness check", 1),
            ("9367/9368 reference", "9695 reference and audit 9673", 1),
            (', "stack16_delivery.py")', ")", 1),
            (seed.ORIGINAL["prefix.py"], PREFIX, 1),
            (seed.ORIGINAL["run_pair.sh"], LAUNCH, 1),
            (
                '                "  from scripts.openbind.profiling '
                'import stack16_delivery\\n"\n',
                "",
                1,
            ),
            (
                '"  stack16_delivery._reference(root)\\n"',
                '"  smoke._reference(root)\\n"',
                1,
            ),
            (
                "def compare_reference(root, job):",
                header + schedule + CHECK + "def compare_reference(root, job):",
                1,
            ),
            ("9367/9368 pair", "9695 prefix", 1),
            ("    from scripts.openbind.profiling import stack16_delivery\n", "", 1),
            ("= stack16_delivery._reference(root)", "= _reference(root)", 1),
            (
                "    return dict(result, reference_jobs=[9367, 9368], "
                "matched_prefix_heights=80)",
                """    require(
        [[row["indices"] for row in rank] for rank in result["per_rank"]]
        == [row[:5] for row in heights],
        "Index lengths do not match audited heights",
    )
    return dict(result, reference_jobs=[9695])""",
                1,
            ),
        ],
    )


def stage(root, receipt=None):
    if receipt is None:
        receipt = pinned(seed.PILOT, AUDIT)
    seed.audit.validate(receipt, 9673)
    folder = seed.stage(Path(root))
    for name in (
        base.smoke.ENTRY,
        "index16_proof.py",
        "verify_index_batch.py",
        "snapshot_edits.py",
        "hopper_checks.py",
    ):
        src = rerun.HERE / name
        require(src.resolve(strict=True) == src and not (folder / name).exists())
        shutil.copyfile(src, folder / name)
    _reader(folder, receipt)
    before = "        if args.turbo_runtime:\n            setup += "
    place = "                validate_stack16(plan)\n"
    replace(
        folder / "rerun.py",
        RUNNER,
        [
            (before, base.PLACEMENT + before, 1),
            (
                place,
                place + "                import index16_smoke\n"
                "                index16_smoke.adapt(root, plan)\n",
                1,
            ),
        ],
    )
    return folder


def command(folder, hosts):
    args = base.command(folder, hosts)
    args[args.index("--parent-job") + 1] = "8529"
    args[args.index("--audit-job") + 1] = "9673"
    return [*args, "--train-seed", "43"]


def verify(plan):
    require(
        plan["jobs"] == [["candidate", "candidate-smoke", "markers"]]
        and plan["stack16_index"] is True
        and (plan["parent_job"], plan["audit_job"], plan["train_seed"])
        == (8529, 9673, 43)
        and plan["stop"] == 205
        and plan["nodes"] == 2
        and plan["per_node"] == 8
        and plan["manifests"]["candidate/core"] == base.smoke.CORE
        and plan["patch_sha256"] == base.smoke.DELTA
        and plan["manifests"]["candidate/helpers"] == HELPERS
        and plan["launcher_sha256"] == LAUNCHER
        and stack_seed_audit._hash(plan, canonical=True) == PLAN
    )


def launch(folder, hosts, action="dry"):
    require(action in ("dry", "check", "submit"))
    args = command(folder, hosts)
    cwd = folder.parents[2]
    dry = subprocess.check_output(args, cwd=cwd, text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    verify(plan)
    require("candidate candidate-smoke 100" in dry)
    if action == "dry":
        print(dry, end="")
    else:
        subprocess.run([*args, "--" + action], cwd=cwd, check=True)


def validate(data, job):
    require(type(job) is int and job > 9890)
    prior = pinned(seed.PILOT.with_name("stack16-seed43-smoke.json"), PLAIN)
    audit = pinned(seed.PILOT, AUDIT)
    seed.audit.validate(audit, 9673)
    base.validate_against(data, job, prior, [9695])
    matrix = [[row["indices"] for row in rank] for rank in data["per_rank"]]
    require(stack_seed_audit._hash(matrix) == audit["prefix_heights_sha256"])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workers", nargs="*")
    group = parser.add_mutually_exclusive_group()
    for action in ("check", "submit"):
        group.add_argument(
            "--" + action, dest="action", action="store_const", const=action
        )
    group.add_argument("--validate", type=int, metavar="JOB")
    args = parser.parse_args()
    if args.validate is not None:
        require(not args.workers)
        data = validate(json.load(sys.stdin, object_pairs_hook=unique), args.validate)
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    require(len(args.workers) == 2)
    with tempfile.TemporaryDirectory() as tmp:
        launch(stage(Path(tmp).resolve() / "pilot"), args.workers, args.action or "dry")


if __name__ == "__main__":
    main()
