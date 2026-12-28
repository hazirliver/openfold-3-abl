"""Rehearse two 16-rank indexing runs on the independent seed-43 schedule.

The indexed job runs first. For analysis always pass the control job first.
The default is a local dry run. Use --check or --submit only with two idle nodes.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import index16_pair as old
from scripts.openbind.profiling import index16_pair_prepare as prep
from scripts.openbind.profiling import index16_seed_rank as rank
from scripts.openbind.profiling import index16_seed_smoke as prefix
from scripts.openbind.profiling import rerun, stack_seed_audit
from scripts.openbind.profiling import stack16_seed_pair as base
from scripts.openbind.profiling import stack16_seed_pair_reader as checks
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

SMOKE = "profiling/repeat-XwPclcp9/candidate/runs/compare-turbo-768-9891"
PROOF = "8bc2612962b23b25c65f01ae0776f1c872189d73a8846f8e2eaca72d7da9bfe9"
PLAN = "0106b02ffcdab888e3bfa9b6e788e0f1811cfb09d4c8a468b40c7d48d298c941"
HELPERS = "e8a333ef7b1e911e00c73790d391882d30db0656c3d6a1d5ab2c89e845767bf0"
READER = "e6f0dc35013568dec81e9fea11b2f75e3379a32c05f075cdc5078493ded13c61"
PREPARE = "3ac3d5cac363ea34331c11f44709e6733fbe676888752e0643e6dd7af8fb9bad"
PAIR_OUT = "0d540eccdade2e16a589555800a897c82bd25037c652bd28b331876999aee576"
LAUNCH_OUT = "3d1db7cedf5f25091a186a0faf62ca3fcecbcd2a2687646d76bb9b152c873d4c"

DISPATCH = """    raw = read(run / "dispatch.json")
    observed = counts(raw, key)
    calls = dispatch(run, indexed)
    for name in (*FIRST_COUNTS, BATCH_CALL):
        calls.pop(name, None)"""

# Launch order and comparison order are deliberately independent. During
# indexed verification the control is still pending and has no metrics yet.
ORDER = """    second, b, other = _arm(
        root, plan, KEYS[1], indexed_job, ref, pending=pending == KEYS[1]
    )
    if pending == KEYS[1]:
        return
    first, a, identity = _arm(
        root, plan, KEYS[0], control_job, ref, pending=pending == KEYS[0]
    )
"""


def evidence():
    path = prefix.seed.PILOT.with_name("group-index-batch-768-2x8-seed43-smoke.json")
    receipt = prefix.validate(prefix.pinned(path, PROOF), 9891)
    first = receipt["per_rank"][0][0]
    require(
        first["batch_fallbacks"] == 0
        and first["batch_calls"] * 2 == receipt["first_calls"]
    )
    return receipt["first_calls"]


def _reader(folder, helpers):
    pin = rank.adapt(folder, helpers)
    path = folder / "index16_pair.py"
    source = path.read_text()
    section = checks._section
    replace(
        path,
        READER,
        [
            (
                "9367/9368, and the new 9887 prefix",
                "audit 9673 and prefixes 9695 and 9891",
                1,
            ),
            ("job 9887", "job 9891", 1),
            (old.RANK, pin, 1),
            (old.PINS["stack16.py"], prefix.seed.reader.READER, 1),
            (checks.DELIVERY, rerun.sha(folder / "stack16_delivery.py"), 1),
            (prefix.ORIGINAL, rerun.sha(folder / "index16_smoke.py"), 1),
            (old.SMOKE, SMOKE, 1),
            ("FIRST = 20", rank.source(helpers), 1),
            ("for key in KEYS],", "for key in reversed(KEYS)],", 1),
            ("smoke.extract(prev, 9887)", "smoke.compare_reference(prev, 9891)", 1),
            (
                '        proof["first_calls"] == FIRST',
                '        proof["first_calls"] == FIRST\n'
                '        and proof["per_rank"][0][0]["batch_fallbacks"] == 0\n'
                '        and proof["per_rank"][0][0]["batch_calls"] * 2 == FIRST',
                1,
            ),
            ("heights, config, archive = ref", "heights, config, hashes = ref", 1),
            ("    calls = dispatch(run, indexed)", DISPATCH, 1),
            (
                section(
                    source,
                    "    match = compare(data, archive)",
                    "    stats = stack16.clean(",
                ),
                checks.ARM,
                1,
            ),
            ('match["same_rank_placement"]', 'summary["provenance"]["placement"]', 1),
            ("first_index_calls=FIRST if indexed else 0,", "**observed,", 1),
            (
                "prefix_job < control_job < indexed_job",
                "prefix_job < indexed_job < control_job",
                1,
            ),
            (
                "zip(KEYS, jobs, strict=True)",
                "zip(KEYS[::-1], jobs[::-1], strict=True)",
                1,
            ),
            (
                section(
                    source,
                    "    first, a, identity = _arm(",
                    "    require(identity == other,",
                ),
                ORDER,
                1,
            ),
            (
                "        reference_job=9368,\n        smoke_job=9367,",
                "        train_seed=43,\n        audit384_job=8502,\n"
                "        smoke_job=9695,",
                1,
            ),
            ("parent_job=8433,", "parent_job=8529,", 1),
            ("audit_job=8432,", "audit_job=9673,", 1),
            ("schedule_job=9007,", "schedule_job=9130,", 1),
            ("same_reference_placement=identity[1],", "same_pair_placement=True,", 1),
            (
                "extract(root, *jobs, pending=key)",
                "extract(root, *jobs[::-1], pending=key)",
                1,
            ),
        ],
    )


def _launcher(folder):
    guard = """    if not launcher:
        for old,new in (
            ("candidate-scale-control && -z", "candidate-scale-indexed && -z"),
            ("candidate-scale-indexed && ${AFTER_OK:-}",
             "candidate-scale-control && ${AFTER_OK:-}"),
        ):
            require(source.count(old)==1, "Changed scheduler dependency")
            source=source.replace(old,new)
"""
    replace(
        folder / "index16_pair_prepare.py",
        PREPARE,
        [
            (prep.PAIR_OUT, PAIR_OUT, 1),
            (prep.LAUNCH_OUT, LAUNCH_OUT, 1),
            ("    return source\n", guard + "    return source\n", 1),
        ],
    )
    anchor = "        if args.turbo_runtime:\n            setup += "
    hook = (
        "                    adapt(root, plan)\n"
        "                    if args.stack_16_optimizer:"
    )
    replace(
        folder / "rerun.py",
        prefix.RUNNER,
        [
            (anchor, prefix.base.PLACEMENT + anchor, 1),
            (
                hook,
                "                    adapt(root, plan)\n"
                "                    import index16_pair_prepare\n"
                "                    index16_pair_prepare.adapt(root, plan)\n"
                "                    if args.stack_16_optimizer:",
                1,
            ),
        ],
    )


def stage(root, receipt=None, helpers=None):
    if receipt is None:
        receipt = prefix.pinned(prefix.seed.PILOT, prefix.AUDIT)
    if helpers is None:
        helpers = evidence()
    # Reuse the seed-43 queue and compare the same two completed prefixes.
    # No optimizer adapter is selected in this campaign.
    folder = base.stage(Path(root), prefix.REFERENCE, SMOKE, receipt)
    for name in (*prep.EXTRA, "index16_pair_prepare.py"):
        src = rerun.HERE / name
        require(src.resolve(strict=True) == src and not (folder / name).exists())
        shutil.copyfile(src, folder / name)
    prefix._reader(folder, receipt)
    _reader(folder, helpers)
    _launcher(folder)
    return folder


def command(folder, hosts):
    args = prefix.command(folder, hosts)
    pos = args.index("--candidate-smoke")
    args[pos : pos + 1] = ["--stack-16-delivery", "--scale-after", prefix.REFERENCE]
    return args


def verify(plan):
    require(
        plan["jobs"]
        == [["candidate", old.KEYS[1], "off"], ["baseline", old.KEYS[0], "off"]]
        and plan["manifests"]
        == {
            "baseline/core": rerun.PHASE_CORE,
            "candidate/core": prefix.base.smoke.CORE,
            "baseline/helpers": HELPERS,
            "candidate/helpers": HELPERS,
        }
        and plan["launcher_sha256"] == PAIR_OUT
        and plan["patch_sha256"] == old.PATCH
        and plan["index_smoke_reference"] == SMOKE
        and plan["stack16_smoke_reference"] == prefix.REFERENCE
        and plan["stop"] == 400
        and plan["train_seed"] == 43
        and plan["audit_job"] == 9673
        and plan["parent_job"] == 8529
        and stack_seed_audit._hash(plan, canonical=True) == PLAN
    )


def launch(folder, hosts, action="dry"):
    require(action in ("dry", "check", "submit"))
    evidence()
    args = command(folder, hosts)
    cwd = folder.parents[2]
    dry = subprocess.check_output(args, cwd=cwd, text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    verify(plan)
    require(
        [
            s
            for s in dry.splitlines()
            if " candidate-scale-" in s and not s.startswith(" ")
        ]
        == [
            "candidate candidate-scale-indexed 100",
            "baseline candidate-scale-control 101",
        ]
    )
    if action == "dry":
        print(dry, end="")
    else:
        subprocess.run([*args, "--" + action], cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workers", nargs=2)
    flags = parser.add_mutually_exclusive_group()
    for mode in ("check", "submit"):
        flags.add_argument("--" + mode, dest="action", action="store_const", const=mode)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        launch(stage(Path(tmp).resolve() / "pilot"), args.workers, args.action or "dry")


if __name__ == "__main__":
    main()
