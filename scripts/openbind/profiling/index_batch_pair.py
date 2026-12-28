"""Rehearse the batched index pair in a private copy of the 9310 harness."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import index_batch_clock as clock
from scripts.openbind.profiling import index_batch_compare as comparison
from scripts.openbind.profiling import index_batch_live as live
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_index_pair as old
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

PATCH = "ac4651b9ba609da120833e8a8b4221796f9d09eb02688914f3b6b2b047a750f4"
PROOF = "df46d25fd7a983ce3fd020411ba718cdd5dded58b261428151dfc201cc75c5c2"
READER = "stack_index_pair.py"
RANK = "stack_index_pair_rank.py"
PREPARE = "stack_index_pair_prepare.py"
RECEIVER = "5e4e0712b97410487103c68f4ff74bd7d2e1f69ae02e974e83181675c781dc14"
FILES = {
    READER: "cbc7f8c480c0bfdc883dfbb21d130247fe3573194eac23e30efd53023a7c37c8",
    PREPARE: "44dc8aa9eb301905459c99b2dc5a0f916a8173482e21447ee81d3f09f0d712cb",
    RANK: old.RANK,
    "receiver_pair.py": RECEIVER,
    "receive_rank.py": rerun.RECEIVE_RANK_SHA256,
}
UPSTREAM = "repeat-ih3aUJq7"
REPEAT_PARENT = 9662
RECEIPT = "2993c1ec14c291af319d3177c8ded1b239de8f7f7bce76a785dea3d546c6adc8"
ENTRY = "3a1e1282dfc004e3635afc9f09aec9a4a14e0f3fc9e68a92d919b8eb6b39d200"
REPORT = "289a42c362ee05f9d25b7aea04b3ba099f243a8aa72f61994e205392e40b9906"
HELPERS = "57f5942752b1aaf755bcc85386e8483dd4f4b89541649c028b74c3e8cad874c6"


def prior():
    clock.prior()
    path = (
        rerun.ROOT
        / "docs/research/profiling/hopper-20261225/group-index-batch-768-clock.json"
    )
    require(path.resolve(strict=True) == path and rerun.sha(path) == RECEIPT)
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(comparison.compare(data, 9723)[-1])


def stage(root):
    """Keep the smoke core, discard its live observer and count only batch one."""
    folder = live.stage(root)
    for name, pin in FILES.items():
        src, dst = rerun.HERE / name, folder / name
        require(
            src.resolve(strict=True) == src
            and rerun.sha(src) == pin
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
    split = "                self.expected.append(rerun.INDEX_CALL)"
    count = (
        split
        + """
                check = source._checked_index_batch

                def checked(*args, **kwargs):
                    result = check(*args, **kwargs)
                    pair.require(result is True, "Unexpected first batch fallback")
                    self.record(pair.BATCH_CALL)
                    return result

                self.stack.enter_context(
                    patch.object(source, "_checked_index_batch", checked)
                )
                self.expected.append(pair.BATCH_CALL)"""
    )
    replace(folder / RANK, old.RANK, [(split, count, 1)])
    anchor = "    calls.pop(rerun.INDEX_CALL, None)"
    audit = (
        anchor
        + """
    require(
        calls.pop(BATCH_CALL, None) == (4 if indexed else None),
        "Unmatched batched checks in first dispatch",
    )"""
    )
    replace(
        folder / READER,
        FILES[READER],
        [
            ("repeat-uYiwwCXy", UPSTREAM, 1),
            ("9452", "9721", 9),
            ("9721 < jobs[0]", "9723 < jobs[0]", 1),
            ("group-index-768-smoke.json", "9721 prefix with staged hashes", 1),
            (old.PROOF, PROOF, 1),
            (old.PATCH, PATCH, 1),
            (old.RANK, ENTRY, 1),
            (
                "SOURCE = rerun.",
                'BATCH_CALL = "_checked_index_batch"\nSOURCE = rerun.',
                1,
            ),
            (anchor, audit, 1),
            (
                "        first_index_calls=",
                "        first_batch_checks=4 if key == KEYS[1] else 0,"
                "\n        first_index_calls=",
                1,
            ),
        ],
    )
    require(rerun.sha(folder / RANK) == ENTRY and rerun.sha(folder / READER) == REPORT)
    return folder


def launch(folder, node):
    cmd = live.command(folder, node)
    i = cmd.index("--candidate-smoke")
    require(cmd[i + 1] == "--stack-index-check")
    cmd[i : i + 2] = ["--stack-index-pair", "--pairs", "1"]
    dry = subprocess.check_output(cmd, cwd=folder.parents[2], text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    require(
        plan["case"] == "stack-index-pair"
        and plan["jobs"]
        == [["baseline", old.KEYS[0], "off"], ["candidate", old.KEYS[1], "off"]]
        and plan["manifests"]
        == {
            "candidate/core": live.CORE,
            "baseline/core": rerun.PHASE_CORE,
            "candidate/helpers": HELPERS,
            "baseline/helpers": HELPERS,
        }
        and plan["patch_sha256"] == PATCH
        and plan["launcher_sha256"] == live.LAUNCH
        and plan["stack_index_rank_sha256"] == ENTRY
        and plan["index_patch_sha256"] == live.BATCH
        and plan["index_verifier_sha256"] == live.VERIFIER
        and plan["receiver_sha256"] == rerun.RECEIVER_SHA256
        and plan["stop"] == 400
        and "baseline candidate-control 100" in dry
        and "candidate candidate-index 101" in dry
    )
    return cmd, dry


def repeat_counts(i):
    """First rank-zero draw on seed 43, including work measured in both arms."""
    return dict(
        first_index_calls=24 * i,
        first_batch_checks=12 * i,
        first_index_groups=12,
        first_index_completed=1,
        first_index_splits=24,
    )


def validate(data, jobs, *, seed43=False):
    """Check exported identity, measured coverage and parity evidence."""
    require(
        type(seed43) is bool
        and len(jobs) == 2
        and all(type(v) is int for v in jobs)
        and (9731 if seed43 else 9723) < jobs[0] < jobs[1]
    )
    return _validate_roles(data, jobs, seed43=seed43)


def _validate_roles(data, jobs, *, seed43):
    """Compare control then indexed records after validating submission order."""
    from scripts.openbind.profiling.phase_followup import numeric

    def fixed(record, expected):
        require(
            type(record) is dict
            and all(
                type(record.get(k)) is int and record[k] == v
                for k, v in expected.items()
            )
        )

    header = dict(
        reference_job=9310,
        smoke_job=9721,
        depth=8,
        crop=768,
        world_size=8,
        updates=200,
        timed_updates=180,
    )
    if seed43:
        header.update(
            train_seed=43,
            parent_job=REPEAT_PARENT,
            audit384_job=9634,
            audit_job=9635,
            dispatch_reference=9310,
            reference_job=jobs[0],
        )
    fixed(data, header)
    require(
        numeric(data)
        and data.keys() == header.keys() | {"control", "indexed", "comparison"}
    )
    for i, (role, job) in enumerate(zip(("control", "indexed"), jobs, strict=True)):
        row = data[role]
        counts = (
            repeat_counts(i)
            if seed43
            else dict(first_index_calls=8 * i, first_batch_checks=4 * i)
        )
        fixed(
            row,
            dict(
                job=job,
                timed_valid_tokens=820614 if seed43 else 810930,
                **counts,
            ),
        )
        require("first_clip_calls" not in row)
        fixed(
            row.get("checkpoint"), dict(step=400, model_entries=4890, adam_slots=4147)
        )
        for key, deliveries in (("warmup", 160), ("timed", 1440)):
            fixed(row["receiver"][key], dict(deliveries=deliveries))
    fixed(
        data["comparison"],
        dict(
            matched_samples=1600,
            matched_rank_heights=1600,
            compiled_calls_per_run=51200,
            graphs_per_rank=1,
            matched_replay_ranks=8,
            lr_updates=200,
        ),
    )
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for action in ("check", "submit"):
        mode.add_argument("--" + action, action="store_true")
    cli.add_argument("node")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "snapshot")
        cmd, dry = launch(folder, args.node)
        if args.check or args.submit:
            prior()
            subprocess.run(
                [*cmd, "--submit" if args.submit else "--check"],
                cwd=folder.parents[2],
                check=True,
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
