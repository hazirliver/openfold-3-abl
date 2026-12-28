"""Matched 15-update windows for the seed-43 two-host optimizer pair.

Emit a standalone reader with --emit COMPILED BATCHED --scale-after PATH
--optimizer-after PATH. Feed it to PYTHONPATH=candidate/src python3 -BS -
inside the completed campaign. Use verify(receipt, pair) offline with the
original anonymous pair report. Omissions describe one fixed schedule.
"""

import argparse
import hashlib
import inspect
import json
import math
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import paired_blocks, rerun
from scripts.openbind.profiling import stack16_seed_pair as builder
from scripts.openbind.profiling.hopper_checks import unique
from scripts.openbind.profiling.paired_blocks import (
    COUNT,
    FIRST,
    WIDTH,
    check,
    summarize,
)

FORMULAS = "683f0123523a034fffecf7dca2931b75508f0a814624a5885e8bd9b46ab93cf8"


def _hash(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _coverage(pair, audit):
    """Use the same strict identities for streamed and offline verification."""

    def expect(row, **fields):
        check(
            type(row) is dict
            and all(
                type(row.get(k)) is type(v) and row[k] == v for k, v in fields.items()
            )
        )

    identity = dict(
        train_seed=43,
        parent_job=8529,
        audit384_job=8502,
        audit_job=9673,
        schedule_job=9130,
        world_size=16,
        crop=768,
    )
    fixed = dict(
        **identity,
        depth=8,
        nodes=2,
        per_node=8,
        updates=200,
        timed_updates=180,
        matched_samples=3200,
        matched_prefix_heights=80,
        matched_chunk_heights=3200,
        compiled_calls_per_arm=102400,
        graphs_per_rank=1,
        same_pair_placement=True,
        background_delivery=True,
    )
    expect(pair, **fixed)
    check(
        pair.keys()
        == fixed.keys()
        | {"smoke_job", "optimizer_smoke_job", "compiled", "batched", "comparison"}
    )
    first, last = pair["smoke_job"], pair["optimizer_smoke_job"]
    jobs, means = [], []
    for index, role in enumerate(("compiled", "batched")):
        arm = pair[role]
        expect(
            arm,
            first_clip_calls=index,
            timed_updates=180,
            timed_crops=2880,
            timed_valid_tokens=audit["timed_valid_tokens"],
            checkpoint_step=400,
            lr=0.0003,
        )
        expect(arm.get("preclip"), count=3200)
        for key, count in (("warmup", 320), ("timed", 2880)):
            expect(arm.get("receiver", {}).get(key), deliveries=count)
        seconds = arm.get("seconds_per_update")
        check(type(seconds) in (int, float) and 0 < seconds < math.inf)
        jobs.append(arm.get("job"))
        means.append(seconds)
    check(
        all(type(n) is int for n in (first, last, *jobs))
        and 9673 < first < last < jobs[0] < jobs[1] < 10**9
    )
    expect(
        pair["comparison"],
        matched_replay_ranks=16,
        lr_updates=200,
        baseline=means[0],
        candidate=means[1],
    )
    return dict(
        **identity,
        jobs=jobs,
        smoke_job=first,
        optimizer_smoke_job=last,
        audit_sha256=audit["receipt_sha256"],
        training_sha256=_hash(pair),
    ), means


def _extract(root, jobs, pins):
    # Verify the seed-specific reader on both arms before importing it.
    for side in ("baseline", "candidate"):
        for name, sha in pins.items():
            path = root / side / "src" / "scripts/openbind" / name
            check(
                path.resolve(strict=True) == path
                and hashlib.sha256(path.read_bytes()).hexdigest() == sha
            )
    from scripts.openbind.profiling import stack16_optimizer as reader
    from scripts.openbind.summarize import read_rank

    check(
        Path(reader.__file__).resolve()
        == root / "candidate/src/scripts/openbind/profiling/stack16_optimizer.py"
    )
    plan = reader.read(root / "plan.json")
    audit = reader.delivery.CPU
    check(
        plan["case"] == "stack16-optimizer"
        and plan["train_seed"] == 43
        and plan["stack16_smoke_reference"] == reader.delivery.SMOKE
        and plan["optimizer_smoke_reference"] == reader.delivery.OPTIMIZER
        and plan["stack16_audit_sha256"] == audit["receipt_sha256"]
        and "gc_rank_sha256" not in plan
    )
    # This replays both prefix checks and the independent audit, height,
    # dispatch, placement, LR, delivery, resource and endpoint replay checks.
    pair = reader.extract(root, *jobs)
    identity, means = _coverage(pair, audit)
    check(identity["jobs"] == list(jobs))
    blocks = []
    for side, key, job in zip(reader.SIDES, reader.KEYS, jobs, strict=True):
        attempt = reader.compare_runs.attempt(root, side, key)
        run = reader.compare_runs.run_path(attempt)
        check(run == root / side / "runs" / f"compare-turbo-768-{job}")
        ranks = []
        for r in range(16):
            path = run / f"metrics/rank-{r:05d}.jsonl"
            check(path.resolve(strict=True) == path)
            _, rows, _, timed = read_rank(path, r, 16)
            check(
                list(rows) == list(range(201, 401))
                and timed == list(range(FIRST, FIRST + COUNT))
            )
            seconds = [rows[s]["seconds"] for s in timed]
            check(all(type(t) in (float, int) and 0 < t < math.inf for t in seconds))
            ranks.append(
                [math.fsum(seconds[i : i + WIDTH]) for i in range(0, COUNT, WIDTH)]
            )
        blocks.append([list(row) for row in zip(*ranks, strict=True)])
    return dict(**identity, rank_seconds=blocks, **summarize(blocks, means, world=16))


def _audit(audit):
    if audit is None:
        path = builder.prefix.smoke.PILOT
        check(path.resolve(strict=True) == path and path.is_file())
        audit = json.loads(path.read_bytes(), object_pairs_hook=unique)
    return builder.audit.validate(audit, 9673)


def verify(receipt, pair, *, audit=None):
    """Rebuild all rank maxima, paired deltas and omissions from the export."""
    identity, means = _coverage(pair, _audit(audit))
    blocks = receipt["rank_seconds"]
    expected = dict(
        **identity, rank_seconds=blocks, **summarize(blocks, means, world=16)
    )
    check(_hash(receipt) == _hash(expected))
    return receipt


def reader(jobs, plain, optimizer, *, audit=None):
    """Return a stream bound to the exact pair reader, jobs and CPU receipt."""
    builder._references(plain, optimizer)
    check(
        len(jobs) == 2
        and all(type(j) is int for j in jobs)
        and int(optimizer.rsplit("-", 1)[1]) < jobs[0] < jobs[1] < 10**9
    )
    source = Path(paired_blocks.__file__)
    check(source.resolve(strict=True) == source and rerun.sha(source) == FORMULAS)
    # Only the paired calculation is shared. The seed-42 reference job is
    # inapplicable to this pair, whose schedule comes from the CPU audit.
    formulas = source.read_text()
    common = formulas[formulas.index("import json") : formulas.index("SYNC =")]
    common += formulas[
        formulas.index("def check(") : formulas.index("def emit_reader(")
    ]
    with tempfile.TemporaryDirectory() as tmp:
        folder = builder.stage(Path(tmp) / "pair", plain, optimizer, _audit(audit))
        pins = {
            "profiling/" + name: rerun.sha(folder / name)
            for name in (
                "stack16.py",
                "stack16_optimizer.py",
                "stack16_delivery.py",
                "stack16_optimizer_smoke.py",
                "stack16_optimizer_rank.py",
                "stack16_delivery_rank.py",
                "hopper_tails.py",
                "compare_runs.py",
                "graph_depth.py",
                "suite.py",
                "prefix.py",
                "rerun.py",
            )
        }
        pins["profiling/queue_thread.py"] = builder.QUEUE
        for name in ("summarize.py", "check_audit.py"):
            pins[name] = rerun.sha(folder.parent / name)
    script = "import hashlib\n" + common
    script += "\n".join(inspect.getsource(f) for f in (_hash, _coverage, _extract))
    script += f"""
try:
    check(len(sys.argv) == 1)
    report = _extract(Path.cwd(), {tuple(jobs)!r}, {pins!r})
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))
except Exception as error:
    tb = error.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    sys.exit(f"Seed-43 check failed in {{tb.tb_frame.f_code.co_name}}:{{tb.tb_lineno}}")
"""
    compile(script, "stack16_seed_blocks", "exec")
    return script


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--emit", nargs=2, type=int, required=True, metavar=("COMPILED", "BATCHED")
    )
    cli.add_argument("--scale-after", required=True)
    cli.add_argument("--optimizer-after", required=True)
    args = cli.parse_args()
    sys.stdout.write(reader(args.emit, args.scale_after, args.optimizer_after))
