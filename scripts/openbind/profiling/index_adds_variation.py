"""Compare scalar clipping across four matched single-node indexed runs.

Pipe --emit to python3 -BS - in the private profiling directory. Compare
--candidate-digest on two reads before setting PIN. Use --check or --report
on the six aggregate rows via stdin. No sample identifiers leave the archive.
"""

import argparse
import inspect
import json
import sys
from itertools import combinations
from pathlib import Path

from scripts.openbind.profiling import adds16_variation as prior
from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_adds_clip as clip
from scripts.openbind.profiling import index_batch_reverse as reverse
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_clip_check import digest
from scripts.openbind.profiling.stack_receiver_variation import _draws, _pair, power
from scripts.openbind.profiling.stack_seed_drift import verify_campaigns

JOBS = (9726, 9873, 9980, 9981)
PIN = "3bbec6a4f504c815d72d82f5281d86b7f45a9701c96b1003458a36d9c881cdf8"
TIMINGS = "15eba0b67d62f8ea7abc58ef3ea705b193215f4d64a03181235a95bd8ddeb1d7"
CAMPAIGNS = (
    (card.INDEX_BATCH, "repeat-3hMdWFoA", reverse.original.PLAN, reverse.trial.REPORT),
    (card.REVERSE_INDEX, "repeat-gPt0JyV5", reverse.PLAN, reverse.REPORT),
    (card.INDEX_ADDS, "repeat-dawdRAhw", clip.training.PLAN, clip.training.REPORT),
)


def _inputs():
    readers, arms = [], []
    for spec, folder, plan, staged in CAMPAIGNS:
        record = clip.clips.timing(spec)
        require(
            record["reference_job"] == 9310
            and record["world_size"] == record["depth"] == 8
            and record["crop"] == 768
            and not record.get("receiver_loop")
            and tuple(record[k]["job"] for k in spec.roles) == spec.jobs
        )
        if spec == card.INDEX_ADDS:
            require(
                record["index_smoke_job"] == 9721
                and record["combined_smoke_job"] == 9968
            )
            module = "stack_adds_pair"
            routes = zip(spec.roles, clip.training.base.KEYS, strict=True)
        else:
            require(record["smoke_job"] == 9721)
            module = "stack_index_pair"
            routes = (("indexed", "candidate-index"),)
        runs = []
        for role, key in routes:
            arm = record[role]
            require(
                arm["timed_valid_tokens"] == 810930
                and arm["preclip"]["count"] == 1600
                and arm["first_index_calls"] == 8
                and arm["first_batch_checks"] == 4
            )
            runs.append((arm["job"], key, digest([arm["preclip"], arm["loss"]])))
            arms.append(arm)
        # Both original extractors had campaign-specific edits at staging.
        script = prior._reader(module, plan, spec.jobs)
        local = rerun.sha(rerun.HERE / (module + ".py"))
        require(script.count(local) == 1)
        readers.append(
            (folder, spec.jobs, runs, script.replace(local, staged), digest(record))
        )
    require(
        tuple(a["job"] for a in arms) == JOBS
        and digest([(name, jobs, stamp) for name, jobs, _, _, stamp in readers])
        == TIMINGS
    )
    return readers, arms


def collect(readers):
    root = Path.cwd()
    verify_campaigns(root, readers)
    sys.path.insert(0, str(root / readers[0][0] / "candidate/src"))
    from scripts.openbind.profiling import (
        compare_runs,
        receiver_pair,
        stack_index_pair,
        stack_placement,
    )
    from scripts.openbind.summarize import compare

    power.stack = stack_placement
    arms, draws = {}, {}
    reference = None
    for folder, _, runs, _, _ in readers:
        base = root / folder
        plan = json.loads((base / "plan.json").read_bytes())
        for job, key, stamp in runs:
            run = compare_runs.run_path(compare_runs.attempt(base, "candidate", key))
            require(
                run
                == base / "candidate/runs" / f"compare-turbo-768-{job}"
                == run.resolve()
            )
            for rank in range(8):
                log = run / "metrics" / f"rank-{rank:05d}.jsonl"
                require(log.resolve(strict=True) == log)
            data = compare_runs.load_run(run)
            summary, batches, _, timed, _ = data
            config = stack_placement.runner(base, plan, run, summary["provenance"])
            valid = [x["valid_tokens"] for batch in batches.values() for x in batch]
            replay = stack_index_pair._replay(run)
            require(
                summary["finite"] is True
                and summary["world_size"] == len(replay) == 8
                and timed == list(range(221, 401))
            )
            if reference is None:
                reference, identity = data, (config, valid, replay)
            matched = compare(data, reference)
            require(
                identity == (config, valid, replay)
                and all(matched["input_matches"].values())
                and all(matched["provenance_matches"].values())
                and matched["lr_matches"]
                and (matched["speedup"] or matched["cross_node_ratio"])
            )
            arm = dict(job=job, **receiver_pair.tails(data))
            require(digest([arm["preclip"], arm["loss"]]) == stamp)
            arms[job], draws[job] = arm, _draws(data)
    return [
        _pair(arms[i], arms[j], draws[i], draws[j]) for i, j in combinations(arms, 2)
    ]


def emit():
    readers, _ = _inputs()
    v = clip.variation
    helpers = "\n".join(
        inspect.getsource(f)
        for f in (digest, verify_campaigns, _draws, v._gaps, v._delta, _pair, collect)
    )
    code = f"""import hashlib, json, math, subprocess, sys
from itertools import combinations
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
power = SimpleNamespace()
STEPS, CAP, N = {v.STEPS!r}, {v.CAP}, {v.N}
def require(ok, message=None):
    if not ok:
        raise ValueError(message)
{helpers}
try:
    print(json.dumps(collect({readers!r}), allow_nan=False))
except Exception as e:
    t = e.__traceback__
    while t.tb_next:
        t = t.tb_next
    name = t.tb_frame.f_code.co_name
    sys.exit(f"Variation check failed in {{name}} at {{t.tb_lineno}}")
"""
    compile(code, "index-adds-variation", "exec")
    return code


def validate(rows, *, candidate=False):
    require(type(rows) is list and len(rows) == 6)
    _, arms = _inputs()
    lookup = {}
    for row, (a, b) in zip(rows, combinations(arms, 2), strict=True):
        require(type(row) is dict)
        clip.variation._check_pair(row, a, b)
        clip.clips.bounds(a, b, row)
        x, y = a["preclip"]["maximum"], b["preclip"]["maximum"]
        require(abs(x - y) <= row["max_abs_rank_preclip_delta"] <= max(x, y))
        lookup[a["job"], b["job"]] = row
    # The shared unclipped subset varies by pair. Only whole-sample distances
    # satisfy the triangle inequality across all three runs.
    for triple in combinations(JOBS, 3):
        pairs = [lookup[p] for p in combinations(triple, 2)]
        for k in ("clip_disagreements", *clip.variation.DISTS):
            if "unclipped" not in k:
                a, b, c = sorted(row[k] for row in pairs)
                require(c <= a + b + 1e-12)
    proof = dict(clip.check(card.read(card.ROOT / f"{clip.STEM}-clip.json")))
    del proof["timing_sha256"]
    require(digest(rows[-1]) == digest(proof))
    require(digest(rows) == PIN or (candidate is True and PIN == ""))
    return rows


def report(rows):
    validate(rows)
    controls = [r for r in rows if r["right"] != JOBS[-1]]
    trials = [r for r in rows if r["right"] == JOBS[-1]]
    lines = [
        "# Clipping variation with batched indexing and ordered FP32 additions",
        "",
        f"[9726]({card.INDEX_BATCH.timing}.json), "
        f"[9873]({card.REVERSE_INDEX.timing}.json) and "
        f"[9980]({card.INDEX_ADDS.timing}.json) used original additions. "
        "9981 used ordered FP32 fusion on the same eight H100s as 9980. "
        "All four used batched indexing, the standard optimizer, background "
        "delivery, training seed 42 and parent 8051. All 1,600 draws, 200 "
        "learning rates and eight final replay files matched.",
        "",
        "| Measurement | Three control pairs | 9726 → 9981 | 9873 → 9981 | "
        "9980 → 9981 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in (
        *clip.clips.FIELDS,
        ("mean_abs_rank_loss_delta", "Loss per draw"),
    ):
        fmt = "d" if key == "clip_disagreements" else ".6f"
        base = [clip.clips.measure(r, key) for r in controls]
        values = [f"{clip.clips.measure(r, key):{fmt}}" for r in trials]
        span = f"{min(base):{fmt}}–{max(base):{fmt}}"
        lines.append(f"| {label} | {span} | {' | '.join(values)} |")
    metric = "mean_abs_rank_capped_delta"
    peak = max(controls, key=lambda r: r[metric])
    paired = trials[-1]
    delta = paired[metric] - peak[metric]
    contribution = clip.clips.measure(paired, "disagreement") - clip.clips.measure(
        peak, "disagreement"
    )
    lines += [
        "",
        "A disagreement means exactly one norm exceeded 10. Other rows "
        "show mean absolute differences at matched positions in updates 201–400. "
        "The contribution from disagreements divides their summed capped gaps "
        "by 1,600. Update loss averages eight ranks before taking differences.",
        "",
        f"Among controls, {peak['left']} → {peak['right']} had the largest "
        "mean capped gap. Relative to that pair, the gap for 9980 → 9981 "
        f"changed by {delta:+.5f}. The contribution from clipping disagreements "
        f"changed by {contribution:+.5f} and the contribution from all remaining "
        f"draws changed by {delta - contribution:+.5f}.",
        "",
        f"The [9980 → 9981 comparison]({clip.STEM}-clip.md) also shows "
        "earlier controls without batched indexing. The "
        f"[six comparisons]({clip.STEM}-variation.json) reuse runs on one seed. "
        "The observed range gives context only. "
        "Scalar norms cannot establish gradient direction or checkpoint equivalence.",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("emit", "candidate-digest", "check", "report"):
        mode.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    if args.emit:
        print(emit(), end="")
        return
    rows = json.load(sys.stdin, object_pairs_hook=unique)
    if args.candidate_digest:
        print(digest(validate(rows, candidate=True)))
    elif args.report:
        print(report(rows))
    else:
        print(json.dumps(validate(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
