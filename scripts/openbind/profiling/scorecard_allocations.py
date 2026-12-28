"""Validate Slurm job boundaries against the matched H100 timing receipts.

Use --jobs to request only the completed pairs on disk. Pipe the allocation
rows to this module without arguments. The exported integers contain no
absolute timestamps, host names, user data or scheduler identifiers beyond
the training jobs already present in the timing reports.
"""

import json
import re
import sys
from datetime import datetime

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling.job_overhead import ID, ISO, require


def expected(root=card.ROOT):
    pairs = {}
    for crop, specs in card.groups(root).items():
        for spec in specs:
            path = root / f"{spec.timing}.json"
            if spec.optional and not path.exists() and not path.is_symlink():
                continue
            record = card.read(path)
            card.timing(spec, crop, record, root=root)
            for key, job in zip(spec.roles, spec.jobs, strict=True):
                arm = record[key]
                total = arm["all_updates_seconds"]
                require(
                    job not in pairs
                    and type(job) is int
                    and arm["job"] == job
                    and 0 < arm["timed_seconds"] < total
                    and 0 < arm["warmup_seconds"] < total
                    and total <= arm["timed_seconds"] + arm["warmup_seconds"] + 0.001
                )
                pairs[job] = (spec.jobs, spec.ranks, total)
    require(pairs)
    return pairs


def extract(rows, pairs):
    times = {}
    jobs = []
    for row in rows:
        job, state, code, start, end, elapsed, nodes, allocated = row.strip().split("|")
        require(
            re.fullmatch(ID, job)
            and int(job) in pairs
            and int(job) not in times
            and (state, code) == ("COMPLETED", "0:0")
            and re.fullmatch(ISO, start)
            and re.fullmatch(ISO, end)
            and re.fullmatch(ID, elapsed)
        )
        job, elapsed = int(job), int(elapsed)
        _, ranks, total = pairs[job]
        a, b = datetime.fromisoformat(start), datetime.fromisoformat(end)
        keys = [item.split("=", 1)[0] for item in allocated.split(",")]
        resources = dict(item.split("=", 1) for item in allocated.split(","))
        require(
            (b - a).total_seconds() == elapsed
            and elapsed + 1 >= total
            and len(keys) == len(resources)
            and ranks in (8, 16)
            and nodes == str(ranks // 8) == resources.get("node")
            and resources.get("gres/gpu") == str(ranks)
        )
        times[job] = (a, b)
        jobs.append(dict(job=job, ranks=ranks, elapsed_s=elapsed))
    require(times.keys() == pairs.keys())
    for first, last in {tuple(sorted(pair)) for pair, _, _ in pairs.values()}:
        require(times[first][1] <= times[last][0])
    return dict(version=1, jobs=sorted(jobs, key=lambda x: x["job"]))


def main(args):
    pairs = expected()
    if args == ["--jobs"]:
        print(",".join(map(str, sorted(pairs))))
    else:
        require(not args)
        print(json.dumps(extract(sys.stdin, pairs), indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (KeyError, TypeError, ValueError):
        sys.exit("Invalid timing receipts or incomplete Slurm accounting")
