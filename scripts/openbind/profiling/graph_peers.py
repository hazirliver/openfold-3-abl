"""Compare a verified candidate-nsys attempt with the other seven trainers.

PYTHONPATH="$C/src" python3 -B - "$attempt" [--clean "$run"] < graph_peers.py

Every duration uses one rank's own clock. Time to the first reduction starts
at that rank's EMA entry and does not establish absolute arrival order. The
first-to-second interval includes the first SUM, .item() and host work. Only
callback durations are available for clean training. Totals compare complete
rank windows, never the sum of per-step maxima. Use graph_trace separately to
verify GPU node coverage.
"""

import json
import math
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from statistics import median

from scripts.openbind.check_audit import FIELDS
from scripts.openbind.profiling import nsys_extract as ns
from scripts.openbind.profiling import rerun, timeline

STEPS = range(233, 238)
PHASES = (
    "ema",
    "wait",
    "run_trunk",
    "_rollout",
    "_train_diffusion",
    "loss",
    "backward",
    "clip_and_accumulate",
    "_sync_and_average_grads",
    "adam",
)


def require(ok):
    if not ok:
        raise ValueError("Inconsistent graph peer timings")


def metrics(run, rank, *, partial):
    suffix = ".partial" if partial else ""
    path = run / "metrics" / f"rank-{rank:05d}.jsonl{suffix}"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(
        rows[0]["event"] == "start"
        and rows[0]["step"] == 200
        and rows[0]["world_size"] == 8
        and all(r["rank"] == rank for r in rows)
    )
    updates = [r for r in rows if r["event"] == "update"]
    require([r["step"] for r in updates] == list(range(201, 245 if partial else 401)))
    results = {}
    for s in STEPS:
        row = updates[s - 201]
        (sample,) = row["microbatches"]
        seconds = row["seconds"]
        require(
            row["finite"] is True
            and type(seconds) in (float, int)
            and math.isfinite(seconds)
            and seconds > 0
            and sample["tokens"] == 384
            and type(sample["recycles"]) is int
            and sample["recycles"] in range(4)
        )
        results[s] = (round(seconds * 1e9), sample, row["lr"])
    return results


def durations(events, step, recycles):
    rows = events[step]
    require(len(rows["template"]) == recycles + 1)
    start = timeline.one(events[step - 1], "boundary")["time"]
    end = timeline.one(rows, "boundary")["time"]
    following = timeline.one(events[step + 1], "ema")["start"]
    phases = {key: timeline.one(rows, key) for key in PHASES}
    require(type(start) is int and type(end) is int and type(following) is int)
    for row in phases.values():
        a, b = row["start"], row["end"]
        require(
            type(a) is int and type(b) is int and start <= a < b <= end <= following
        )
        start = b
    sync = phases["_sync_and_average_grads"]
    calls = [r for r in rows["reduce"] if sync["start"] <= r["start"] < sync["end"]]
    require(len(calls) == 3)
    previous = sync["start"]
    for call in calls:
        a, b = call["start"], call["end"]
        require(type(a) is int and type(b) is int and previous <= a < b <= sync["end"])
        previous = b
    ema = phases["ema"]["start"]
    return dict(
        **{key: row["end"] - row["start"] for key, row in phases.items()},
        wall=following - ema,
        post_rollout=phases["_train_diffusion"]["start"] - phases["_rollout"]["end"],
        to_first_reduce=calls[0]["start"] - ema,
        first_reduce=calls[0]["end"] - calls[0]["start"],
        first_to_second_reduce=calls[1]["start"] - calls[0]["start"],
    )


def nvtx(path, rank_zero):
    """Compare elapsed host intervals, without subtracting unlike time bases."""
    uri = path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
    spans = {}
    with closing(sqlite3.connect(uri, uri=True)) as db:
        names = dict(ns.select(db, "StringIds", ["id", "value"]))
        cols = ["start", "end", "text", "textId"]
        for a, b, text, key in ns.select(db, "NVTX_EVENTS", cols):
            tag = ns.TAG.fullmatch(text or names.get(key) or "")
            if not tag or tag[5] not in PHASES:
                continue
            pair = int(tag[1]), tag[5]
            if pair[0] not in STEPS and pair != (238, "ema"):
                continue
            require(tag[2] == "0" and a < b and pair not in spans)
            spans[pair] = a, b
    errors = []
    for s in STEPS:
        expected = rank_zero[s]
        wall = spans[s + 1, "ema"][0] - spans[s, "ema"][0]
        errors.append(abs(wall - expected["wall"]))
        for key in PHASES:
            a, b = spans[s, key]
            errors.append(abs(b - a - expected[key]))
    # NVTX surrounds the marker timer and also includes the record_function hooks.
    require(max(errors) < 10 * ns.NS_PER_MS)
    return ns.ms(max(errors))


def compare(rows):
    return {
        key: dict(
            rank0=ns.ms(rows[0][key]),
            peer_median=ns.ms(median(r[key] for r in rows[1:])),
            peer_max=ns.ms(max(r[key] for r in rows[1:])),
        )
        for key in rows[0]
    }


def extract(attempt, clean=None):
    plan = json.loads((attempt.parent.parent / "plan.json").read_bytes())
    rerun.validate_graph_probe(plan)
    job = int((attempt / "id").read_text())
    name = Path((attempt / "run").read_text().strip()).name
    require(
        job > 0
        and name == f"compare-cueq-384-{job}"
        and (attempt / "partial-verified").is_file()
        and (attempt / "config").read_text().split()
        == ["cueq", "384", "nsys", "232", "238", "244", "0"]
        and json.loads((attempt / "prefix.json").read_bytes())
        == dict(first=201, last=244, ranks=8, matched=352)
    )
    run = attempt.parent / "runs" / name
    if clean is not None:
        require(clean.name == Path(plan["graph_probe_reference"]).name)
    recycles = {}
    ranks = []
    for rank in range(8):
        events = timeline.read(attempt / f"rank-{rank}/trainer.jsonl", rank)
        observed = metrics(run, rank, partial=True)
        control = metrics(clean, rank, partial=False) if clean else None
        data = {}
        for s, (dt, sample, lr) in observed.items():
            n = sample["recycles"]
            require(recycles.setdefault(s, n) == n)
            row = durations(events, s, n)
            row["callback"] = dt
            if control:
                elapsed, ref, clean_lr = control[s]
                require(
                    lr == clean_lr
                    and all(
                        sample[k] == ref[k] for k in (*FIELDS, "batch_idx", "recycles")
                    )
                )
                row["clean_callback"] = elapsed
            data[s] = row
        ranks.append(data)
    delta = nvtx(attempt / "rank-0/window.sqlite", ranks[0])
    totals = [{k: sum(r[s][k] for s in STEPS) for k in r[233]} for r in ranks]
    result = dict(
        job=job,
        max_nvtx_delta_ms=delta,
        totals_ms=compare(totals),
        steps=[
            dict(step=s, recycles=recycles[s], ms=compare([r[s] for r in ranks]))
            for s in STEPS
        ],
    )
    if clean:
        result["reference_job"] = int(clean.name.rsplit("-", 1)[1])
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2 and not (len(sys.argv) == 4 and sys.argv[2] == "--clean"):
        sys.exit("Pass an attempt directory and optional --clean RUN")
    try:
        reference = Path(sys.argv[3]) if len(sys.argv) == 4 else None
        print(json.dumps(extract(Path(sys.argv[1]), reference), allow_nan=False))
    except (
        OSError,
        sqlite3.Error,
        ValueError,
        TypeError,
        LookupError,
        ArithmeticError,
    ):
        sys.exit("Graph peer verification failed")
