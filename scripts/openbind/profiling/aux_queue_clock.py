"""Passive auxiliary queue sensitivity for a one-host compiled 768 prefix.

From the staged pair root, use PYTHONPATH=candidate/src python3 -BS -m
scripts.openbind.profiling.aux_queue_clock JOB. Only numeric evidence leaves
the reader. Step arrays follow local rank order 0–7.

Queued ms estimates the delay between recording the embedding's end event
and the current stream reaching it. This includes previously queued work,
waits and calibration error. It is not a GPU busy-time measurement. The
post-rollout host interval includes any device work and synchronization.
Each cap assumes those intervals can overlap freely. The narrower pre-post
cap excludes any queue already extending past the host start of post-rollout.
Sensitivity holds other costs fixed and reselects the latest gradient arrival
independently on each step. It cannot predict stream contention or speedup.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts.openbind.profiling import phase_clock as clock

STEPS = range(clock.FIRST, clock.LAST + 1)
LABELS = (
    "_rollout",
    "aux_heads",
    "aux_embedding",
    "post_rollout",
    "_train_diffusion",
    "_sync_and_average_grads",
)


def parse(record):
    """Check both timelines. The returned arrival stamps must stay private."""
    clock.validate(record)
    spans = defaultdict(list)
    for span in record["spans"]:
        if span["label"] in LABELS:
            spans[span["step"]].append(span)
    rows = []
    for step in STEPS:
        group = spans[step]
        clock.require(tuple(s["label"] for s in group) == LABELS)
        for axis in ("host_ns", "cuda_ms"):
            rollout, heads, embedding, post, train, sync = [s[axis] for s in group]
            clock.require(
                rollout[0]
                <= heads[0]
                <= embedding[0]
                <= embedding[1]
                <= heads[1]
                <= rollout[1]
                <= post[0]
                <= post[1]
                <= train[0]
                <= train[1]
                <= sync[0]
            )
        end, post, sync = group[2], group[3]["host_ns"], group[-1]
        a, b = end["host_ns"]
        clock.require(a < b and post[0] < post[1])
        delay = clock.host_ns(record, end["cuda_ms"][1]) - b
        rows.append(
            (
                delay,
                post[1] - post[0],
                post[0] - b,
                sync["host_ns"][0],
                clock.host_ns(record, sync["cuda_ms"][0]),
            )
        )
    return rows


def validate(record):
    """Check one rank before accepting its prefix."""
    parse(record)
    return record


def _arrivals(times, caps, early):
    first, last = times.index(min(times)), times.index(max(times))
    shifted = [t - d for t, d in zip(times, caps, strict=True)]
    return dict(
        first_rank=first,
        last_rank=last,
        shifted_last_rank=shifted.index(max(shifted)),
        spread_ms=(times[last] - times[first]) / 1e6,
        first_cap_ms=caps[first] / 1e6,
        last_cap_ms=caps[last] / 1e6,
        reselected_ms=(times[last] - max(shifted)) / 1e6,
        pre_post_reselected_ms=(
            times[last] - max(t - d for t, d in zip(times, early, strict=True))
        )
        / 1e6,
    )


def summarize(records):
    """Summarize eight private clocks in rank order, all on one host."""
    clock.require(isinstance(records, (tuple, list)) and len(records) == 8)
    ranks = [parse(r) for r in records]
    rows = []
    last_host = last_stream = 0
    for step, group in zip(STEPS, zip(*ranks, strict=True), strict=True):
        delays, post, until_post, host, stream = zip(*group, strict=True)
        clock.require(last_host < min(host) and last_stream < min(stream))
        last_host, last_stream = max(host), max(stream)
        queued = [max(0, d) for d in delays]
        cap = [min(q, p) for q, p in zip(queued, post, strict=True)]
        early = [min(c, t) for c, t in zip(cap, until_post, strict=True)]
        rows.append(
            dict(
                step=step,
                queued_ms=[v / 1e6 for v in queued],
                post_host_ms=[v / 1e6 for v in post],
                cap_ms=[v / 1e6 for v in cap],
                pre_post_cap_ms=[v / 1e6 for v in early],
                negative_delays=sum(d < 0 for d in delays),
                host=_arrivals(host, cap, early),
                stream=_arrivals(stream, cap, early),
            )
        )

    def arrivals(axis):
        points = [r[axis] for r in rows]
        return dict(
            **{k: mean(p[k] for p in points) for k in points[0] if k.endswith("_ms")},
            changed_last=sum(p["last_rank"] != p["shifted_last_rank"] for p in points),
            at_least_150ms=sum(p["reselected_ms"] >= 150 for p in points),
        )

    return dict(
        first=clock.FIRST,
        last=clock.LAST,
        rank_updates=8 * len(rows),
        max_abs_drift_ms=max(abs(r["drift_ns"]) for r in records) / 1e6,
        max_uncertainty_ms=max(r["uncertainty_ns"] for r in records) / 1e6,
        negative_delays=sum(r["negative_delays"] for r in rows),
        means={
            k: mean(v for r in rows for v in r[k])
            for k in ("queued_ms", "post_host_ms", "cap_ms", "pre_post_cap_ms")
        },
        host=arrivals("host"),
        stream=arrivals("stream"),
        steps=rows,
    )


def extract(root, job):
    """Require the staged source, ordered prefix, sensors and complete receiver."""
    from scripts.openbind.profiling import graph_depth as graph
    from scripts.openbind.profiling import phase_energy, rerun

    root = Path(root).resolve()
    plan = graph.read(root / "plan.json")
    tools = root / "candidate/src/scripts/openbind/profiling"
    clock.require(
        plan.get("aux_queue_sha256")
        == rerun.AUX_QUEUE_SHA256
        == rerun.sha(tools / "aux_queue_clock.py")
        and plan["nodes"] == 1
        and plan["per_node"] == 8
        and "receiver_sha256" in plan
        and Path(phase_energy.__file__).resolve() == tools / "phase_energy.py"
    )
    proof = phase_energy.extract(root, job)
    folder = root / "observations/candidate-phases"
    data = summarize([graph.read(folder / f"phase-{r:05d}.json") for r in range(8)])
    for step, sync in zip(data["steps"], proof["sync_windows"], strict=True):
        clock.require(
            step["step"] == sync["step"]
            and all(
                step[k]["spread_ms"] == sync[k]["arrival_spread_ms"]
                for k in ("host", "stream")
            )
        )
    clock.require(data["rank_updates"] == proof["rank_updates"] and "receiver" in proof)
    return dict(
        **{
            k: proof[k]
            for k in (
                "job",
                "reference_job",
                "verified_draws",
                "compiled_calls",
                "nodes",
                "per_node",
                "limit_w",
            )
        },
        **data,
        crop=768,
        watts=proof["total"]["watts"],
        activity_pct=proof["total"]["activity_pct"],
    )


if __name__ == "__main__":
    try:
        clock.require(len(sys.argv) == 2)
        print(json.dumps(extract(Path.cwd(), int(sys.argv[1])), allow_nan=False))
    except Exception:
        sys.exit("Auxiliary queue prefix verification failed")
