"""Print a Markdown comparison of one or more depth-8 hopper_markers exports."""

import argparse
import json
import math
from collections import namedtuple
from pathlib import Path
from statistics import fmean, median

STEPS = range(221, 401)
PHASES = {
    "create_structure_features": "Structure",
    "create_msa_features": "MSA",
    "create_template_features": "Template",
    "collate": "Collate",
}
Wait = namedtuple("Wait", "slot last early ms phase ipc")
Job = namedtuple("Job", "request end ready stages last ipc")


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Invalid marker number")
    return value


def span(pair, origin):
    # timeline.extract rounds ms to three decimal places.
    a, b = (origin + round(1000 * number(x)) for x in pair)
    if b < a:
        raise ValueError("Inverted marker interval")
    return a, b


def receipt(ipc, wait):
    if ipc is None:
        return
    poll, recv, unpack, detach, calls = (
        number(ipc[k])
        for k in ("poll_ms", "recv_ms", "unpickle_ms", "detach_ms", "detach_calls")
    )
    if not (
        type(calls) is int
        and calls > 0
        and min(poll, recv) >= 0
        and 0 < detach <= unpack
        and poll + recv + unpack <= wait + 0.002
    ):
        raise ValueError("Invalid nested IPC timing")


def observations(report):
    """Join each request only to later draws of its own worker."""
    summary, timeline = report["summary"], report["timeline"]
    if (summary["depth"], summary["world_size"], summary["timed_updates"]) != (
        8,
        8,
        180,
    ) or set(timeline) != set(map(str, STEPS)):
        raise ValueError("Expected the full eight-rank depth-8 window")
    by_rank = [[] for _ in range(8)]
    origin = 0
    for step in STEPS:
        ranks = timeline[str(step)]["ranks"]
        if [r["rank"] for r in ranks] != list(range(8)):
            raise ValueError("Incomplete or unordered rank set")
        last = max(ranks, key=lambda r: number(r["arrival"]))
        for jobs, row in zip(by_rank, ranks, strict=True):
            stages = [
                (*span(row["worker"][k], origin), name) for k, name in PHASES.items()
            ]
            request, end = span(row["wait"], origin)
            ready = stages[-1][1]
            if ready > end + 1000:
                raise ValueError("Collation ended after receipt")
            ipc = row.get("ipc")
            receipt(ipc, (end - request) / 1000)
            jobs.append(Job(request, end, ready, stages, row is last, ipc))
        # Step timestamps are relative to the earliest prior rank boundary.
        origin += round(1000 * min(number(r["end"]) for r in ranks))

    result = []
    for rank, jobs in enumerate(by_rank):
        for i, (request, end, ready, _, last, ipc) in enumerate(jobs):
            start = max(request, ready)
            later = jobs[i + 1 : i + 8]
            phase = next(
                (name for job in later for a, b, name in job.stages if a <= start < b),
                "Unmarked",
            )
            early = request - ready >= 5_000_000 and len(later) == 7
            ms = max(0, end - start) / 1000
            result.append(Wait((STEPS[i], rank), last, early, ms, phase, ipc))
    if len({r.ipc is None for r in result}) != 1 or (
        "handoff" in summary and result[0].ipc is None
    ):
        raise ValueError("Partial IPC coverage")
    return result


def groups(rows, common):
    yield "All", rows
    yield "Last arrival", [r for r in rows if r.last]
    early = [r for r in rows if r.early]
    yield "Early", early
    for phase in ("MSA", "Structure", "Template", "Collate", "Unmarked"):
        selected = [r for r in early if r.phase == phase]
        if selected:
            yield "Early · " + phase, selected
    if common is not None:
        yield "Early in all runs", [r for r in early if r.slot in common]


def msa_share(draws):
    if not draws:
        return "—"
    n = sum(r.phase == "MSA" for r in draws)
    return f"{n}/{len(draws)} ({n / len(draws):.1%})"


def render(reports):
    variants = [(name, observations(data)) for name, data in reports]
    common = None
    if len(variants) > 1:
        common = set.intersection(
            *({r.slot for r in rows if r.early} for _, rows in variants)
        )
    lines = [
        "# Trainer waits after collation at depth 8",
        "",
        "Each draw is one rank on one update from 221–400. Wait starts at the "
        "later of the trainer request and worker collation end. It ends when "
        "the iterator returns. Last arrival selects the last rank to enter the "
        "first gradient reduction on each update.",
        "",
        "Early draws finished collation at least 5 s before the request. "
        "They exclude updates 394–400 so all seven later draws are observable. "
        "Phases identify what the same worker was doing for a later draw at "
        "wait start. MSA means multiple sequence alignment preparation. "
        "Unmarked time may include other work.",
        "",
        "| Run | Draws selected | Count | Mean ms | Median ms | p95 ms | "
        "Over 500 ms | MSA / selected | MSA / waits over 500 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ipc = []
    for label, rows in variants:
        for group, subset in groups(rows, common):
            prefix = f"| {label} | {group} | {len(subset)} |"
            if not subset:
                lines.append(prefix + " — | — | — | 0 | — | — |")
                continue
            ms = sorted(r.ms for r in subset)
            long = [r for r in subset if r.ms > 500]
            shares = (
                "— | —" if "·" in group else f"{msa_share(subset)} | {msa_share(long)}"
            )
            lines.append(
                f"{prefix} {fmean(ms):.2f} | {median(ms):.2f} | "
                f"{ms[math.ceil(len(ms) * 0.95) - 1]:.2f} | {len(long)} | {shares} |"
            )
            if subset[0].ipc is not None:
                values = [
                    fmean(r.ipc[k] for r in subset)
                    for k in (
                        "poll_ms",
                        "recv_ms",
                        "unpickle_ms",
                        "detach_ms",
                        "detach_calls",
                    )
                ]
                ipc.append(
                    prefix
                    + "".join(f" {v:.2f} |" for v in values)
                    + f" {values[3] / values[2]:.1%} |"
                )
    if common is not None:
        lines.extend(
            [
                "",
                "Early in all runs selects rank and update pairs early in every run.",
            ]
        )
    if ipc:
        lines.extend(
            [
                "",
                "## Measured trainer IPC",
                "",
                "Only runs with IPC receipts appear below. Means cover the entire "
                "fetch. Unpickling includes descriptor receipt. The share divides "
                "total descriptor time by total unpickle time.",
                "",
                "| Run | Draws selected | Count | Poll ms | Receive ms | "
                "Unpickle ms | Descriptor ms | Descriptors per draw | Share |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *ipc,
            ]
        )
    lines.extend(
        [
            "",
            "These overlaps cannot establish a cause or predict training speed.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", nargs="+", type=Path)
    args = parser.parse_args()
    print(render([(p.stem, json.loads(p.read_bytes())) for p in args.exports]))
