"""Read CUPTI files on a CPU worker. All input clocks use nanoseconds."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def dist(values):
    if not values:
        return None
    values.sort()
    return dict(
        n=len(values),
        p50=values[(len(values) - 1) // 2],
        p95=values[(95 * len(values) - 1) // 100],
        min=values[0],
        max=values[-1],
    )


def records(path):
    with path.open() as f:
        for line in f:
            kind, *numbers = line.rstrip().split("\t")
            yield kind, list(map(int, numbers))


def extract(folder):
    phases = json.loads((folder / "phases.json").read_text())
    with (folder / "symbols.tsv").open() as f:
        names = dict(line.rstrip("\n").split("\t", 1) for line in f)
    path = folder / "activity.tsv"
    counts = Counter()
    api = {}
    ext = {}
    version = None
    footer = None
    for kind, v in records(path):
        if footer is not None:
            raise ValueError("Data after footer")
        counts[kind] += 1
        if kind in ("R", "D"):
            api[kind, v[0]] = v[1]
        elif kind == "X":
            ext[v[0]] = phases[str(v[1])]
        elif kind == "Z":
            footer = dict(
                zip(
                    ("buffers", "saved", "dropped", "truncated", "errors", "failed"),
                    v,
                    strict=True,
                )
            )
        elif kind == "V":
            version = v
    if not footer or not version:
        raise ValueError("Missing version or footer")
    totals = Counter()
    by_phase = Counter()
    by_step = defaultdict(Counter)
    by_kernel = Counter()
    queues = defaultdict(list)
    streams = Counter()
    joined = tagged = invalid = 0
    for kind, v in records(path):
        if kind not in ("K", "M", "C"):
            continue
        cid, start, end, dev, ctx, stream, data, *tail = v
        if not start or end < start:
            invalid += 1
            continue
        streams[f"{dev}/{ctx}/{stream}"] += 1
        if kind == "K":
            by_kernel[names[str(data)]] += 1
        else:
            totals[kind] += data
            if kind == "C":
                totals[f"copyKind{tail[0]}"] += data
        rid = tail[1] if kind == "C" and tail[1] else cid
        tag = ext.get(cid) or ext.get(rid)
        if tag:
            tagged += 1
            step, _, _, _, phase = tag.split("/", 4)
            by_phase[phase] += 1
            by_step[step][kind] += 1
            if kind != "K":
                by_step[step][kind + "_bytes"] += data
        matched = False
        for source, key in (("R", rid), ("D", cid)):
            called = api.get((source, key))
            if called:
                matched = True
                queues[source + kind].append(start - called)
        joined += matched
    expected = footer["saved"] + 8 * (footer["buffers"] - footer["truncated"])
    complete = (
        not any(footer[k] for k in ("dropped", "truncated", "errors", "failed"))
        and version[0] == version[1]
        and not invalid
        and not counts["U"]
        and (folder / "buffers.bin").stat().st_size == expected
        and bool(streams)
    )
    return dict(
        complete=complete,
        version=version,
        footer=footer,
        counts=counts,
        bytes=totals,
        invalid=invalid,
        joined=joined,
        tagged=tagged,
        phases=by_phase,
        steps=by_step,
        streams=streams,
        kernels=by_kernel,
        api_entry_to_device_start_ns={k: dist(v) for k, v in queues.items()},
    )


if __name__ == "__main__":
    print(json.dumps(extract(Path(sys.argv[1])), sort_keys=True))
