"""Reverse the allocated-byte trace from the live blocks in a trusted snapshot."""

import json
import pickle
import sys
from collections import Counter
from pathlib import Path


def source(frames):
    for f in frames:
        path = f.get("filename", "")
        if "/openfold3/" in path and path.endswith(".py"):
            return Path(path).name + "#" + str(f["line"])
    return "other"


def peak(folder, rank):
    with (folder / "snapshot.pickle").open("rb") as f:
        snap = pickle.load(f)
    ev = snap["device_traces"][rank]
    last = [s for s in snap["segments"] if s["device"] == rank]
    active = {
        b["address"]: b["size"]
        for s in last
        for b in s["blocks"]
        if b["state"] == "active_allocated"
    }
    current = sum(active.values())
    sizes_by_address = active.copy()
    high = current
    index = len(ev)
    entries = Counter()
    for i in reversed(range(len(ev))):
        row = ev[i]
        action = row["action"]
        entries[action] += 1
        if action == "free_requested":
            assert row["addr"] not in sizes_by_address
            sizes_by_address[row["addr"]] = row["size"]
            current += row["size"]
        if action == "alloc":
            current -= sizes_by_address.pop(row["addr"])
        if current > high:
            high, index = current, i
    for row in reversed(ev[index:]):
        if row["action"] == "free_requested":
            active[row["addr"]] = row["size"]
        if row["action"] == "alloc":
            active.pop(row["addr"], None)
    assert sum(active.values()) == high
    at = Counter()
    sizes = Counter()
    for row in reversed(ev[:index]):
        if row["action"] == "alloc" and row["addr"] in active:
            n = active.pop(row["addr"])
            site = source(row.get("frames", []))
            at[site] += n
            sizes[(site, n)] += 1
    known = sum(at.values())
    return dict(
        peak=high,
        live_before=sum(active.values()),
        attributed=known,
        sites=at.most_common(20),
        blocks=sorted(
            [(n, count, site) for (site, n), count in sizes.items()], reverse=True
        )[:15],
        retained=len(ev),
        actions=entries,
        reserved_end=sum(s["total_size"] for s in last),
    )


if __name__ == "__main__":
    print(json.dumps(peak(Path(sys.argv[1]), int(sys.argv[2]))))
