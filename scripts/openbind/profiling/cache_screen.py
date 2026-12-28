"""Measure input reuse and upper bounds before allocating an immutable cache.

Run from the private depth-12 campaign with PYTHONPATH=candidate/src.
Export counts only. No draw, structure or file identifiers leave the host.
"""

import argparse
import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path
from statistics import fmean


def require(predicate):
    if not predicate:
        raise ValueError("Input delivery evidence mismatch")


def reuse(rows, limit):
    """One initially empty LRU per rank, entry-count limit only."""
    store = OrderedDict()
    hits = []
    for key in rows:
        hits.append(key in store)
        store[key] = None
        store.move_to_end(key)
        if len(store) > limit:
            store.popitem(last=False)
    return hits


def waits(producers, consumers, savings):
    """Keep observed submits, service overhead, handoff and requests fixed."""
    previous = available = producers[0]["start"]
    unchanged = not any(savings)
    ready = 0
    result = []
    for p, c, saving in zip(producers, consumers, savings, strict=True):
        gap = p["start"] - max(previous, c["submit"])
        cost = p["done"] - p["start"] - saving
        handoff = c["ready"] - p["done"]
        require(min(gap, cost, handoff, saving) >= 0)
        available = max(available, c["submit"]) + gap + cost
        ready = max(ready, available + handoff)
        require(ready <= c["ready"])
        if unchanged:
            require(ready == c["ready"])
        result.append(max(0, ready - c["request"]))
        previous = p["done"]
    return result


def describe(rows):
    grouped = list(zip(*(r[20:] for r in rows), strict=True))
    return dict(
        late_draws=sum(v > 0 for group in grouped for v in group),
        sum_max_late_s=sum(max(group) for group in grouped) / 1e9,
        max_late_s=max(map(max, grouped)) / 1e9,
    )


def model(inputs, draws, replay=None):
    require(len(inputs) == len(draws) == 8)
    cases = {}
    for rank, (producers, consumers) in enumerate(inputs):
        require(len(producers) == len(consumers) == len(draws[rank]) == 200)
        stages = [p["structure_ns"] for p in producers]
        archive = [p["archive"]["native_ns"] for p in producers]
        cold = [row["pdb_id"][0] for row in draws[rank]]
        removals = {
            "observed": [0] * 200,
            "all_archive": archive,
            "all_structure": stages,
        }
        if replay:
            savings = [0] * 200
            if rank in replay:
                row = replay[rank]
                warm = sum(p["archive"]["native_members"] for p in producers[:20])
                timed = sum(p["archive"]["native_members"] for p in producers[20:])
                require(row["all"]["members"] == warm + timed)
                require(row["timed"]["members"] == timed)
                savings[20:] = [
                    min(t, budget)
                    for t, budget in zip(
                        row["timed_hit_decode_ns"], archive[20:], strict=True
                    )
                ]
            removals["checked_decode_only"] = savings
        for cap in (16, 64, 200):
            hits = reuse(cold, cap)
            removals[f"repeat_{cap}"] = [
                x if h else 0 for h, x in zip(hits, stages, strict=True)
            ]
        for pct in (10, 25, 50):
            for name in ("all_archive", "repeat_16", "repeat_64"):
                removals[f"{name}_pct{pct}"] = [x * pct // 100 for x in removals[name]]
        for name, removal in removals.items():
            case = cases.setdefault(name, dict(wait=[], removed_service_ns=0, hits=0))
            case["wait"].append(waits(producers, consumers, removal))
            case["removed_service_ns"] += sum(removal[20:])
            case["hits"] += sum(x > 0 for x in removal[20:])
    measured = [p for ps, _ in inputs for p in ps[20:]]
    return dict(
        service=dict(
            draws=len(measured),
            archive_mean_ms=fmean(p["archive"]["native_ns"] for p in measured) / 1e6,
            major_faults=sum(
                p["after"]["major"] - p["before"]["major"] for p in measured
            ),
            minor_faults=sum(
                p["after"]["minor"] - p["before"]["minor"] for p in measured
            ),
            migrated=sum(p["before"]["cpu"] != p["after"]["cpu"] for p in measured),
            affinity_sizes=sorted({p["after"]["affinity"] for p in measured}),
            min_shm_gib=min(p["after"]["shm_free"] for p in measured) / 2**30,
        ),
        scenarios={
            name: dict(
                **describe(case["wait"]),
                removed_service_s=case["removed_service_ns"] / 1e9,
                draws_with_savings=case["hits"],
            )
            for name, case in cases.items()
        },
    )


def cache_receipt(folder):
    """Check the archived source list and all staged files before reporting."""
    require(re.fullmatch(r"ordered-[a-zA-Z0-9]{8}", folder.name))
    require(folder.resolve(strict=True) == folder)
    expected = "dc04e4efacb2058e7c4077f6bce9e065cb4b769a1eaf45323956c86de14b00b9"
    raw = (folder / "inputs.sha256").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected)
    for line in raw.decode().splitlines():
        digest, name = line.split("  ")
        require(hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest)
    job = int((folder / "id").read_text())
    path = folder / f"result-{job}.json"
    require(path.resolve(strict=True) == path)
    result = json.loads(path.read_bytes())
    require(
        result["job"] == job == 10491
        and result["manifest"] == expected
        and result["limit_bytes"] == 2**31
        and [r["rank"] for r in result["ranks"]] == [2, 3]
    )
    for row in result["ranks"]:
        hits = row["timed_hit_decode_ns"]
        require(len(hits) == 180 and all(type(t) is int and t >= 0 for t in hits))
        require(sum(hits) / 1e9 == row["timed"]["hit_decode_s"])
    return result


def extract(root, cache=None):
    from scripts.openbind import check_audit
    from scripts.openbind.profiling import compare_runs, zip_suffix

    stage = root.parents[1]
    jobs = (10322, 10323)
    summary = zip_suffix.extract(root, *jobs)
    require(summary["matched_samples"] == 1600 and summary["depth"] == 12)
    audit, _ = check_audit.load_audit(stage / "audit-8047", 2)
    check_audit.preflight(stage / "runs/parent-cueq-384-8051", audit, 384, 42)
    draws = [rank[200:] for rank in audit]
    keys = [r["pdb_id"][0] for rows in draws for r in rows]
    data = dict(jobs=jobs, distinct_structures=len(set(keys)), draws=len(keys))
    replay = None
    if cache:
        data["cache"] = cache_receipt(root.parent / cache)
        replay = {r["rank"]: r for r in data["cache"]["ranks"]}
    for side, job in zip(("baseline", "candidate"), jobs, strict=True):
        folder = compare_runs.attempt(root, side, zip_suffix.KEY)
        require(int((folder / "id").read_text()) == job)
        check_audit.compare(audit, compare_runs.run_path(folder), 1)

        def read(rank, name, folder=folder):
            path = folder / f"rank-{rank}" / (name + ".json")
            require(path.resolve(strict=True) == path)
            return zip_suffix.graph.read(path)

        data[side] = model(
            [(read(r, "producer"), read(r, "consumer")) for r in range(8)],
            draws,
            replay,
        )
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=str)
    options = cli.parse_args()
    print(json.dumps(extract(Path.cwd(), options.cache), indent=2, allow_nan=False))
