"""Read-only audit on a CPU worker with access to original rank logs and SQLite."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

if not __package__:
    from verify_observations import check, near
else:
    from scripts.openbind.profiling.verify_observations import check, near


def inspect_trace(db, trace):
    # Resolve actual EMA timestamps in SQLite, independent of the NVTX tag parser.
    edges = {}
    for (
        ts,
        text,
    ) in db.execute("""select n.start, coalesce(n.text,s.value) from NVTX_EVENTS n
        left join StringIds s on n.textId=s.id
        where coalesce(n.text,s.value) like 'u%/ema'"""):
        if text.split("/")[1] == f"r{trace['rank']}":
            step = int(text.split("/")[0][1:])
            check(step not in edges, "Duplicate EMA boundary")
            edges[step] = ts
    lo, hi = edges[233], edges[238]
    # Sweep all device intervals with a running maximum, without using the
    # extractor's attribution, correlation or window implementation.
    queries = []
    for kind in ("KERNEL", "MEMCPY", "MEMSET"):
        table = "CUPTI_ACTIVITY_KIND_" + kind
        if db.execute("select 1 from sqlite_master where name=?", (table,)).fetchone():
            queries.append(f"select start,end from {table} where start<:hi and end>:lo")
    query = " union all ".join(queries) + " order by 1"
    if "all_kernels" in trace:
        symbols = dict(db.execute("select id,value from StringIds"))
        query_totals = """select demangledName,shortName,count(*),
        sum(min(end,:hi)-max(start,:lo))
        from CUPTI_ACTIVITY_KIND_KERNEL where start<:hi and end>:lo and end>start
        group by demangledName,shortName"""
        by_id = {}
        for full, short, calls, nanoseconds in db.execute(
            query_totals, {"hi": hi, "lo": lo}
        ):
            name = symbols.get(full) or symbols.get(short) or "unknown"
            token = hashlib.sha256(name.encode()).hexdigest()[:16]
            c, t = by_id.get(token, (0, 0))
            by_id[token] = (c + calls, t + nanoseconds)
        check(by_id.keys() == trace["all_kernels"].keys(), "Missing kernel symbols")
        for token, (calls, nanoseconds) in by_id.items():
            item = trace["all_kernels"][token]
            check(item["calls"] == calls, "Kernel launch count mismatch")
            near(nanoseconds / 1e6, item["ms"])
    steps = {k: [0, 0, edges[k]] for k in range(233, 238)}
    for start, end in db.execute(query, {"lo": lo, "hi": hi}):
        for k in steps:
            a, b = max(start, edges[k]), min(end, edges[k + 1])
            if b > a:
                bucket = steps[k]
                bucket[0] += b - a
                bucket[1] += max(0, b - max(a, bucket[2]))
                bucket[2] = max(bucket[2], b)
    for k, (work, busy, _) in steps.items():
        ref = trace["windows"][str(k)]
        near((edges[k + 1] - edges[k]) / 1e6, ref["wall_ms"])
        near(work / 1e6, ref["gpu_work_ms"])
        near(busy / 1e6, ref["gpu_busy_ms"])


def audit(root, export=None):
    if export:
        export.mkdir()
    total = traces = 0
    plan = json.loads((root / "plan.json").read_text())
    for side, key, _ in plan["jobs"]:
        attempt = Path((root / side / "plan" / key).read_text().splitlines()[-1])
        run = Path((attempt / "run").read_text().strip())
        for rank in range(plan["nodes"] * plan["per_node"]):
            doc = json.loads(
                (root / "observations" / key / f"gpu-{rank:05d}.json").read_text()
            )
            bounds = dict(doc["bounds"])
            rows = [
                json.loads(s)
                for s in (run / "metrics" / f"rank-{rank:05d}.jsonl")
                .read_text()
                .splitlines()
            ]
            check(rows[0]["device_assignment"] == doc["device"], "Wrong GPU")
            updates = [r for r in rows if r["event"] == "update"]
            check(len(updates) == 200, "Incomplete training")
            for row in updates:
                i = row["step"]
                near(bounds[i] - bounds[i - 1], row["seconds"])
                total += 1
    for side, key, _ in plan.get("profiles", []):
        base = Path((root / side / "plan" / key).read_text().splitlines()[-1])
        receipt = json.loads((root / "observations" / (key + ".json")).read_text())
        for trace in receipt["traces"]:
            path = base / f"rank-{trace['rank']}" / "window.sqlite"
            with closing(
                sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            ) as db:
                if export:
                    if __package__:
                        from scripts.openbind.profiling.nsys_extract import extract
                    else:
                        from nsys_extract import extract
                    fresh, _ = extract(db, trace["rank"], 233, 237)
                    check(fresh["windows"] == trace["windows"], "Changed trace windows")
                    trace["all_kernels"] = fresh["all_kernels"]
                inspect_trace(db, trace)
                traces += 1
        if export:
            (export / (key + ".json")).write_text(json.dumps(receipt, allow_nan=False))
    return dict(rank_updates=total, sqlite_windows=5 * traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--export",
        type=Path,
        help="Re-extract complete kernel rankings into a new directory",
    )
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.export)))
