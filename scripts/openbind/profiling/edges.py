"""Match CUDA stream waits to event records. Keep unknown and ambiguous IDs."""

# ruff: noqa: E501
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path


def extract(folder):
    report = json.loads((folder / "analysis.json").read_text())
    with closing(
        sqlite3.connect(f"file:{folder}/window.sqlite?mode=ro", uri=True)
    ) as db:
        markers = {
            int(u.split("/")[0][1:]): t
            for u, t in db.execute(
                "SELECT coalesce(e.text,s.value),e.start FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId=s.id WHERE coalesce(e.text,s.value) GLOB 'u*/r*/c*/*/ema'"
            )
        }
        types = dict(db.execute("select id,name from ENUM_CUPTI_SYNC_TYPE"))
        matches = [
            i for i, n in types.items() if "WAIT" in n.upper() and "EVENT" in n.upper()
        ]
        if len(matches) != 1:
            raise ValueError(types)
        src = defaultdict(list)
        keys = "globalPid,deviceId,contextId,eventId,eventSyncId"
        for *key, stream in db.execute(
            f"select {keys},streamId from CUPTI_ACTIVITY_KIND_CUDA_EVENT"
        ):
            src[tuple(key)].append(stream)
        streams = dict(
            db.execute(
                "select streamId,count(*) from CUPTI_ACTIVITY_KIND_KERNEL group by streamId"
            )
        )
        primary = max(streams, key=streams.get)

        def label(stream):
            return (
                "primary"
                if stream == primary
                else "aux"
                if stream in streams
                else "no kernels"
            )

        data = {}
        for u in range(report["requested_steps"][0], report["requested_steps"][1] + 1):
            counts = Counter()
            for *key, target in db.execute(
                f"select {keys},streamId from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where syncType=? and start>=? and start<?",
                (matches[0], markers[u], markers[u + 1]),
            ):
                if key[-2:] == [4294967295, 4294967295]:
                    counts["sentinel"] += 1
                    continue
                source = src.get(tuple(key), [])
                if len(source) != 1 or None in key:
                    counts["unresolved"] += 1
                elif source[0] == target:
                    counts["same"] += 1
                else:
                    counts[label(source[0]) + " to " + label(target)] += 1
            data[u] = counts
        return data


root = Path(sys.argv[1])
registry = json.loads((root / "evidence.json").read_text())
paths = {
    int(j): Path(d)
    for j, d, _ in map(str.split, (root / "jobs").read_text().splitlines())
}
for code in registry:
    if code.startswith("S"):
        f = paths[registry[code]] / ("rank-1" if code == "S07" else "rank-0")
        print(json.dumps({code: extract(f)}), flush=True)
