"""Allowlisted per-collector metrics. Keep stacks and process names private."""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path


def millis(s):
    m = re.fullmatch(r"([0-9.]+)(s|ms|us|ns)", s)
    if not m:
        raise ValueError(s)
    return float(m[1]) * {"s": 1000, "ms": 1, "us": 0.001, "ns": 1e-6}[m[2]]


def pytorch(folder):
    ops = {}
    for line in (folder / "self_cpu_time_total").read_text().splitlines():
        parts = line.split()
        if len(parts) < 11 or not parts[0].startswith(("aten::", "cuda", "u236/")):
            continue
        if not parts[0].startswith(("aten::", "cuda")) and parts[0].count(".") > 0:
            continue
        if not parts[1].endswith("%"):
            continue
        try:
            ops[parts[0]] = dict(
                self_cpu=millis(parts[2]),
                cpu=millis(parts[4]),
                self_cuda=millis(parts[6]),
                cuda=millis(parts[8]),
                calls=int(parts[10]),
            )
        except ValueError:
            continue
    if not ops.get("aten::native_layer_norm"):
        raise ValueError("Missing operator")
    return ops


def perf(folder, role):
    stats = {}
    for row in csv.reader((folder / (role + ".csv")).read_text().splitlines()):
        if len(row) > 4:
            stats[row[2]] = [float(row[0]), float(row[4])]
    text = (folder / (role + ".report")).read_text()
    lost = int(re.search(r"Total Lost Samples: (\d+)", text)[1])
    counts = Counter()
    for sample in (folder / (role + ".stacks")).read_text().split("\n\n"):
        stack = []
        for frame in sample.splitlines()[1:]:
            parts = frame.split()
            if len(parts) < 2:
                continue
            name = parts[1].split("+")[0]
            if name.startswith("0x") or not re.fullmatch(
                r"[a-zA-Z_][a-zA-Z0-9_.:]{0,100}", name
            ):
                name = "unresolved"
            stack.append(name)
        if stack:
            counts[tuple(reversed(stack))] += 1
    return dict(
        stats=stats,
        lost=lost,
        samples=sum(counts.values()),
        stacks=[[list(k), v] for k, v in counts.items()],
    )


def memory(folder):
    import pickle

    with (folder / "snapshot.pickle").open("rb") as f:
        snap = pickle.load(f)
    by_site = Counter()
    for seg in snap["segments"]:
        for b in seg["blocks"]:
            if b["state"] == "active_allocated":
                site = next(
                    (f for f in b["frames"] if "/openfold3/" in f["filename"]), None
                )
                by_site[
                    Path(site["filename"]).name + "#" + str(site["line"])
                    if site
                    else "other"
                ] += b["size"]
    return dict(
        allocated=sum(by_site.values()),
        reserved=sum(s["total_size"] for s in snap["segments"]),
        live_sites=by_site.most_common(20),
        events=[len(d) for d in snap["device_traces"]],
    )


def cupti(folder):
    d = json.loads((folder / "activity/summary.json").read_text())
    return {
        k: d[k]
        for k in (
            "counts",
            "steps",
            "tagged",
            "complete",
            "version",
            "footer",
            "joined",
            "bytes",
            "api_entry_to_device_start_ns",
        )
    }


if __name__ == "__main__":
    task, src = sys.argv[1:]
    folder = Path(src)
    if task == "perf":
        data = {k: perf(folder, k) for k in ("trainer", "worker")}
    else:
        data = {"torch": pytorch, "memory": memory, "cupti": cupti}[task](folder)
    print(json.dumps(data, separators=(",", ":"), allow_nan=False))
