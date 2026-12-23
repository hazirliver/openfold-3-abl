"""Join one-node monotonic timestamps without adding ranks or nested phases."""

import json
import sys
from collections import defaultdict
from pathlib import Path


def union(intervals):
    end = None
    total = 0
    for a, b in sorted(intervals):
        if b < a:
            raise ValueError("Inverted span")
        total += max(0, b - max(a, end if end is not None else a))
        end = max(end, b) if end is not None else b
    return total


def read(path, rank):
    rows = defaultdict(lambda: defaultdict(list))
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["rank"] != rank:
            raise ValueError("Rank mismatch")
        rows[row["step"]][row["phase"]].append(row)
    return rows


def one(rows, label):
    if len(rows[label]) != 1:
        raise ValueError(f"{label}: expected one, got {len(rows[label])}")
    return rows[label][0]


def ms(ns):
    return round(ns / 1e6, 3)


def extract(root, first, last):
    workers = [root / f"rank-{i}" for i in range(8)]
    trainer = [read(d / "trainer.jsonl", r) for r, d in enumerate(workers)]
    loader = [read(d / "loader.jsonl", r) for r, d in enumerate(workers)]
    result = {}
    for u in range(first, last + 1):
        zero = min(one(t[u - 1], "boundary")["time"] for t in trainer)
        ranks = []
        for r, (t, l) in enumerate(zip(trainer, loader)):
            h, w = t[u], l[u]
            b = one(h, "boundary")

            def span(row, zero=zero):
                return [ms(row["start"] - zero), ms(row["end"] - zero)]

            fields = [
                "ema",
                "wait",
                "transfer",
                "run_trunk",
                "_rollout",
                "_train_diffusion",
                "loss",
                "backward",
                "clip_and_accumulate",
                "_sync_and_average_grads",
                "adam",
                "reset_accumulator",
            ]
            rec = {k: span(one(h, k)) for k in fields}
            start = one(t[u - 1], "boundary")["time"]
            total = b["time"] - start
            spans = [(one(h, k)["start"], one(h, k)["end"]) for k in fields]
            if (
                min(a for a, _ in spans) < start
                or max(b1 for _, b1 in spans) > b["time"]
            ):
                raise ValueError("Boundary mismatch")
            sync = one(h, "_sync_and_average_grads")
            reductions = [
                row
                for row in h["reduce"]
                if sync["start"] <= row["start"] <= sync["end"]
            ]
            if len(reductions) < 3:
                raise ValueError("Incomplete reduction")
            rec.update(
                arrival=span(reductions[0])[0],
                reduce=[span(x) for x in reductions],
                unknown=ms(total - union(spans)),
                elapsed=ms(total),
                end=ms(b["time"] - zero),
                rank=r,
                cycles=len(h["template"]),
                worker={
                    k: span(one(w, k))
                    for k in (
                        "create_all_features",
                        "create_structure_features",
                        "create_msa_features",
                        "create_template_features",
                        "collate",
                    )
                },
                cpu={
                    k: ms(one(w, k)["cpu"])
                    for k in ("create_all_features", "create_msa_features")
                },
            )
            if rec["worker"]["collate"][1] > rec["wait"][1] + 1:
                raise ValueError("Prefetch identity")
            if w["sample"]:
                rec["sample"] = one(w, "sample")["counts"]
            ranks.append(rec)
        if len(set(row["cycles"] for row in ranks)) != 1:
            raise ValueError("Recycle mismatch")
        late = max(ranks, key=lambda x: x["arrival"])

        def duration(row, k):
            a, b = row[k]
            return b - a

        def gain(k, f, late=late, ranks=ranks):
            return round(
                late["arrival"]
                - max(
                    x["arrival"]
                    - f * max(0, duration(x, k) - (100 if k == "wait" else 0))
                    for x in ranks
                ),
                3,
            )

        result[u] = dict(
            late=late["rank"],
            skew=round(late["arrival"] - min(x["arrival"] for x in ranks), 3),
            wait=gain("wait", 1),
            half_wait=gain("wait", 0.5),
            trunk20=gain("run_trunk", 0.2),
            backward20=gain("backward", 0.2),
            ranks=ranks,
        )
    return result


if __name__ == "__main__":
    print(json.dumps(extract(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))))
