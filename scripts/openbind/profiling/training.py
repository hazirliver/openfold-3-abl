"""Reduce clean trainer logs to per-update series without sample identifiers."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from scripts.openbind.summarize import read_rank, require


def rows(run):
    files = sorted((run / "metrics").glob("rank-*.jsonl"))
    ranks = [read_rank(f, i, len(files))[1] for i, f in enumerate(files)]
    require(
        ranks and all(list(r) == list(range(201, 401)) for r in ranks),
        "Incomplete continuation",
    )
    elapsed = [0.0] * len(ranks)
    checkpoint = json.loads((run / "verified.json").read_bytes())["sha256"]
    names = sorted(
        {
            k
            for rank in ranks
            for e in rank.values()
            for s in e["microbatches"]
            for k in s["components"]
        }
    )
    for step in ranks[0]:
        events = [r[step] for r in ranks]
        elapsed = [t + e["seconds"] for t, e in zip(elapsed, events, strict=True)]
        samples = [s for e in events for s in e["microbatches"]]
        require(
            len(samples) == len(files) and all(e["finite"] for e in events),
            "Invalid batch",
        )
        components = {}
        for k in names:
            present = [s["components"][k] for s in samples if k in s["components"]]
            components[k] = fmean(present) if present else None
            components[k + "_count"] = len(present)
        yield dict(
            checkpoint=checkpoint,
            step=step,
            ranks=len(ranks),
            elapsed_s=max(elapsed),
            max_rank_s=max(e["seconds"] for e in events),
            valid_tokens=sum(s["valid_tokens"] for s in samples),
            grad_norm=fmean(s["grad_norm"] for s in samples),
            lr=events[0]["lr"],
            **components,
        )


def write(path, records):
    records = list(records)
    fields = dict.fromkeys(k for row in records for k in row)
    counts = [k for k in fields if k.endswith("_count")]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        for row in records:
            for count in counts:
                row.setdefault(count, 0)
            writer.writerow(row)


def export(root, plan):
    from scripts.openbind.profiling.quality import ARMS, endpoint

    write(
        root / "training.csv",
        (
            dict(arm_round=f"{arm}-{n}", **row)
            for arm in plan.get("arms", ARMS)
            for n in range(1, plan["pairs"] + 1)
            for row in rows(endpoint(root, arm, n))
        ),
    )


def load(folder, d):
    path = folder / "training.csv"
    if d["plan"].get("curve_exports"):
        require("training_sha256" in d, "Missing training CSV checksum")
    receipt = folder / "curve-receipts.json"
    if receipt.exists():
        expected = json.loads(receipt.read_bytes())["training.csv"]
        require(
            path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            "Historical training CSV checksum mismatch",
        )
    if "training_sha256" in d:
        require(
            path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == d["training_sha256"],
            "Training CSV checksum mismatch",
        )
    if not path.exists():
        return {}
    series = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = row.pop("arm_round")
            arm, n = key.rsplit("-", 1)
            require(1 <= int(n) <= len(d["timings"][arm]), "Wrong round")
            timing = d["timings"][arm][int(n) - 1]
            require(
                row.pop("checkpoint") == timing["checkpoint"],
                "Wrong training checkpoint",
            )
            values = series.setdefault(key, {})
            i = len(values.get("step", []))
            require(
                i < 200
                and int(row["step"]) == 201 + i
                and int(row["ranks"])
                == d["plan"].get("nodes", 1) * d["plan"].get("per_node", 8),
                "Wrong training order or layout",
            )
            require(
                math.isclose(float(row["loss"]), timing["loss"][i], abs_tol=1e-10),
                "Wrong training loss",
            )
            require(
                int(row["valid_tokens"]) > 0 and float(row["max_rank_s"]) > 0,
                "Invalid progress",
            )
            for k, v in row.items():
                if k.endswith("_count"):
                    require(
                        0 <= int(v) <= int(row["ranks"])
                        and bool(row[k[:-6]]) == (int(v) > 0),
                        "Invalid component count",
                    )
                if not v and row.get(k + "_count") == "0":
                    values.setdefault(k, []).append(None)
                    continue
                x = float(v)
                require(math.isfinite(x), "Nonfinite training metric")
                values.setdefault(k, []).append(x)
    for a, rounds in d["timings"].items():
        for n, t in enumerate(rounds, 1):
            s = series[f"{a}-{n}"]
            require(
                len(s["step"]) == 200
                and all(b > a for a, b in zip([0] + s["elapsed_s"], s["elapsed_s"])),
                "Incomplete training series",
            )
            require(
                math.isclose(fmean(s["grad_norm"]), t["grad_norm"]), "Gradient mismatch"
            )
            native = series[f"native-{n}"]
            for field in ("valid_tokens", "lr"):
                require(s[field] == native[field], f"Unmatched {field} in {a}-{n}")
            for k, i in (("first", 0), ("warmup", 19)):
                if k in t:
                    require(
                        math.isclose(t[k], s["elapsed_s"][i]), f"Wrong {k} duration"
                    )
            if "total" in t:
                require(
                    math.isclose(s["elapsed_s"][-1], t["total"]),
                    "Elapsed time mismatch",
                )
            require(
                math.isclose(
                    sum(s["valid_tokens"][20:]) / (180 * t["seconds"]), t["tokens"]
                ),
                "Token mismatch",
            )
    return series


if __name__ == "__main__":
    import sys

    out = Path("curves")
    out.mkdir()
    for f in sorted(
        Path(sys.argv[1]).glob("repeat-*/[bc]*/runs/compare-*/verified.json")
    ):
        run = f.parent
        if (run / "metrics/rank-00000.jsonl").exists():
            write(out / (run.name + ".csv"), rows(run))
    print(len(list(out.glob("*.csv"))), "completed")
