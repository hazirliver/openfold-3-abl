"""Check per-rank sampler dispatch for the fixed 44-update timing prefix."""

import json
from collections import Counter

from scripts.openbind.profiling.graph_depth import require


def unique(items):
    result = dict(items)
    require(len(items) == len(result), "Repeated sampler counter")
    return result


def row(rank, step, proof):
    return dict(rank=rank, step=step, proof=proof)


def verify(records, rank):
    require(type(records) is list and len(records) == 44, "Wrong sampler count")
    counts = Counter()
    for step, record in enumerate(records, 201):
        require(
            type(record) is dict
            and record.keys() == {"rank", "step", "proof"}
            and type(record["rank"]) is type(record["step"]) is int
            and (record["rank"], record["step"]) == (rank, step),
            "Sampler ledger order or location changed",
        )
        data = record["proof"]
        require(
            type(data) is dict
            and data.keys()
            == {
                "atoms",
                "mask",
                "transfer",
                "schedule",
                "gather",
                "atom_hits",
                "encoder_hits",
                "decoder_hits",
                "payload_bytes",
            }
            and data["mask"] in ("omitted", "missing", "nonempty", "unverified")
            and data["transfer"] in ("verified", "stale", "unverified")
            and type(data["atoms"]) is int
            and data["atoms"] > 0,
            "Wrong sampler metadata",
        )
        verified = data["transfer"] == "verified"
        calls = (
            {"indexed": 1, "fallbacks": 0}
            if verified
            else {"indexed": 0, "fallbacks": 20}
        )
        schedule = {"staged": 1, "builds" if step == 201 else "hits": 1}
        n = data["atoms"]
        payload = 4 * (n * 128 + 3 * ((n + 31) // 32) * 32 * 128 * 16)
        require(
            all(
                type(data[k]) is int and data[k] == (19 if verified else 0)
                for k in ("atom_hits", "encoder_hits", "decoder_hits")
            )
            and type(data["payload_bytes"]) is int
            and data["payload_bytes"] == (payload if verified else 0)
            and type(data["schedule"]) is type(data["gather"]) is dict
            and data["schedule"] == schedule
            and data["gather"] == calls
            and all(
                type(v) is int for k in ("schedule", "gather") for v in data[k].values()
            ),
            "Unexpected cache or gather coverage",
        )
        counts.update(schedule)
        counts.update(calls)
        counts.update(
            {k: data[k] for k in ("atom_hits", "encoder_hits", "decoder_hits")}
        )
        counts["mask_" + data["mask"]] += 1
        counts["transfer_" + data["transfer"]] += 1
        counts["max_bytes"] = max(counts["max_bytes"], data["payload_bytes"])
    return counts


def commit(candidate, rank, out):
    records = [row(rank, i, data) for i, data in enumerate(candidate.rows, 201)]
    verify(records, rank)
    with (out / "sampler-counts.json").open("x") as f:
        json.dump(records, f, allow_nan=False)


def validate(data):
    require(type(data) is list and len(data) == 8, "Missing sampler rank")
    combined = Counter()
    for rank, records in enumerate(data):
        part = verify(records, rank)
        peak = part.pop("max_bytes")
        combined.update(part)
        combined["max_bytes"] = max(peak, combined["max_bytes"])
    return dict(combined)


def read(attempt):
    files = [attempt / f"rank-{r}/sampler-counts.json" for r in range(8)]
    require(
        sorted(attempt.glob("rank-*/sampler-*.json")) == files
        and all(f.resolve(strict=True) == f and f.is_file() for f in files),
        "Invalid sampler clock evidence",
    )
    rows = [json.loads(f.read_bytes(), object_pairs_hook=unique) for f in files]
    validate(rows)
    return rows
