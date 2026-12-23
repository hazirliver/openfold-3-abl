"""Verify eight CPU loader traces and optionally match completed pilot runs.

python3 scripts/openbind/check_audit.py AUDIT_DIR --parent RUN --compare OTHER_RUN

Checks observed IDs and token crops. MSA/template features, model randomness,
gradients and throughput are outside the scope of this check.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

RANKS, UPDATES = 8, 200
FIELDS = (
    "pdb_id",
    "preferred_chain_or_interface",
    "tokens",
    "valid_tokens",
    "crop_sha256",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def traces(directory, length):
    paths = [directory / f"rank-{r:05d}.jsonl" for r in range(RANKS)]
    require(sorted(directory.glob("rank-*.jsonl")) == paths, f"Bad ranks: {directory}")
    require(not any(directory.glob("rank-*.partial")), f"Partial traces: {directory}")
    for rank, path in enumerate(paths):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        require(
            len(rows) == length, f"Expected {length} rows in {path}, got {len(rows)}"
        )
        require(all(row["rank"] == rank for row in rows), f"Wrong rank in {path}")
        yield rows


def load_audit(directory, epochs):
    ranks = list(traces(directory, epochs * UPDATES))
    seen = {}
    summaries = []
    for epoch in range(epochs):
        samples = []
        for i in range(UPDATES):
            update = []
            for rank, rows in enumerate(ranks):
                row = rows[epoch * UPDATES + i]
                where = f"rank={rank} epoch={epoch} batch={i}"
                require((row["epoch"], row["batch_idx"]) == (epoch, i), where)
                for key in FIELDS[:2]:
                    ids = row[key]
                    require(
                        isinstance(ids, list)
                        and len(ids) == 1
                        and isinstance(ids[0], str)
                        and ids[0],
                        f"Bad {key} at {where}",
                    )
                require(
                    0 < row["valid_tokens"] <= row["tokens"], f"Bad tokens at {where}"
                )
                require(re.fullmatch("[0-9a-f]{64}", row["crop_sha256"]), where)
                index = row["datapoint_index"]
                identity = row["pdb_id"], row["preferred_chain_or_interface"]
                require(
                    index >= 0 and seen.setdefault(index, identity) == identity,
                    f"Inconsistent datapoint index {index} at {where}",
                )
                update.append(row)
            samples.append(update)
        # Match the step-major, rank-minor fingerprints in summarize.py.
        hashes = {}
        for key in FIELDS:
            values = [[s[key] for s in step] for step in samples]
            hashes[key] = hashlib.sha256(json.dumps(values).encode()).hexdigest()
        summaries.append(
            {
                "epoch": epoch,
                "samples": UPDATES * RANKS,
                "input_hashes": hashes,
                "unique_pdb_ids": len(
                    {s["pdb_id"][0] for step in samples for s in step}
                ),
            }
        )
    return ranks, summaries


def compare(ranks, run, epoch):
    offset = epoch * UPDATES
    for rank, rows in enumerate(traces(run / "metrics", UPDATES + 3)):
        start, finish, end = rows[0], rows[-2], rows[-1]
        where = f"{run} rank={rank}"
        require(
            start["event"] == "start"
            and start["world_size"] == RANKS
            and start["epoch"] == epoch
            and start["step"] == offset
            and finish["event"] == "epoch_end"
            and finish["epoch"] == epoch
            and end["event"] == "end"
            and finish["step"] == end["step"] == offset + UPDATES,
            f"Wrong run boundaries in {where}",
        )
        for i, row in enumerate(rows[1:-2]):
            step = offset + i + 1
            require(
                row["event"] == "update"
                and row["epoch"] == epoch
                and row["step"] == step
                and row["local_step"] == i + 1
                and len(row["microbatches"]) == 1,
                f"Wrong update at {where} step={step}",
            )
            expected, observed = ranks[rank][step - 1], row["microbatches"][0]
            for key in ("batch_idx", *FIELDS):
                require(
                    expected[key] == observed[key],
                    f"Mismatch at {where} step={step} {key}: "
                    f"CPU={expected[key]!r} GPU={observed[key]!r}",
                )
    return {"run": run.name, "epoch": epoch, "matched_samples": UPDATES * RANKS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--epochs", type=int, choices=[1, 2], default=2)
    parser.add_argument("--parent", type=Path, help="Run directory for steps 1–200")
    parser.add_argument(
        "--compare",
        type=Path,
        action="append",
        default=[],
        help="Run directory for steps 201–400, repeatable",
    )
    args = parser.parse_args()
    if args.compare and args.epochs != 2:
        parser.error("--compare requires both CPU epochs")
    try:
        ranks, summary = load_audit(args.audit, args.epochs)
        matches = [compare(ranks, args.parent, 0)] if args.parent else []
        matches.extend(compare(ranks, run, 1) for run in args.compare)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {"audit": args.audit.name, "epochs": summary, "matches": matches}, indent=2
        )
    )


if __name__ == "__main__":
    main()
