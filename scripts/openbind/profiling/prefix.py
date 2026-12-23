"""Verify diagnostic prefix against the matching CPU audit and original metrics."""

import json
import math
import os
import sys
from pathlib import Path

from scripts.openbind.check_audit import FIELDS, load_audit

run, audit, reference = map(Path, sys.argv[1:])
stop = int(os.environ["STOP"])
assert 201 <= stop < 400
expected = load_audit(audit, 2)[0]
for rank in range(8):
    assert (
        int((Path(os.environ["ATTEMPT"]) / f"rank-{rank}" / "prefix").read_text())
        == stop
    )
    name = f"rank-{rank:05d}.jsonl"

    def read(path, rank=rank):
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        assert rows[0]["step"] == 200 and all(r["rank"] == rank for r in rows)
        return [r for r in rows if r["event"] == "update"]

    rows = read(run / "metrics" / (name + ".partial"))
    ref = read(reference / "metrics" / name)
    assert len(rows) == stop - 200
    for i, r in enumerate(rows):
        assert (
            r["step"] == i + 201
            and r["lr"] == ref[i]["lr"]
            and r["finite"]
            and all(math.isfinite(r[k]) for k in ("loss", "grad_norm"))
        )
        (m,) = r["microbatches"]
        assert m["recycles"] == ref[i]["microbatches"][0]["recycles"]
        assert all(m[k] == expected[rank][200 + i][k] for k in ("batch_idx", *FIELDS))
print(json.dumps(dict(first=201, last=stop, ranks=8, matched=len(rows) * 8)))
