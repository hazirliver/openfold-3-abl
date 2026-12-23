"""Aggregate kernel time by exact symbol hash and launch grid within EMA fences."""

import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def extract(folder):
    report = json.loads((folder / "analysis.json").read_text())
    assert not report["warnings"]
    first, last = report["requested_steps"]
    rank = report["rank"]
    with closing(
        sqlite3.connect(f"file:{folder}/window.sqlite?mode=ro", uri=True)
    ) as db:

        def boundary(step):
            (row,) = db.execute(
                """SELECT e.start FROM NVTX_EVENTS e LEFT JOIN StringIds s
            ON e.textId=s.id WHERE coalesce(e.text,s.value) GLOB ?""",
                (f"u{step}/r{rank}/c*/*/ema",),
            ).fetchall()
            return row[0]

        a, b = boundary(first), boundary(last + 1)
        assert (
            abs((b - a) / 1e6 - sum(r["wall_ms"] for r in report["windows"].values()))
            < 0.01
        )
        result = []
        sql = """SELECT s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,
            count(*),sum(min(k.end,?)-max(k.start,?))
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
            WHERE k.start<? AND k.end>? GROUP BY k.demangledName,
            k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ"""
        for name, *row in db.execute(sql, (b, a, b, a)):
            if "nccl" in name.lower():
                continue
            key = hashlib.sha256(name.encode()).hexdigest()[:16]
            result.append([key, *row])
        return result


if __name__ == "__main__":
    print(json.dumps(extract(Path(sys.argv[1])), separators=(",", ":")))
