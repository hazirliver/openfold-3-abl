"""Match Nsight Compute launches by ordinal and geometry to ordinary isolated calls."""
# ruff: noqa: E501

import csv
import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path


def db(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def analyze(folder, live, kinds):
    seen = set()
    with db(live) as c:
        for row in (
            c.execute("""select distinct s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ
          from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id""")
        ):
            seen.add(row)
    out = {}
    for kind in kinds:
        check = (folder / (kind + ".check")).read_text()
        assert "replay verified" in check
        case = next(
            json.loads(l) for l in check.splitlines() if l.startswith('{"label"')
        )
        assert case["grad_norm"] > 0
        with db(folder / (kind + ".sqlite")) as c:
            kernels = c.execute("""select d.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,
               s.value,k.end-k.start,n.text from CUPTI_ACTIVITY_KIND_KERNEL k
               join StringIds d on d.id=k.demangledName join StringIds s on s.id=k.shortName
               join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId=k.correlationId
               join NVTX_EVENTS n on n.start<=r.start and n.end>r.start and n.text in ('forward','backward')
               order by r.start""").fetchall()
            total = c.execute(
                "select count(*) from CUPTI_ACTIVITY_KIND_KERNEL"
            ).fetchone()[0]
        with (folder / (kind + ".csv")).open() as f:
            rows = list(csv.DictReader(f))[1:]
        if not len(kernels) == len(rows) == total:
            raise ValueError((kind, len(kernels), len(rows), total))
        metrics = (folder / "requested.txt").read_text().strip().split(",")
        passes = re.findall(
            r" - (\d+) passes", (folder / (kind + ".ncu.log")).read_text()
        )
        entries = []
        for i, (k, row) in enumerate(zip(kernels, rows, strict=True)):
            assert int(row["ID"]) == i
            geometry = tuple(
                map(int, re.findall(r"\d+", row["Grid Size"] + row["Block Size"]))
            )
            if k[1:7] != geometry:
                raise ValueError((i, k[1:7], geometry))
            counts = {
                m: float(row[m].replace(",", ""))
                if row.get(m) not in (None, "", "n/a", "N/A")
                else None
                for m in metrics
            }
            name = k[7] if re.fullmatch("[a-zA-Z0-9_]+", k[7]) else "other"
            entries.append(
                dict(
                    ordinal=i,
                    name=name,
                    geometry=geometry,
                    phase=k[9],
                    us=k[8] / 1e3,
                    live=k[:7] in seen,
                    id=hashlib.sha256(k[0].encode()).hexdigest()[:16],
                    passes=int(passes[i]) if len(passes) == len(rows) else None,
                    metrics=counts,
                )
            )
        out[kind] = dict(
            shape=case["shape"],
            step=case["step"],
            gradient_norm=case["grad_norm"],
            entries=entries,
        )
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            analyze(Path(sys.argv[1]), sys.argv[2], sys.argv[3:]), allow_nan=False
        )
    )
