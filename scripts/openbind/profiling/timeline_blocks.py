"""Recover checkpoint origin by interval nesting, independent of kernel speed.

Use python3 -BS - DIRECTORY on an eight-rank training_timeline panel. No
CUDA execution or tensor values enter the ownership map.
"""

import json
import re
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path

TAG = re.compile(r"u(\d+)/r(\d+)/([\w./-]+)")
FORWARD = re.compile(r"checkpoint/(\d+)/forward")


def ownership(events, rank):
    blocks = defaultdict(list)
    parents = defaultdict(list)
    for a, b, tid, text in events:
        if (
            not text
            or not (match := TAG.fullmatch(text))
            or int(match[2]) != rank
            or b is None
        ):
            continue
        step, name = int(match[1]), match[3]
        if ck := FORWARD.fullmatch(name):
            blocks[step].append((a, b, tid, int(ck[1])))
        elif not name.startswith("checkpoint/"):
            parents[step].append((a, b, tid, name))
    result = []
    for step, group in sorted(blocks.items()):
        ids = set()
        count = defaultdict(int)
        for a, b, tid, key in sorted(group):
            if key in ids:
                raise ValueError("Duplicate checkpoint key")
            ids.add(key)
            owners = sorted(
                (y - x, k)
                for x, y, t, k in parents[step]
                if x <= a < b <= y and t == tid
            )
            owner = owners[0][1] if owners else "unknown"
            result.append([rank, step, key, owner, count[owner]])
            count[owner] += 1
    return result


def extract(root):
    for rank in range(8):
        path = root / f"timeline-{rank}.sqlite"
        if path.resolve(strict=True) != path:
            raise ValueError("Missing or linked timeline")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            events = db.execute("""
                SELECT e.start,e.end,e.globalTid,COALESCE(NULLIF(e.text,''),s.value)
                FROM NVTX_EVENTS e LEFT JOIN StringIds s ON s.id=e.textId
                WHERE e.end>e.start
                  AND COALESCE(NULLIF(e.text,''),s.value) LIKE 'u%/r%/%'
            """)
            yield from ownership(events, rank)


if __name__ == "__main__":
    print(json.dumps(list(extract(Path(sys.argv[1]).absolute())), allow_nan=False))
