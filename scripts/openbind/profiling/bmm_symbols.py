"""Check the three copy symbols without exporting traces or kernel names.

Pass a read-only Nsight SQLite export as the first argument. Use --demangle
locally to reproduce Kineto's display IDs for the failed 9387 diagnostic.
"""

import argparse
import hashlib
import json
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

# Nsight display, mangled symbol, GNU demangler. Each entry is SHA-256.
EXPECTED = {
    "fp32": (
        "f428dd0b489f5b4283850db9a6454c3d1bc2e86a36aab126bee506428c80dece",
        "2689494b68bd88ed54a46e7c341cfafd4e0faffe6208afcaabb75c6e53612e0a",
        "fd195c42bb99dd45ec467b0ed911a22f7f7f93cc7060da38752872f380d9377f",
    ),
    "bf16": (
        "b6bd650f349a7a79940d7866c92c3be8b8609330edbac4b87a8101ab8133741e",
        "658aedcf602ae3511f92dcacade4a4d4b2c935c6a7a20ecdf71c65090cdab58a",
        "c4819f0f0fa6c41409914a68a980878f8ebe2cd6c2d11bddf7e2be974eccdaec",
    ),
    "mixed": (
        "6d64df327b5ffa7c4718e11968d5119e6477f9912ca9802d0f1033a97b71a9be",
        "dccf9f5a9d9cd5bf7669b9ade51b1282abd8c5b3125665ac52b70f1ebb0b4aaf",
        "bf105eef8c61ade7d33f3f8721e1691f1f22c87d6d891e2419bfb3be851ea136",
    ),
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def verify(db, *, demangle):
    by_display = {v[0]: k for k, v in EXPECTED.items()}
    counts = dict.fromkeys(EXPECTED, 0)
    query = """SELECT d.value,m.value,n FROM
      (SELECT demangledName, mangledName, count(*) n
       FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY demangledName, mangledName) AS k
      JOIN StringIds d ON d.id=k.demangledName
      LEFT JOIN StringIds m ON m.id=k.mangledName"""
    for display, symbol, n in db.execute(query):
        key = by_display.get(digest(display))
        if key is None:
            continue
        if not symbol or digest(symbol) != EXPECTED[key][1]:
            raise ValueError("Different or missing mangled copy symbol")
        if demangle:
            name = subprocess.check_output(
                ["c++filt"], text=True, input=symbol, timeout=5
            ).strip()
            if digest(name) != EXPECTED[key][2]:
                raise ValueError("Different demangler output")
        counts[key] += n
    if min(counts.values()) <= 0:
        raise ValueError("Incomplete copy coverage")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--demangle", action="store_true")
    args = parser.parse_args()
    path = args.database.resolve(strict=True)
    uri = path.as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        print(json.dumps(verify(db, demangle=args.demangle)))
