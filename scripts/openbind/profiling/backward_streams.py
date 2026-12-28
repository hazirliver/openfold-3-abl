"""Read training diffusion and backward launches without device or clock identities.

Stream --emit into python3 -BS - window.sqlite 9359 on the archived rank-zero
trace. Export numeric geometry, copy size, duration, library categories,
symbol fingerprints and within-stream order. Keep this intermediate private.
"""

import inspect
import sys

from scripts.openbind.profiling import head_grad_trace as base
from scripts.openbind.profiling import stack_patterns as sp
from scripts.openbind.profiling.stack_seed_stage import replace_once


def scan_trace(expected, extract, check, fingerprint, hints):
    import json
    import sqlite3
    from contextlib import closing
    from pathlib import Path

    labels, events, active, registry = {}, [], {}, {}

    def record(stream, key, family, sha, dims, size, duration, symbol):
        if not key or key[3] not in ("backward", "_train_diffusion"):
            active.pop(stream, None)
            return
        if sha and sha not in labels:
            labels[sha] = hints(symbol)
        item = (family, sha, tuple(dims or ()), size)
        idx = registry.setdefault(item, len(registry))
        if stream not in active or active[stream][0] != key[2:]:
            group = [key[2:], []]
            events.append(group)
            active[stream] = group
        active[stream][1].append((idx, duration))

    try:
        check(sys.argv[2:] == ["9359"])
        uri = Path(sys.argv[1]).resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-8192")
            ref = extract(db, 9359, record)
        check(fingerprint(ref) == expected)
        out = dict(reference=expected, events=events, keys=list(registry), hints=labels)
        print(json.dumps(out, allow_nan=False, separators=(",", ":")))
    except Exception:
        sys.exit("Invalid backward launch order")


def emit():
    code, sep, _ = sp.emit(base.references()[0]).rpartition("\nstream_report(")
    sp.check(sep)
    for old, new in (
        ("def extract(db, job):", "def extract(db, job, record):"),
        ("contextId,correlationId,", "contextId,correlationId,streamId,"),
        (
            "device, context, cid, node, *detail",
            "device, context, cid, stream, node, *detail",
        ),
        (
            "        trace.record(\n",
            "        record(stream, key, family, sha, geo, size, b - a, "
            "names[ident] if sha else None)\n        trace.record(\n",
        ),
    ):
        code = replace_once(code, old, new)
    script = "\n".join(
        [
            code,
            f"EXPECTED = {base.PINS['kernels']!r}",
            inspect.getsource(scan_trace),
            "scan_trace(EXPECTED, extract, check, fingerprint, hints)",
        ]
    )
    compile(script, "backward_streams", "exec")
    return script


if __name__ == "__main__":
    if sys.argv[1:] != ["--emit"]:
        sys.exit("Use --emit")
    print(emit())
