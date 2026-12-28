"""Specialize one disposable stack16.py for the seed-43 16-rank smoke.

The campaign builder separately installs matching rerun and suite checks
and rebuilds the source manifests. This adapter only writes its argument.
"""

import hashlib
from pathlib import Path

SOURCE = "ed9e2080df221e1a8d36184d70da53ef1593acf641d01d7976cda14c744a8c83"
READER = "69052bf6dccb2c7d646eda3d01a5422fa2e703f8142cfe46c834de20362c7897"

PARENT = "86ac041daba125ab3b948744f5313e136e6dc960011754d71d58b611c54d1e20"
REFERENCE = "profiling/repeat-m9t3M1OV/candidate/runs/compare-cueq-384-9130"
CHECKPOINT = "7a8e959fcaab12ea24a504d47a2e7230b26ea602dfb7040377f5ae45f9463c81"
RECYCLES = "80ef6833d5571dea7a5cf41b5de92f2c2889a4fd01d216a1697efc950ccc96b2"

_SCHEDULE = f"""        and source
        == "{PARENT}"
        and rerun.GRAPH_REFERENCE
        == "{REFERENCE}"
        and receipt["sha256"]
        == "{CHECKPOINT}"
"""
_HEIGHTS = """    # Chunk rows are rank-major and start at epoch 1, local update 1.
    # Compare to the CPU atom-mask dimension at exactly these positions.
    count = 5 if smoke else 200
    require(
        heights == [
            [row["height"] for row in rank[200 : 200 + count]]
            for rank in evidence[0]
        ],
        "Compiled chunk heights differ from CPU audit 9673",
    )
"""


def _transform(source):
    changes = (
        ("8433", "8529", 2),
        ("8431", "8502", 1),
        ("8432", "9673", 3),
        ("9007", "9130", 2),
        (", 42)", ", 43)", 2),
        ("seed=42,", "seed=43,", 3),
        (
            '        and receipt["sha256"] == rerun.GRAPH_REFERENCE_SHA256\n',
            '        and receipt["sha256"] == rerun.GRAPH_REFERENCE_SHA256\n'
            + _SCHEDULE,
            1,
        ),
        (
            "            and all(a[k] == b[k] for k in keys)",
            '            and type(b.get("height")) is int and b["height"] > 0\n'
            "            and all(a[k] == b[k] for k in keys)",
            1,
        ),
        (
            "        and all(number(v) > 0 for v in lr.values())",
            '        and summary["input_hashes"]["recycles"]\n'
            f'        == "{RECYCLES}"\n'
            "        and all(number(v) == 0.0003 for v in lr.values())",
            1,
        ),
        (
            "    flat = [h for row in heights for h in row]",
            _HEIGHTS + "    flat = [h for row in heights for h in row]",
            1,
        ),
        (
            "        result.update(checks(folder, run, calls))",
            "        result.update(matched_prefix_heights=80, "
            "**checks(folder, run, calls))",
            1,
        ),
    )
    for old, new, count in changes:
        if source.count(old) != count:
            raise ValueError("Unexpected stack16 reader structure")
        source = source.replace(old, new)
    if any(old in source for old in ("8431", "8432", "8433", "9007")):
        raise ValueError("Stale seed-42 reference")
    compile(source, "stack16.py", "exec")
    return source.encode()


def adapt(path):
    """Verify both digests before modifying the copy. Return its new SHA256."""
    path = Path(path).absolute()
    original = Path(__file__).resolve().with_name("stack16.py")
    if (
        path.name != "stack16.py"
        or path == original
        or not path.is_file()
        or path.resolve(strict=True) != path
        or path.stat().st_nlink != 1
    ):
        raise ValueError("Expected a disposable stack16.py copy")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE:
        raise ValueError("Changed stack16 reader")
    result = _transform(data.decode())
    if hashlib.sha256(result).hexdigest() != READER:
        raise ValueError("Changed seed-43 reader")
    path.write_bytes(result)
    return READER
