"""Cross-check the two attention head widths of the original 9359 trace.

Stream this module as stdin with window.sqlite as argument in the 9359
campaign. Check --wheel locally on the pinned H100 extension directory.
Run --report on local archived timings. No kernel names leave the worker.
"""

import hashlib
import json
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from statistics import fmean

# Nsight display ID, mangled symbol digest, launches in the complete capture.
IDS = {
    (16, "forward"): (
        "8f3233a73565b809",
        "48bc656a601599d2e4d0029c2512312ffcbe47b87493a137eea296d85285bcb6",
        416,
    ),
    (16, "leaf"): (
        "b45b39d56851949e",
        "372815bd367fc5d3327fa3cb4e59fab8cc23e582783b38e69353e4e13f8a138c",
        448,
    ),
    (32, "forward"): (
        "613f534927740d9d",
        "42ad83c44cce4bb5608a9a2b09c615460030c82206c8571dbe4326c232ccb1f1",
        2704,
    ),
    (32, "leaf"): (
        "d7fc3fc0ed3ea54e",
        "3cdd3e86bfc79d75d74bffc7d48978a2e665e6568017bfcd87e2d489be65d4e0",
        2912,
    ),
}
LIBS = {
    "forward": (
        "forward",
        "f17ba655a956f94468e70ddfa0b1bb8fad514386f2e43681d9d8e3b338b5b712",
    ),
    "leaf": (
        "dq_dbias",
        "e0d6a608780f013c15ce1e5fb0bba5ffac5a41c780e78c4377cf763b3346a037",
    ),
}


def check(ok):
    if not ok:
        raise ValueError("Inconsistent 9359 attention coverage")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def role(raw):
    m = re.search(
        rb"turbopairformer_(triangle_forward_tma|sr_leaf)_kernelILi(16|32)E", raw
    )
    check(m)
    return int(m[2]), "leaf" if m[1] == b"sr_leaf" else "forward"


def trace(db):
    found = {}
    ids = {info[0] for info in IDS.values()}
    query = """SELECT d.value,m.value,k.n FROM
        (SELECT demangledName,mangledName,count(*) n
         FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY 1,2) k
        JOIN StringIds d ON d.id=k.demangledName
        LEFT JOIN StringIds m ON m.id=k.mangledName"""
    for d, m, n in db.execute(query):
        short = digest(d.encode())[:16]
        if short in ids:
            check(short not in found and m)
            raw = m.encode()
            check(IDS[role(raw)] == (short, digest(raw), n))
            found[short] = n
    check(found.keys() == ids)
    return found


def wheel(root):
    result = {}
    for part, (name, pin) in LIBS.items():
        (path,) = root.glob(f"_turbopairformer_{name}_sm90a.*.so")
        check(path.is_file() and not path.is_symlink())
        raw = path.read_bytes()
        check(digest(raw) == pin)
        hashes = {digest(n): n for n in re.findall(rb"_ZN[0-9A-Za-z_]+", raw)}
        for width in (16, 32):
            short, h, _ = IDS[width, part]
            check(h in hashes and role(hashes[h]) == (width, part))
            result[short] = width
    return result


def report():
    from scripts.openbind.profiling import stack_backward_symbols as symbols
    from scripts.openbind.profiling import tpf_joint_impact as impact
    from scripts.openbind.profiling import tpf_joint_route as joint
    from scripts.openbind.profiling.stack_backward_tail import fingerprint, unique

    def read(name, sha):
        path = impact.ROOT / (name + ".json")
        check(not path.is_symlink())
        obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
        check(fingerprint(obj) == sha)
        return obj

    prefix = "stack-compile-768-"
    ref = read(prefix + "kernels", symbols.tail.PIN)
    timing = read(prefix + "backward-tail", symbols.TAIL_PIN)
    data = read(
        prefix + "backward-symbols",
        "162a27ef061ad79d5e626ec5a60dcf18b7f76b5e0066663e9ab0e9432214968c",
    )
    live = read(
        "tpf-joint-768-live",
        "969623dd2dcbbe8abed165c7cf15df75f4cc1c20e697518f07d837a208457274",
    )
    symbols.validate(data, ref, timing)
    check(
        live["job"] == 9571
        and live["matched_draws"] == len(live["per_rank_update"]) == 40
    )
    for row in live["per_rank_update"]:
        joint.validate(row)
    rows = {s["symbol"]: s for s in data["symbols"]}
    f, b = [rows[IDS[16, name][0]] for name in ("forward", "leaf")]
    for row, n, threads, grids in (
        (f, 16, 128, {768: 16}),
        (b, 64, 256, {56: 48, 24: 16}),
    ):
        check(row["calls"] == [n] * 5 and row["solo_ms"] == row["work_ms"])
        check(len(row["geometry"]) == len(grids))
        for g in row["geometry"]:
            check(g["grid"][:2] == [12, 4] and g["block"] == [threads, 1, 1])
            check(g["calls"] == [grids[g["grid"][2]]] * 5)
    template = ref["phases"]["template"]
    (forward,) = [r for r in template["top"] if r["symbol"] == f["symbol"]]
    check(forward["calls"] == sum(s["cycles"] for s in ref["steps"]) * 16 == 208)
    check(
        forward["family"] == "other" and forward["geometry"][0]["grid"] == [12, 4, 768]
    )

    def ms(key):
        return fmean(f[key]) + fmean(b[key])

    old = ref["phases"]["backward"]["families"]["attention"]["solo_ms"] / 5
    return dict(
        template_forward_ms=forward["solo_ms"] / 5,
        backward_recompute_ms=fmean(f["solo_ms"]),
        backward_leaf_ms=fmean(b["solo_ms"]),
        backward_combined_ms=ms("solo_ms"),
        final_250_ms=ms("tail_ms"),
        backward_attention_with_narrow_ms=old + ms("solo_ms"),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        output = report()
    elif len(sys.argv) == 3 and sys.argv[1] == "--wheel":
        output = wheel(Path(sys.argv[2]))
    else:
        check(len(sys.argv) == 2)
        path = Path(sys.argv[1])
        check(path.is_file() and not path.is_symlink())
        uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            output = trace(db)
    print(json.dumps(output, allow_nan=False, sort_keys=True))
