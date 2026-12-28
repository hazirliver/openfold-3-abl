"""Check two-node H100 activity for the indexed-first seed-43 comparison.

After saving timing and block receipts, pipe --emit to PYTHONPATH=candidate/src
python3 -BS - in the campaign. Read the export with --candidate-digest before
binding MATRIX. Use --check and --report on stdin after binding the digest.
"""

import argparse
import inspect
import json
import sys
from statistics import fmean

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_pair_power as base
from scripts.openbind.profiling import index16_seed_pair as campaign
from scripts.openbind.profiling import paired_blocks, stack_seed_audit
from scripts.openbind.profiling import tpf_dual_power as boards
from scripts.openbind.profiling.hopper_checks import require, unique

SPEC = card.SEED_INDEX16
STEM, JOBS, ROLES = SPEC.panel, SPEC.jobs, SPEC.roles
CAMPAIGN = "repeat-ay26zoDj"
PLAN = "5f85f309e2f0d097e67b465c1c3cb33ef09d4239cc37f61a6d5ac89ac2754ba4"
READER = "28986cd945626ee7dd53163ec6bf8da19be989c38c52ecb52e3417d05f1f868f"
LAUNCHER, HELPERS = campaign.PAIR_OUT, campaign.HELPERS
DRAWS = boards.DRAWS43
MATRIX = "e7883ed79e06d248fbdb2aa264dbd86e47a717b518bc7cd94e8d049245333d9f"


def _receipts():
    paths = [card.ROOT / f"{SPEC.timing}{suffix}.json" for suffix in ("", "-blocks")]
    require(
        JOBS == (9893, 9892)
        and ROLES == base.ROLES
        and SPEC.ranks == 16
        and list(map(int, stack_seed_audit.SCHEDULE[200:])) == DRAWS
        and all(p.resolve(strict=True) == p and p.is_file() for p in paths)
    )
    pair, blocks = map(card.read, paths)
    # The scorecard calls index16_seed_check.validate, including proof 9891.
    card.timing(SPEC, 768, pair)
    paired_blocks.verify(blocks, pair)
    return pair, blocks


def _header(pair, blocks):
    return dict(base._header(pair, blocks), draws=boards.digest(DRAWS))


def emit():
    """Reuse the two-node export with the new private reader and logical order."""
    return f"""import hashlib, json, sys
from pathlib import Path
from bisect import bisect_left

CAMPAIGN = {CAMPAIGN!r}
JOBS = {JOBS!r}
ROLES = {ROLES!r}
PLAN = {PLAN!r}
READER = {READER!r}
DRAWS = {DRAWS!r}
HEADER = {_header(*_receipts())!r}

{inspect.getsource(require)}
{inspect.getsource(unique)}
{inspect.getsource(boards.digest)}
def cells(record):
    from scripts.openbind.profiling import observations
    from scripts.openbind.summarize import require
{inspect.getsource(base.power.cells).split(chr(10), 1)[1]}
{inspect.getsource(base._export)}
try:
    root = Path.cwd()
    require(root.name == CAMPAIGN)
    for name, pin in (
        ("run_pair.sh", {LAUNCHER!r}),
        ("baseline/preflight/helpers", {HELPERS!r}),
        ("candidate/preflight/helpers", {HELPERS!r}),
    ):
        path = root / name
        require(path.resolve(strict=True) == path and path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest() == pin)
    result = _export(root, HEADER, DRAWS, cells, digest)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
except Exception as exc:
    tb = exc.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    sys.exit("Invalid board export in %s at %d" % (
        tb.tb_frame.f_code.co_name, tb.tb_lineno))
"""


def check(data, *, candidate=False):
    pair, blocks = _receipts()
    header = _header(pair, blocks)
    require(
        type(data) is dict
        and data.keys() == header.keys() | set(ROLES)
        and all(type(data[k]) is type(v) and data[k] == v for k, v in header.items())
    )
    for i, role in enumerate(ROLES):
        base._arm(data[role], pair[role], blocks["rank_seconds"][i])
    stamp = boards.digest(data)
    require(stamp == MATRIX or (candidate is True and MATRIX == ""))
    return stamp


def _line(label, data, recycles=None):
    a, b, savings, omissions = boards.group_updates(data, ROLES, DRAWS, recycles)
    ms = 1000 * fmean(savings)
    idle = 1000 * (a["idle"] - b["idle"])
    return (
        f"| {label} | {sum(x > 0 for x in savings)}/{len(savings)} "
        f"| {ms:+.1f} | {1000 * min(omissions):+.1f} | {idle:+.1f} "
        f"| {ms - idle:+.1f} | {a['active']:.2f} → {b['active']:.2f} "
        f"| {a['watts']:.1f} → {b['watts']:.1f} "
        f"| {a['full']:.1f} → {b['full']:.1f} "
        f"| {a['full_hot']:.1f} → {b['full_hot']:.1f} |"
    )


def report(data):
    check(data)
    rows = [_line("Both nodes", data)]
    for i, label in enumerate(("Node A", "Node B")):
        rows.append(_line(label, {k: data[k][8 * i : 8 * i + 8] for k in ROLES}))
    rows.extend(_line(f"Recycles {r}", data, r) for r in range(4))
    return "\n".join(
        [
            "# Two-node H100 activity at 768 tokens with training seed 43",
            "",
            f"[Indexed job {JOBS[1]} ran before control {JOBS[0]}]"
            f"({SPEC.timing}.json). Columns read control → indexed. Both used "
            "background delivery and the standard optimizer. The [board data]"
            f"({STEM}-power.json) cover updates 221–400 on the same 16 H100s, "
            "2,880 rank updates per arm. Recycle rows include both nodes.",
            "",
            "| Scope | Wins | Saved ms | Min ms | Idle saved ms | Active saved ms | "
            "GPU active % | Counter W/GPU | Full % | Full and ≥630 W % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "A win means indexing reduced mean rank time on that update. Min shows "
            "the smallest mean saving after excluding each adjacent pair of "
            f"[15-update blocks]({SPEC.timing}-blocks.json) in turn. Throughput "
            "depends on the slowest cumulative rank. Both nodes synchronize.",
            "",
            "Idle and active times split mean rank time by integrated GPU activity. "
            "Collectives can register as active. Counter watts divide energy by "
            "total board time. Full counts readings at 100% GPU activity. The last "
            "column also requires at least 90% of the 700 W limit on that reading. "
            "Two-second sampling can miss brief peaks.",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for key in ("emit", "candidate-digest", "check", "report"):
        mode.add_argument("--" + key, action="store_true")
    args = parser.parse_args()
    if args.emit:
        print(emit())
        return
    data = json.load(sys.stdin, object_pairs_hook=unique)
    if args.report:
        print(report(data))
    elif args.candidate_digest:
        print(check(data, candidate=True))
    else:
        check(data)
        print(json.dumps(data, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
