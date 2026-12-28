"""Compare ordered FP32 additions with batched indexing on eight H100s.

Save timing and blocks first. Pipe --emit repeat-XXXXXXXX into
PYTHONPATH=candidate/src python3 -BS - in that campaign. Review the export
using --candidate-digest, then bind MATRIX before --check or --report.
"""

import argparse
import json
import math
import re
import sys
from statistics import fmean, median
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import index16_pair_power as base
from scripts.openbind.profiling import index_adds_check as timing
from scripts.openbind.profiling import index_adds_pair as trial
from scripts.openbind.profiling import tpf_dual_power as boards
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_seed_stage import replace_once

STEM = "index-adds-768"
ROLES = timing.ROLES
MATRIX = "0e67dd5cbd94684e8057e243df28aa852e7cfc7154a96f1de0d128cbd72b822f"


def _receipts():
    paths = [base.card.ROOT / f"{STEM}-pair{s}.json" for s in ("", "-blocks")]
    require(all(p.resolve(strict=True) == p and p.is_file() for p in paths))
    pair, blocks = map(base.card.read, paths)
    jobs = tuple(pair[role]["job"] for role in ROLES)
    timing.validate(pair, jobs)
    base.paired_blocks.verify(blocks, pair)
    require(
        type(blocks["crop"]) is type(blocks["faster_blocks"]) is int
        and all(type(j) is int for j in blocks["jobs"])
    )
    return pair, blocks


def emit(campaign):
    """Use the same board, source and observation checks with eight ranks."""
    require(re.fullmatch(r"repeat-[A-Za-z0-9]{8}", campaign))
    pair, blocks = _receipts()
    with patch.multiple(
        base,
        CAMPAIGN=campaign,
        JOBS=tuple(pair[role]["job"] for role in ROLES),
        ROLES=ROLES,
        PLAN=trial.PLAN,
        READER=trial.REPORT,
        _receipts=lambda: (pair, blocks),
    ):
        code = base.emit()
    for old, new in (
        ("profiling/index16_pair.py", f"profiling/{trial.READER}"),
        ("import index16_pair as pair", "import compare_runs, stack_adds_pair as pair"),
        (
            "pair.compare_runs.attempt(root, pair.side(key), key)",
            'compare_runs.attempt(root, "candidate", key)',
        ),
        ("pair.compare_runs.run_path", "compare_runs.run_path"),
        ("range(16)", "range(8)"),
        ("read_rank(log, rank, 16)", "read_rank(log, rank, 8)"),
        ("len(set(devices)) == 16", "len(set(devices)) == 8"),
        (
            '    verify(root / "plan.json", PLAN)',
            '    verify(root / "plan.json", PLAN)\n'
            f'    verify(root / "run_pair.sh", {trial.index.live.LAUNCH!r})',
        ),
        (
            '        verify(manifest, plan["manifests"][side + "/helpers"])',
            '        require(plan["manifests"][side + "/helpers"] == '
            f"{trial.HELPERS!r})\n"
            '        verify(manifest, plan["manifests"][side + "/helpers"])',
        ),
    ):
        code = replace_once(code, old, new)
    return code


def _cadence(steps):
    """Match summarize.load_run's maximum rank times and nearest-rank p95."""
    times = sorted(max(cell[4] for cell in step) for step in steps)
    return median(times), times[math.ceil(0.95 * len(times)) - 1]


def check(data, *, candidate=False):
    pair, blocks = _receipts()
    header = base._header(pair, blocks)
    require(
        type(data) is dict
        and data.keys() == header.keys() | set(ROLES)
        and all(type(data[k]) is type(v) and data[k] == v for k, v in header.items())
    )
    for i, role in enumerate(ROLES):
        arm, matrix = pair[role], data[role]
        spec = SimpleNamespace(job=arm["job"], role=role, group=0)
        summary = boards.power._summarize(spec, matrix, arm)
        base._telemetry(summary["boards"], arm["telemetry"])
        base.close(
            arm["timed_valid_tokens"] / summary["pooled"]["joules"],
            arm["telemetry"]["tokens_j"],
        )
        p50, p95 = _cadence(zip(*matrix, strict=True))
        require(
            abs(p50 - arm["p50_max_rank_seconds"]) <= 1e-6
            and abs(p95 - arm["p95_max_rank_seconds"]) <= 1e-6
        )
        for rank, row in enumerate(matrix):
            for k, block in enumerate(blocks["rank_seconds"][i]):
                observed = math.fsum(cell[4] for cell in row[k * 15 : (k + 1) * 15])
                require(abs(observed - block[rank]) <= 15e-6)
    stamp = boards.digest(data)
    require(stamp == MATRIX or (candidate is True and MATRIX == ""))
    return stamp


def by_draw(data, recycles=None):
    """Group matching updates by seed-42 recycle count after validation."""
    a, b, gains, omitted = boards.group_updates(data, ROLES, boards.DRAWS, recycles)
    for role, arm in zip(ROLES, (a, b), strict=True):
        steps = [
            cells
            for r, cells in zip(
                boards.DRAWS[20:], zip(*data[role], strict=True), strict=True
            )
            if recycles is None or r == recycles
        ]
        arm["p50"], arm["p95"] = _cadence(steps)
        arm["joules"] = math.fsum(cell[5] for step in steps for cell in step)
        arm["j_update"] = arm["joules"] / len(steps)
    return dict(
        n=len(gains),
        wins=sum(x > 0 for x in gains),
        saved_ms=1000 * fmean(gains),
        min_ms=1000 * min(omitted),
        original=a,
        fused=b,
    )


def report(data):
    check(data)
    pair, _ = _receipts()
    first, second = (pair[k]["job"] for k in ROLES)
    rows = []
    for count in (None, 0, 1, 2, 3):
        group = by_draw(data, count)
        a, b = (group[k] for k in ROLES)
        rows.append(
            f"| {'All' if count is None else count} | {group['wins']}/{group['n']} "
            f"| {group['saved_ms']:+.1f} | {group['min_ms']:+.1f} "
            f"| {a['p50']:.3f} → {b['p50']:.3f} | {a['p95']:.3f} → {b['p95']:.3f} "
            f"| {a['active']:.2f} → {b['active']:.2f} "
            f"| {a['watts']:.1f} → {b['watts']:.1f} "
            f"| {a['j_update'] / 1000:.2f} → {b['j_update'] / 1000:.2f} "
            f"| {a['full']:.1f} → {b['full']:.1f} "
            f"| {a['full_hot']:.1f} → {b['full_hot']:.1f} |"
        )
    return "\n".join(
        [
            "# H100 activity with batched indexing and ordered FP32 additions",
            "",
            f"[Original {first} → fused {second}]({STEM}-pair.json), seed 42, standard "
            f"optimizer, 768 tokens. [Board data]({STEM}-power.json) cover updates "
            "221–400 on eight H100s per arm. Throughput uses the slowest cumulative "
            "rank and changed by "
            f"{pair['comparison']['throughput_pct']:+.2f}%.",
            "",
            "| Recycles | Wins | Saved ms | Min ms | p50 s | p95 s | GPU active % | "
            "Counter W/GPU | kJ/update | Full % | Full and ≥630 W % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "Wins and savings compare mean rank time on matched updates. Min gives the "
            "smallest mean saving after omitting each pair of adjacent "
            f"[15-update blocks]({STEM}-pair-blocks.json). Percentiles use the "
            "slowest rank on each update.",
            "",
            "Activity is time weighted and includes collective waits. Counter watts "
            "divide energy by board time. Energy per update covers all eight GPUs. "
            "Full counts samples at 100% activity. The final column also requires "
            "at least 90% of the 700 W limit in the same sample. Two-second sampling "
            "can miss short peaks.",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--emit", metavar="CAMPAIGN")
    for name in ("candidate-digest", "check", "report"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.emit is not None:
        print(emit(args.emit))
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
