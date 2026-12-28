"""Rebuild the two-node 768 indexing power comparison from verified receipts.

Save timing and block receipts first. Feed --emit to PYTHONPATH=candidate/src
python3 -BS - inside the private campaign. Pipe the output to --candidate-digest
and bind MATRIX after independent review. Read the same output with --check,
then use --report with the checked JSON on stdin.
"""

import argparse
import inspect
import json
import math
import sys
from statistics import fmean, median

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import paired_blocks
from scripts.openbind.profiling import stack_power_adds as power
from scripts.openbind.profiling import tpf_dual_power as boards
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_power_repeat import _close as close

STEM = "group-index-batch-768-2x8"
JOBS = (9888, 9889)
ROLES = ("control", "indexed")
CAMPAIGN = "repeat-RPzKIkJA"
PLAN = "636fe860e85a57cd9728f0e9a62d7b0b1361b71745fc5790a7c725e5e9337474"
READER = "e6f0dc35013568dec81e9fea11b2f75e3379a32c05f075cdc5078493ded13c61"
MATRIX = "3dfc4c16aff1dfd45b11c61f09289cf6cca0de74e5cda599db82fa0207d6c7f5"


def _export(root, header, draws, cells, digest):
    """Validate private campaign sources before importing the original readers."""
    import hashlib
    from pathlib import Path

    def verify(path, stamp):
        require(
            path.resolve(strict=True) == path
            and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == stamp
        )

    require(root.name == CAMPAIGN)
    verify(root / "plan.json", PLAN)
    plan = json.loads((root / "plan.json").read_bytes(), object_pairs_hook=unique)
    for side in ("baseline", "candidate"):
        src = root / side / "src"
        manifest = root / side / "preflight/helpers"
        verify(manifest, plan["manifests"][side + "/helpers"])
        for line in manifest.read_text().splitlines():
            stamp, name = line.split("  ", 1)
            verify(src / name, stamp)
        reader = src / "scripts/openbind/profiling/index16_pair.py"
        verify(reader, READER)

    from scripts.openbind.profiling import index16_pair as pair
    from scripts.openbind.summarize import read_rank

    require(Path(pair.__file__).resolve() == reader)
    require(digest(pair.extract(root, *JOBS)) == header["timing"])
    result = dict(header)
    placement = None
    for key, job, role in zip(pair.KEYS, JOBS, ROLES, strict=True):
        attempt = pair.compare_runs.attempt(root, pair.side(key), key)
        run = pair.compare_runs.run_path(attempt)
        records, devices = [], []
        for rank in range(16):
            path = root / "observations" / key / f"gpu-{rank:05d}.json"
            log = run / f"metrics/rank-{rank:05d}.jsonl"
            require(
                path.resolve(strict=True) == path and log.resolve(strict=True) == log
            )
            r = json.loads(path.read_bytes(), object_pairs_hook=unique)
            start, updates, _, timed = read_rank(log, rank, 16)
            require(
                r["job"] == str(job)
                and type(r["rank"]) is int
                and r["rank"] == rank
                and r["device"] == start["device_assignment"]
                and list(updates) == list(range(201, 401))
                and timed == list(range(221, 401))
            )
            devices.append(r["device"])
            for step, expected in enumerate(draws, 201):
                (draw,) = updates[step]["microbatches"]
                require(type(draw["recycles"]) is int and draw["recycles"] == expected)
            row = cells(r)
            require(
                all(
                    abs(cell[4] - updates[s]["seconds"]) <= 1e-6
                    for cell, s in zip(row, timed, strict=True)
                )
            )
            records.append(row)
        require(len(set(devices)) == 16 and placement in (None, devices))
        placement = devices
        result[role] = records
    return result


def _receipts():
    from scripts.openbind.profiling import index16_pair_check

    paths = [card.ROOT / f"{STEM}-pair{suffix}.json" for suffix in ("", "-blocks")]
    require(all(p.resolve(strict=True) == p and p.is_file() for p in paths))
    pair, blocks = map(card.read, paths)
    index16_pair_check.validate(pair)
    require(tuple(pair[role]["job"] for role in ROLES) == JOBS)
    paired_blocks.verify(blocks, pair)
    return pair, blocks


def _header(pair, blocks):
    return dict(
        version=1,
        columns=power.HEADER["columns"],
        timing=boards.digest(pair),
        blocks=boards.digest(blocks),
        draws=boards.digest(boards.DRAWS),
    )


def emit():
    # Keep the existing monitor edge interpolation, full and hot count windows.
    # The private eight-board helper takes boards per node, not world size.
    return f"""import hashlib, json, sys
from pathlib import Path
from bisect import bisect_left

CAMPAIGN = {CAMPAIGN!r}
JOBS = {JOBS!r}
ROLES = {ROLES!r}
PLAN = {PLAN!r}
READER = {READER!r}
DRAWS = {boards.DRAWS!r}
HEADER = {_header(*_receipts())!r}

{inspect.getsource(require)}
{inspect.getsource(unique)}
{inspect.getsource(boards.digest)}
def cells(record):
    from scripts.openbind.profiling import observations
    from scripts.openbind.summarize import require
{inspect.getsource(power.cells).split(chr(10), 1)[1]}
{inspect.getsource(_export)}
try:
    result = _export(Path.cwd(), HEADER, DRAWS, cells, digest)
    print(json.dumps(result,allow_nan=False,separators=(",",":")))
except Exception as exc:
    tb=exc.__traceback__
    while tb.tb_next:
        tb=tb.tb_next
    sys.exit("Invalid board export in %s at %d" % (
        tb.tb_frame.f_code.co_name,tb.tb_lineno))
"""


def _telemetry(rows, reference):
    """The training receipt gives equal weight to each time-averaged board."""
    for key in ("gpu", "watts"):
        close(fmean(r[key] for r in rows), reference[key])
    energy = math.fsum(r["joules"] for r in rows)
    close(energy, reference["joules"])
    close(energy / 180, reference["j_update"])
    activity = [r["gpu"] for r in rows]
    close(max(activity) - min(activity), reference["gpu_spread"])


def _arm(matrix, timing, blocks):
    require(
        type(matrix) is list
        and len(matrix) == 16
        and all(type(row) is list and len(row) == 180 for row in matrix)
        and all(type(x) is list and len(x) == 8 for row in matrix for x in row)
        and len(timing["node_telemetry"]) == 2
        and len(blocks) == 12
    )
    totals = [power._totals(row) for row in matrix]
    for rank, row in enumerate(matrix):
        for k, block in enumerate(blocks):
            seconds = math.fsum(cell[4] for cell in row[k * 15 : (k + 1) * 15])
            require(abs(block[rank] - seconds) <= 15e-6)
    _telemetry(totals, timing["telemetry"])
    for i, node in enumerate(timing["node_telemetry"]):
        _telemetry(totals[i * 8 : (i + 1) * 8], node)
    energy = math.fsum(row["joules"] for row in totals)
    require(energy > 0)
    close(timing["timed_valid_tokens"] / energy, timing["telemetry"]["tokens_j"])
    # Match summarize.load_run's per-update rank maxima and nearest-rank p95.
    # The observer clock can differ from the training log by 1 µs per update.
    cadence = sorted(
        max(cell[4] for cell in step) for step in zip(*matrix, strict=True)
    )
    for key, seconds in (
        ("p50_max_rank_seconds", median(cadence)),
        ("p95_max_rank_seconds", cadence[math.ceil(0.95 * len(cadence)) - 1]),
    ):
        require(abs(seconds - timing[key]) <= 1e-6)
    counters = timing["power"]
    require(
        counters["limit_w"] == 700
        and counters["updates"] == 2880
        and all(
            type(counters[k]) is int and sum(row[k] for row in totals) == counters[k]
            for k in ("samples", "full_gpu", "full_near_limit", "updates_near")
        )
    )
    close(fmean(x["counter_w"] for x in totals), counters["mean_counter_w"])
    close(max(x[5] / x[4] for row in matrix for x in row), counters["max_update_w"])
    duration = max(x["seconds"] for x in totals)
    require(math.isclose(duration, timing["timed_seconds"], abs_tol=1e-6))
    close(timing["timed_seconds"], timing["seconds_per_update"] * 180)


def check(data, *, candidate=False):
    pair, blocks = _receipts()
    header = _header(pair, blocks)
    require(
        type(data) is dict
        and data.keys() == header.keys() | set(ROLES)
        and all(type(data[k]) is type(v) and data[k] == v for k, v in header.items())
    )
    for i, role in enumerate(ROLES):
        _arm(data[role], pair[role], blocks["rank_seconds"][i])
    stamp = boards.digest(data)
    require(stamp == MATRIX or (candidate and not MATRIX))
    return stamp


def _line(label, data, recycles=None):
    a, b, savings, omitted = boards.group_updates(data, ROLES, boards.DRAWS, recycles)
    ms = 1000 * fmean(savings)
    idle = 1000 * (a["idle"] - b["idle"])
    return (
        f"| {label} | {sum(v > 0 for v in savings)}/{len(savings)} "
        f"| {ms:+.1f} | {min(omitted) * 1000:+.1f} | {idle:+.1f} "
        f"| {ms - idle:+.1f} | {a['active']:.2f} → {b['active']:.2f} "
        f"| {a['watts']:.1f} → {b['watts']:.1f} "
        f"| {a['full']:.1f} → {b['full']:.1f} "
        f"| {a['full_hot']:.1f} → {b['full_hot']:.1f} |"
    )


def report(data):
    check(data)
    rows = [_line("Both nodes", data)]
    for i, label in enumerate(("Node A", "Node B")):
        part = {k: data[k][8 * i : 8 * (i + 1)] for k in ROLES}
        rows.append(_line(label, part))
    rows.extend(_line(f"Recycles {r}", data, r) for r in range(4))
    return "\n".join(
        [
            "# H100 activity with two-node indexing at 768 tokens",
            "",
            f"[Control {JOBS[0]} → indexed {JOBS[1]}]({STEM}-pair.json) with "
            "background delivery and the standard optimizer. The [board data]"
            f"({STEM}-power.json) cover 2,880 rank updates per arm on 16 H100s. "
            "Each node contributes eight ranks in the same placement across runs. "
            "Recycle rows combine both nodes.",
            "",
            "| Scope | Wins | Saved ms | Min ms | Idle saved ms | Active saved ms | "
            "GPU active % | Counter W/GPU | Full % | Full and ≥630 W % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "Wins compare mean rank time on the same update. Positive savings favor "
            "indexing. Min drops each adjacent pair of [15-update blocks]"
            f"({STEM}-pair-blocks.json) in turn and reports the smallest mean saving. "
            "Training throughput uses the slowest cumulative rank over updates "
            "221–400. Node differences share the same synchronization barriers.",
            "",
            "Idle and active time estimates split mean rank time using integrated "
            "GPU activity. Active time includes collective waits. Counter watts "
            "divide total energy by total board time. Full counts readings at "
            "100% activity. The last column also requires at least 90% of the "
            "700 W limit in that reading. Two-second samples can miss short peaks.",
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
