"""Rehearse one bounded archive decoder on the measured 9602 request clock.

Both CPU arms queue 16 draws per rank. Only the trial inflates eligible
members of the current draw in a helper thread. No speculative parsing,
no extra worker, and no change to the order or amount of training work.
"""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import (
    lead_cpu,
    zip16_pace,
    zip_overlap_worker,
)

BASE = "72348e3830529ed14628b78086d6afc7c34775199588560846e5ddf84be419f1"
TRACE = "zip16-service-9602.json"
DEPTHS = dict(baseline=16, candidate=16)
VOLUME = ("paths", "archives", "members", "input_bytes", "output_bytes")
NATIVE = ("native_members", "native_input_bytes", "native_output_bytes", "native_ns")


def check(ok):
    if not ok:
        raise ValueError("Inconsistent bounded archive replay")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def reference(root=card.ROOT):
    ranks = zip16_pace.inputs(root)["depth16"]["ranks"]
    result = []
    for records in ranks:
        # Worker startup ends at first receipt. Anchor every subsequent
        # request to that same point on the real training timeline.
        zero = records[0][0] + records[0][1]
        deadlines = [0] + [row[0] - zero for row in records[1:]]
        clock = []
        for i, (_, lag, wait) in enumerate(records):
            span = deadlines[i + 1] - deadlines[i] if i + 1 < len(records) else 0
            check((span > 0 if i < 199 else span == 0) and zero > 0)
            clock.append([span, lag, wait])
        result.append(clock)
    payload = (
        json.dumps(
            dict(job=9602, depth=16, ranks=result),
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        + b"\n"
    )
    return result, payload


def edit(path, changes):
    src = path.read_text()
    for old, new in changes:
        check(src.count(old) == 1)
        src = src.replace(old, new)
    compile(src, path.name, "exec")
    path.write_text(src)


def stage(root):
    from scripts.openbind.profiling import zip16_service_worker

    root = root.resolve(strict=True)
    manifest = root / "sha256sums"
    check(sha(manifest.read_bytes()) == BASE and not manifest.is_symlink())
    paths = []
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ")
        path = root / name
        check(path.resolve(strict=True) == path and sha(path.read_bytes()) == digest)
        paths.append(name)
    _, payload = reference()
    with (root / TRACE).open("xb") as out:
        out.write(payload)
    paths.append(TRACE)
    zip16_service_worker.adapt(root)
    # Keep the original loader construction and change depth only before
    # starting its single iterator, as in the measured 9602 replay.
    edit(
        root / "prefetch_parity.py",
        [
            (
                'DEPTHS = {"baseline": 12, "candidate": 12}',
                'DEPTHS = {"baseline": 16, "candidate": 16}',
            ),
        ],
    )
    edit(
        root / "lead_cpu.py",
        [
            (
                "the preceding target plus the FULL 9516 step duration",
                "the 9602 request deadline relative to the first delivery",
            ),
            ("both wide readers at depth 12", "both bounded readers at depth 16"),
            (lead_cpu.TRACE, TRACE),
            (lead_cpu.SCHEDULE, sha(payload)),
            ("reference_job=9516,", "reference_job=9602, bounded_overlap=True,"),
            (
                'WIDE_DEPTHS = {"baseline": 12, "candidate": 12}',
                'WIDE_DEPTHS = {"baseline": 16, "candidate": 16}',
            ),
            (
                "depth == 12 and callable(loader.worker_init_fn)",
                "depth == 16 and callable(loader.worker_init_fn)",
            ),
            (
                'if side == "compare":',
                'require(overlap, "Missing overlap worker")\n    if side == "compare":',
            ),
        ],
    )
    # Previously only wide decoder calls counted as native. Here a staged
    # member displaces one bounded fallback, so total bytes must still match.
    edit(
        root / "zip_overlap_worker.py",
        [
            (
                '    "fallback_members",\n    "fallback_input_bytes",\n'
                '    "fallback_output_bytes",\n',
                "",
            ),
            (
                '        and c["paths"] == c["archives"] <= c["members"]',
                f"        and all(c[k] == 0 for k in {NATIVE!r})\n"
                '        and c["paths"] == c["archives"] <= c["members"]',
            ),
        ],
    )
    manifest.write_text(
        "".join(f"{sha((root / name).read_bytes())}  {name}\n" for name in paths)
    )
    return sha(manifest.read_bytes())


def validate(data, job, manifest):
    clock, payload = reference()
    meta = dict(
        lead_cpu.META,
        reference_job=9602,
        bounded_overlap=True,
        schedule_sha256=sha(payload),
    )
    with (
        patch.object(lead_cpu, "WIDE_DEPTHS", DEPTHS),
        patch.object(lead_cpu, "META", meta),
        patch.object(lead_cpu, "schedule", return_value=clock),
        patch.object(zip_overlap_worker, "VOLUME", VOLUME),
    ):
        summary = lead_cpu.validate(data, job=job, manifest=manifest, overlap=True)
    for window in summary["overlap"].values():
        for side in DEPTHS:
            totals = window[side]["total"]
            check(all(totals[k] == 0 for k in NATIVE))
    return summary


def measurements(data, summary, history):
    """Separate missed deadlines from time actually blocked in next()."""
    reference_times, _ = reference()
    selected = [
        (r, i)
        for r, clock in enumerate(reference_times)
        for i in range(20, 200)
        if clock[i][1] > 0
    ]
    check(len(selected) == 8 and {r for r, _ in selected} == {8, 9})
    result = {}
    for window, record in summary["overlap"].items():
        for side in DEPTHS:
            now, prior = record[side]["total"], history[window][side]["total"]
            check(all(now[k] == prior[k] for k in VOLUME))
    timed = summary["overlap"]["221_400"]
    for side in DEPTHS:
        rows = data[side]["ranks"]
        runtime = timed[side]
        total = runtime["total"]
        totals = summary[side]["timed"]
        draws = total["count"]
        check(draws == 2880)
        by_rank = runtime["elapsed_ns_by_rank"]
        check(min(by_rank) > 0)
        waits = [rows[r][i][3] for r, i in selected]
        missed = sum(rows[r][i][1] > 0 for r, i in selected)
        check(missed == totals["historical_hits"])
        result[side] = dict(
            mean_service_ms=total["elapsed_ns"] / draws / 1e6,
            cpu_ms=total["cpu_ns"] / draws / 1e6,
            worker_ms=[t / 180e6 for t in by_rank],
            max_worker_ms=max(by_rank) / 180e6,
            parser_ms=total["parse_ns"] / draws / 1e6,
            planning_ms=total["plan_ns"] / draws / 1e6,
            background_ms=total["overlap_service_ns"] / draws / 1e6,
            before_parser_ms=total["overlap_before_ns"] / draws / 1e6,
            staged=total["overlap_hits"],
            members=total["members"],
            missed=totals["late"],
            slip_s=totals["max_request_slip_ns"] / 1e9,
            blocking_s=totals["wait_ns"] / 1e9,
            selected_missed=missed,
            selected_blocking_s=sum(waits) / 1e9,
            startup_s=summary[side]["max_startup_ns"] / 1e9,
            worker_gib=summary[side]["max_worker_rss_kib"] / 2**20,
            max_fds=summary[side]["max_fds"],
            min_shm_gib=summary[side]["min_sampled_node_shm_free_bytes"] / 2**30,
        )
    return result


def report(data, job, manifest):
    summary = validate(data, job, manifest)
    path = card.ROOT / "zip16-wide-overlap-cpu-timings.json"
    check(
        sha(path.read_bytes())
        == "1f49c869848a0d4fd88b381284bd11a7cb7eb7550cb1a711be8980353dc197c2"
    )
    prior = lead_cpu.validate(
        card.read(path),
        job=9557,
        manifest="c5381febfeb411ac0672844b4abdba0fc2694d43f4ced41a854819e5be58a5e6",
        overlap=True,
    )
    results = measurements(data, summary, prior["overlap"])
    a, b = results["baseline"], results["candidate"]
    lines = [
        "# Overlapping CPU decompression at depth 16",
        "",
        f"CPU job {job} replayed 16 ranks on one worker. Both arms matched 3,200 "
        "batches, 1,220,264 tensors and all 16 final generator states. Total "
        "member counts and byte volumes match job 9557. The table covers 2,880 "
        "timed draws unless otherwise indicated.",
        "",
        "| Measurement | Foreground | Background helper |",
        "|---|---:|---:|",
    ]
    for k, label in (
        ("mean_service_ms", "Mean worker ms/draw"),
        ("max_worker_ms", "Slowest rank mean ms"),
        ("cpu_ms", "Mean worker CPU ms"),
        ("planning_ms", "Path planning ms"),
        ("parser_ms", "Foreground parsing ms"),
        ("background_ms", "Helper service ms"),
        ("before_parser_ms", "Helper service before parser ms"),
        ("staged", "Members supplied by helper"),
        ("members", "Total members"),
        ("missed", "Missed deadlines"),
        ("slip_s", "Largest request slip s"),
        ("blocking_s", "Total blocking across ranks s"),
        ("selected_missed", "Misses at 9602’s eight late draws"),
        ("selected_blocking_s", "Blocking at those draws s"),
        ("startup_s", "Longest startup s"),
        ("worker_gib", "Peak worker GiB"),
        ("max_fds", "Peak sampled descriptors"),
        ("min_shm_gib", "Minimum sampled free shared GiB"),
    ):
        fmt = "d" if type(a[k]) is int else ".3f"
        lines.append(f"| {label} | {a[k]:{fmt}} | {b[k]:{fmt}} |")
    lines.extend(
        [
            "",
            "| Rank | Foreground ms/draw | Helper ms/draw | Service reduction |",
            "|---:|---:|---:|---:|",
        ]
    )
    for rank, (x, y) in enumerate(zip(a["worker_ms"], b["worker_ms"], strict=True)):
        lines.append(f"| {rank} | {x:.1f} | {y:.1f} | {1 - y / x:+.2%} |")
    lines.extend(
        [
            "",
            "Both arms plan the same archives after each crop. Only the trial "
            "starts a helper. Deadlines replay job 9602 relative to the first "
            "arrival and include its historical waits. Requests may slip past "
            "deadlines. Rank clocks are independent. Service and parsing times "
            "overlap. The trial ran second, so warmer files could favor it. "
            "Only matched training can establish an end-to-end gain.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "stage":
        print(stage(Path(sys.argv[2])))
    elif len(sys.argv) == 4 and sys.argv[1] in ("validate", "report"):
        from scripts.openbind.profiling.hopper_checks import unique

        record = json.load(sys.stdin, object_pairs_hook=unique)
        if sys.argv[1] == "report":
            print(report(record, int(sys.argv[2]), sys.argv[3]))
            sys.exit(0)
        print(
            json.dumps(validate(record, int(sys.argv[2]), sys.argv[3]), allow_nan=False)
        )
    else:
        sys.exit("Expected stage ROOT or validate|report JOB MANIFEST")
