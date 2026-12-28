"""Partition completed clean jobs from a private campaign directory.

Stream this file to python3 -BS - [--observe] ROLE KEY ID [ROLE KEY ID ...].
Slurm and launcher boundaries have one-second resolution.
Setup includes input checks and runtime staging. Launcher covers configuration
through srun. The rank residual includes startup, restore, save and teardown.
Validation covers summary and checkpoint verification. Postcheck includes
audit, experiment-specific checks and cleanup up to the Slurm end.

--observe estimates the split within the rank residual from the original
monitor file mtimes. These include unknown clock offsets and file write delays.
Use only on the private files, since archive copies can change their mtimes.
"""

import calendar
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ISO = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
ID = r"[1-9][0-9]{0,11}"
BACKENDS = {"native", "cueq", "triton", "turbo", "turboatt", "turbomul"}


def require(ok):
    if not ok:
        raise ValueError("Invalid clean job evidence")


def read(path, limit=2**22):
    require(
        path.resolve(strict=True) == path
        and path.is_file()
        and path.stat().st_size < limit
    )
    return path.read_text(errors="replace")


def account(ids):
    """Request only the allocation records. Suppress raw scheduler diagnostics."""
    result = subprocess.run(
        [
            "sacct",
            "-nXP",
            "-j",
            ",".join(map(str, ids)),
            "-o",
            "JobIDRaw,State,ExitCode,Start,End,ElapsedRaw",
        ],
        env=dict(os.environ, TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard"),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    jobs = {}
    for row in result.stdout.splitlines():
        number, state, code, start, end, elapsed = row.split("|")
        require(
            re.fullmatch(ID, number)
            and int(number) not in jobs
            and (state, code) == ("COMPLETED", "0:0")
            and re.fullmatch(ISO, start)
            and re.fullmatch(ISO, end)
            and re.fullmatch(ID, elapsed)
        )
        a, b = datetime.fromisoformat(start), datetime.fromisoformat(end)
        require((b - a).total_seconds() == int(elapsed))
        jobs[int(number)] = (a, b)
    require(jobs.keys() == set(ids))
    return jobs


def campaign(root):
    plan = json.loads(read(root / "plan.json"))
    case = plan["case"]
    require(
        all(
            type(plan[k]) is int
            for k in ("nodes", "per_node", "crop", "first", "last", "rank")
        )
        and (plan["nodes"], plan["per_node"]) in {(1, 8), (2, 4), (2, 8), (4, 4)}
        and plan["crop"] in (384, 640, 768)
        and 201 < plan["first"] <= plan["last"] < 400
        and plan["rank"] in range(8)
        and plan["backend"] in BACKENDS
        and re.fullmatch(
            r"suite|S0[1-7]|(?:candidate-)?placement|candidate-scale|"
            r"(?:receiver|bmm|gate|residual|stack-index)-pair",
            case,
        )
        and plan["jobs"]
    )
    expected = []
    clean = {}
    for side, key, mode in plan["jobs"]:
        require(
            side in ("baseline", "candidate")
            and re.fullmatch(r"[a-zA-Z0-9_-]+", key)
            and (side, key) not in expected
            and (mode == "off" or mode == "nsys" and case.startswith("S"))
        )
        expected.append((side, key))
        if mode == "off":
            backend = plan["backend"]
            if case == "suite":
                backend = (
                    plan["candidate_backend"]
                    if side == "candidate"
                    else key.split("-")[0]
                )
            require(backend in BACKENDS)
            clean[side, key] = backend
    if case == "suite":
        expected += [("analysis", "timing"), ("analysis", "quality")]
    elif (
        any(mode == "nsys" for _, _, mode in plan["jobs"])
        or ("baseline", "clean-3") in clean
    ):
        # Legacy trace comparisons and the three-round clean S01 campaigns.
        expected.append(("analysis", "compare"))
    ledger = [s.split() for s in read(root / "submission/ids").splitlines()]
    require(
        all(len(r) == 3 and re.fullmatch(ID, r[2]) for r in ledger)
        and len(set(r[2] for r in ledger)) == len(ledger)
        and [(s, k) for s, k, _ in ledger] == expected
    )
    return plan, {
        (s, k): (int(j), clean[s, k]) for s, k, j in ledger if (s, k) in clean
    }


def trainer(run, world):
    """The maxima for warmup, timed and all updates may be on different ranks."""
    summary = json.loads(read(run / "summary.json"))
    verified = json.loads(read(run / "verified.json"))
    counts = dict(
        start_step=200,
        end_step=400,
        updates=200,
        timed_updates=180,
        world_size=world,
        crops=200 * world,
        distinct_devices=world,
    )
    require(
        summary["run"] == run.name
        and summary["finite"] is summary["complete"] is True
        and all(type(summary[k]) is int and summary[k] == n for k, n in counts.items())
        and verified["global_step"] == 400
        and verified["next_epoch"] == 2
        and re.fullmatch(r"[0-9a-f]{64}", verified["sha256"])
    )

    def seconds(key):
        value = summary[key]
        require(type(value) in (int, float) and math.isfinite(value) and value > 0)
        return value

    total, timed = seconds("all_updates_seconds"), seconds("timed_seconds")
    require(timed < total and math.isclose(seconds("seconds_per_update"), timed / 180))
    durations = dict(all_updates_s=total, timed_s=timed)
    if "warmup_seconds" in summary:
        warm = seconds("warmup_seconds")
        require(warm < total <= timed + warm + 1e-5)
        durations.update(warmup_s=warm)
    if "first_update_seconds" in summary:
        first = seconds("first_update_seconds")
        require(first < durations.get("warmup_s", total))
        durations.update(first_update_s=first)
    return durations


def checkpoint_mtime(run):
    """Stat only. Lightning can publish a single sibling filename link."""
    folder = run / "checkpoints"
    if not os.path.lexists(folder):
        return None
    require(folder.resolve(strict=True) == folder and folder.is_dir())
    path = folder / "last.ckpt"
    if not os.path.lexists(path):
        return None
    if path.is_symlink():
        name = os.readlink(path)
        require(Path(name).name == name and Path(name).suffix == ".ckpt")
        path = folder / name
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_size > 0)
    return info.st_mtime


def span(values):
    return max(values) - min(values)


def observation(root, run, side, key, row, rank_start):
    """Anchor each local final sensor tick approximately at the JSON write."""
    per = row["per_node"]
    world = per * row["nodes"]
    name = f"{side}-{key}" if key.startswith("clean-") else key
    directory = root / "observations" / name
    files = [directory / f"gpu-{r:05d}.json" for r in range(world)]
    require(
        directory.resolve(strict=True) == directory
        and sorted(directory.glob("gpu-*.json")) == files
    )
    origin = calendar.timegm(rank_start.timetuple())
    devices, mtimes, lags, finishes, clocks, offsets = [], [], [], [], [], []
    for rank, path in enumerate(files):
        record = json.loads(read(path))
        bounds = record["bounds"]
        require(
            record["job"] == str(row["job"])
            and all(type(record[k]) is int for k in ("rank", "local", "node"))
            and record["rank"] == rank
            and (record["node"], record["local"]) == divmod(rank, per)
            and re.fullmatch("[a-f0-9]{64}", record["device"])
            and len(bounds) == 201
            and all(type(s) is int and s == i for i, (s, _) in enumerate(bounds, 200))
        )
        devices.append(record["device"])
        times = [t for _, t in bounds]
        samples = [r["t"] for r in record["samples"]]
        require(
            len(samples) > 2
            and all(
                type(t) in (float, int) and math.isfinite(t) and t > 0
                for t in times + samples
            )
            and all(a < b for a, b in zip(times, times[1:]))
            and all(0 < b - a <= 6 for a, b in zip(samples, samples[1:]))
            and samples[0] <= times[0] < times[-1] <= samples[-1]
        )
        clocks.append(times)
        written = path.stat().st_mtime - origin
        lag = samples[-1] - times[-1]
        require(times[-1] - times[0] + lag <= written <= row["rank_s"])
        mtimes.append(written)
        lags.append(lag)
        finishes.append(written - lag)
        offsets.append(written - samples[-1])
    summary = json.loads(read(run / "summary.json"))
    require(
        len(set(devices)) == world
        and hashlib.sha256(json.dumps(devices).encode()).hexdigest()
        == summary["provenance"]["placement"]
    )
    for field, lo, hi in (
        ("first_update_s", 0, 1),
        ("warmup_s", 0, 20),
        ("timed_s", 20, 200),
        ("all_updates_s", 0, 200),
    ):
        if field in row:
            require(
                math.isclose(
                    row[field],
                    max(t[hi] - t[lo] for t in clocks),
                    rel_tol=0,
                    abs_tol=1e-6,
                )
            )
    # Follow the same maximum-duration rank as all_updates_s, even if another
    # monitor writes later. Never subtract monotonic times on different hosts.
    slowest = max(range(world), key=lambda r: clocks[r][-1] - clocks[r][0])
    end = finishes[slowest]
    result = dict(
        ranks=world,
        bounds_per_rank=201,
        approx_before_updates_s=end - row["all_updates_s"],
        approx_after_updates_s=row["rank_s"] - end,
        approx_finish_skew_s=span(finishes),
        mtime_skew_s=span(mtimes),
        max_sample_lag_s=max(lags),
        marker_resolution_s=1,
        clock_flush_bound_known=0,
        max_within_node_anchor_skew_s=max(
            span(offsets[i : i + per]) for i in range(0, world, per)
        ),
        max_within_node_finish_skew_s=max(
            span([t[-1] for t in clocks[i : i + per]]) for i in range(0, world, per)
        ),
    )
    checkpoint = checkpoint_mtime(run)
    if checkpoint is not None and max(mtimes) <= checkpoint - origin <= row["rank_s"]:
        result.update(
            approx_finish_to_checkpoint_s=checkpoint - origin - end,
            approx_checkpoint_to_rank_end_s=row["rank_s"] - (checkpoint - origin),
        )
    return result


def measure(root, plan, side, key, job, backend, bounds, observe=False):
    base, crop = root / side, plan["crop"]
    world = plan["nodes"] * plan["per_node"]
    run = base / "runs" / f"compare-{backend}-{crop}-{job}"
    (pointer,) = read(base / "plan" / key).splitlines()
    folder = Path(pointer)
    config = [
        backend,
        crop,
        "off",
        plan["first"] - 1,
        plan["last"] + 1,
        400,
        plan["rank"],
    ]
    require(
        folder.parent == base
        and pointer == str(folder)
        and re.fullmatch(rf"{backend}-{crop}-off\.[a-zA-Z0-9]{{8}}", folder.name)
        and read(folder / "id").splitlines() == [str(job)]
        and read(folder / "config").split() == list(map(str, config))
        and read(folder / "run").splitlines() == [str(run)]
        and read(folder / "verified") == ""
        and not os.path.lexists(folder / "partial-verified")
        and json.loads(read(folder / "audit.json"))["matches"]
        == [dict(run=run.name, epoch=1, matched_samples=world * 200)]
    )
    times = trainer(run, world)
    log = read(folder / "job.log", 2**27).splitlines()
    markers = [i for i, line in enumerate(log) if re.fullmatch(ISO + "Z", line)]
    start_line = f"Starting compare {backend} {crop} on {world} GPU(s) in {run}"
    check = "Checking the full checkpoint after 400 updates"
    done = f"Verified compare {backend} {crop}"
    require(
        len(markers) == 4
        and log.count(start_line) == log.count(check) == log.count(done) == 1
        and log.index(start_line) < markers[0]
        and markers[2] < log.index(check) < log.index(done) < markers[3]
    )
    start, end = bounds
    stamps = [start, *(datetime.fromisoformat(log[i][:-1]) for i in markers), end]
    require(stamps == sorted(stamps))
    setup, launcher, rank, validation, post = [
        int((b - a).total_seconds()) for a, b in zip(stamps, stamps[1:])
    ]
    elapsed = int((end - start).total_seconds())
    require(rank >= times["all_updates_s"])
    row = dict(
        job=job,
        nodes=plan["nodes"],
        per_node=plan["per_node"],
        crop=crop,
        updates=200,
        timed_updates=180,
        elapsed_s=elapsed,
        setup_s=setup,
        launcher_s=launcher,
        rank_s=rank,
        rank_residual_s=rank - times["all_updates_s"],
        validation_s=validation,
        postcheck_s=post,
        overhead_s=elapsed - times["all_updates_s"],
        **times,
    )
    if observe:
        require(plan.get("observe") == 1)
        row["observation"] = observation(root, run, side, key, row, stamps[2])
    return row


def extract(root, requests, *, observe=False):
    """Return jobs in requested order after checking the submission order."""
    root = Path(root).absolute()
    plan, ledger = campaign(root)
    ids = [job for _, _, job in requests]
    require(
        ids
        and len(ids) == len(set(ids))
        and all(
            type(j) is int and (s, k) in ledger and ledger[s, k][0] == j
            for s, k, j in requests
        )
    )
    windows = account(ids)
    ordered = [windows[j] for j, _ in ledger.values() if j in windows]
    require(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])))
    return dict(
        jobs=[
            measure(root, plan, s, k, j, ledger[s, k][1], windows[j], observe)
            for s, k, j in requests
        ]
    )


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        observe = "--observe" in args
        if observe:
            require(args[0] == "--observe" or args[-1] == "--observe")
            args.remove("--observe")
        require(len(args) % 3 == 0 and all(re.fullmatch(ID, j) for j in args[2::3]))
        queries = [(s, k, int(j)) for s, k, j in zip(args[::3], args[1::3], args[2::3])]
        print(
            json.dumps(extract(Path.cwd(), queries, observe=observe), allow_nan=False)
        )
    except Exception:
        sys.exit("Invalid or incomplete job overhead evidence")
