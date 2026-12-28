# ruff: noqa: E501
"""Validate native ZIP decoding at one fixed depth on the S01 graph path."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from scripts.openbind.profiling import graph_depth as graph
    from scripts.openbind.profiling import rerun, zip_replay
else:
    import graph_depth as graph
    import rerun
    import zip_replay

require = graph.require
SIDES = ("baseline", "candidate")
PROOF = "docs/research/profiling/hopper-20261225/zip-full-parity.json"
CPU_SHA = "3ea516a661a0430e3af97a49571999a961ade8340703ad1e3f40fa238aeac771"
CPU_MANIFEST = "b2ebaaadaaa46d92c3a8d6f58beb1cd7729962dc746f65baf7d7e717f6297015"
WIDE_PROOF = "docs/research/profiling/hopper-20261225/zip-wide-12-full-parity.json"
WIDE_JOB = 9330
WIDE_SHA = "720f7277fb2192cca319caf61070e6e857030dbe133359227b8ff6864c05cd59"
WIDE_MANIFEST = "32e040684b24a215126e12c54aaa138c3086f0e22b594869a88c14cb6b1a72cb"
WIDE_LIMITS = dict(output=768, compressed=64, disk=512, inflated=1280)
PILOT = "scripts/openbind/pilot_rank.py"
HELPERS = {
    PILOT: "3f31fd606818c6cd10db775e8cee4eab31fce3c588b4c2a4c4b1fdd97665531e",
    "scripts/openbind/profiling/zip_worker.py": "fb330a6989b3e9b578cf177056d71f26a283085394900533582cf3505cff2a46",
    "scripts/openbind/profiling/zip_replay.py": "a91a81cd56c19d34a176f2796f2d5001a92f9500d39358df20230e43f4ff215b",
    "scripts/openbind/profiling/zip_stream.py": "4cffab3229bbfe32b0fa3e718b0a1ec635f0ce221d8a5a962d3afebf4d7e7a50",
    "scripts/openbind/profiling/archive_cost.py": "f7104cc77ddb35bc1e397102a7beb2de1395db0382f647873a628bd632ec6472",
}
WIDE_HELPERS = HELPERS | {
    "scripts/openbind/profiling/zip_worker.py": "bd4420c06b182036d6b5f7e752965dffd2492ae202608609e7a18963db513619",
    "scripts/openbind/profiling/archive_cost.py": "e0c0286fc302744b0e90812ecdfa9ed2bf447a9a4efd7efefc614bf9d2023d63",
}
VOLUME = sorted(k for k in zip_replay.FIELDS if not k.endswith("_ns"))


def profile(experiment):
    """Select a fixed receipt, budget and loader together, before any staging."""
    if experiment == "zip-wide-12":
        require(
            type(WIDE_JOB) is int
            and WIDE_JOB > 0
            and graph.digest(WIDE_SHA)
            and graph.digest(WIDE_MANIFEST),
            "Unqualified depth-12 ZIP replay",
        )
        return SimpleNamespace(
            experiment="zip-wide-12",
            depth=12,
            core=graph.CORE["candidate"],
            helpers=WIDE_HELPERS,
            proof=WIDE_PROOF,
            sha=WIDE_SHA,
            manifest=WIDE_MANIFEST,
            job=WIDE_JOB,
        )
    require(experiment == "zip-stream", "Unknown ZIP comparison")
    return SimpleNamespace(
        experiment="zip-stream",
        depth=8,
        core=graph.CORE["baseline"],
        helpers=HELPERS,
        proof=PROOF,
        sha=CPU_SHA,
        manifest=CPU_MANIFEST,
        job=9308,
    )


def counts(windows):
    return {
        name: {k: sides["candidate"]["total"][k] for k in VOLUME}
        for name, sides in windows.items()
    }


def proof(src, experiment="zip-stream"):
    mode = profile(experiment)
    path = src / mode.proof
    require(
        path.is_file() and rerun.sha(path) == mode.sha,
        "Missing or changed full ordered ZIP replay",
    )
    cpu = json.loads(path.read_bytes())
    if experiment == "zip-wide-12":
        require(
            cpu.get("limits_mib") == WIDE_LIMITS
            and all(type(v) is int for v in cpu["limits_mib"].values()),
            "Unexpected depth-12 ZIP budget",
        )
    require(
        cpu["job"] == mode.job
        and cpu["manifest_sha256"] == mode.manifest
        and cpu["updates"] == 200
        and cpu["ranks"] == 8
        and cpu["matched_batches"] == cpu["audited_batches_per_arm"] == 1600
        and cpu["different_batches"] == 0
        and cpu["baseline"]["tensors"] == cpu["candidate"]["tensors"] > 0
        and cpu["baseline"]["depth"] == cpu["candidate"]["depth"] == mode.depth
        and set(cpu["stream"]) == {"201_400", "221_244", "221_400"},
        "Unqualified CPU replay",
    )
    return counts(cpu["stream"])


def check_helpers(src, experiment="zip-stream"):
    for name, digest in profile(experiment).helpers.items():
        require(rerun.sha(src / name) == digest, f"Unexpected ZIP helper {name}")
    return proof(src, experiment)


def validate_plan(plan):
    require(isinstance(plan, dict), "Invalid ZIP plan")
    mode = profile(plan.get("experiment"))
    return check_plan(plan, mode)


def check_plan(plan, mode, *, scale=False):
    expected = dict(
        case="S01",
        backend="cueq",
        crop=384,
        rank=0,
        first=233,
        last=237,
        stop=244,
        reference=rerun.BASE,
        candidate_head=rerun.BASE,
        experiment=mode.experiment,
        observe=1,
        nodes=1,
        per_node=8,
        train_seed=42,
        turbo_runtime=8399,
        shared_graph_loop=True,
        shared_readinto=True,
        reader_sha256=rerun.READER_SHA256,
        zip_stream=True,
        zip_parity_sha256=mode.sha,
        jobs=graph.JOBS,
        changes={},
        expected_calls=[graph.CLIP, graph.GRAPH],
    )
    if scale:
        expected.update(
            nodes=2,
            parent_job=8433,
            audit_job=8431,
            zip16_pair=True,
            jobs=[[side, "clean-1", "off"] for side in SIDES],
        )
    require(
        set(plan) == expected.keys() | {"manifests", "launcher_sha256"}
        and all(
            type(plan.get(k)) is type(v) and plan[k] == v for k, v in expected.items()
        )
        and graph.digest(plan["launcher_sha256"])
        and graph.digest(mode.sha),
        f"Expected pinned S01 ZIP plan at depth {mode.depth} on {expected['nodes']} node(s)",
    )
    m = plan["manifests"]
    require(
        isinstance(m, dict)
        and len(m) == 4
        and all(m.get(f"{side}/core") == mode.core for side in SIDES)
        and graph.digest(m.get("baseline/helpers"))
        and m["baseline/helpers"] == m.get("candidate/helpers"),
        "Unexpected shared ZIP sources",
    )
    return mode


def rss(attempt, side, *, world=8):
    require(type(world) is int and world in (8, 16), "Unexpected ZIP worker count")
    folder = attempt / "zip-rss"
    files = [folder / f"{side}-{rank}.json" for rank in range(world)]
    require(
        not folder.is_symlink() and set(folder.iterdir()) == set(files),
        "Missing worker memory receipts",
    )
    values = []
    for rank, path in enumerate(files):
        row = graph.read(path)
        require(
            not path.is_symlink()
            and set(row) == {"rank", "count", "peak_kib"}
            and all(type(v) is int for v in row.values())
            and row["rank"] == rank
            and row["count"] == 200
            and row["peak_kib"] > 0,
            "Bad worker memory receipt",
        )
        values.append(row["peak_kib"])
    return values


def hardware(root, plan, key, run, *, world=8):
    """Use the suite monitor on both arms, with the same trainer clock bounds."""
    from scripts.openbind.profiling import compare_runs, observations

    summary, samples, _, timed, _ = compare_runs.load_run(run)
    require(
        type(world) is int
        and world in (8, 16)
        and summary["world_size"] == plan["nodes"] * plan["per_node"] == world,
        "Unexpected ZIP telemetry world",
    )
    rate = (
        sum(s["valid_tokens"] for t in timed for s in samples[t])
        / summary["timed_seconds"]
    )
    steps = []
    gauges = observations.training(
        root, plan, key, summary, rate, SimpleNamespace(writerow=steps.append)
    )
    records = sorted((root / "observations" / key).glob("gpu-*.json"))
    full = high = readings = intervals = sustained = 0
    limits = set()
    for path in records:
        r = graph.read(path)
        lo, hi = r["bounds"][20][1], r["bounds"][-1][1]
        rows = [s for s in r["samples"] if lo <= s["t"] < hi]
        for s in r["samples"]:
            cap = s.get("limit_w")
            require(
                type(cap) in (float, int) and math.isfinite(cap) and cap > 0,
                "Missing enforced power cap",
            )
            limits.add(cap)
            if not lo <= s["t"] < hi:
                continue
            readings += 1
            full += s["gpu"] == 100
            high += s["gpu"] == 100 and s["watts"] >= 0.9 * cap
        for a, b in zip(rows, rows[1:], strict=False):
            intervals += 1
            watts = (b["mj"] - a["mj"]) / (1000 * (b["t"] - a["t"]))
            sustained += watts >= 0.9 * a["limit_w"]
    require(
        len(limits) == 1 and intervals == readings - world > 0,
        "Inconsistent power sample coverage",
    )
    measured = [s for s in steps if s["phase"] == "timed"]
    require(len(measured) == world * 180, "Wrong timed step count")
    result = dict(
        timed=gauges["timed"],
        tokens_s=rate,
        limit_w=limits.pop(),
        samples=readings,
        full_activity=full,
        full_and_90pct=high,
        intervals=intervals,
        intervals_90pct=sustained,
        max_rank_update_w=max(s["joules"] / s["seconds"] for s in measured),
    )
    if world == 16:
        result["nodes"] = gauges["nodes"]
    return result


def check_stream(folder, side, expected, *, proof16=None):
    """Check one side before its counterpart is available for zip_replay.summarize."""
    ranks = range(16 if proof16 is not None else 8)
    require(side in SIDES, "Unknown worker side")
    points = (20, 44, 200)
    paths = {folder / f"{side}-{rank}-{n}.json" for rank in ranks for n in points}
    require(
        folder.is_dir() and not folder.is_symlink() and set(folder.iterdir()) == paths,
        "Unexpected ZIP worker receipts",
    )
    columns = zip_replay.FIELDS | {"elapsed_ns", "cpu_ns"}
    rows = {n: [] for n in points}
    for rank in ranks:
        previous = dict.fromkeys(columns, 0)
        for n in points:
            path = folder / f"{side}-{rank}-{n}.json"
            require(path.is_file() and not path.is_symlink(), "Invalid ZIP receipt")
            row = graph.read(path)
            require(
                isinstance(row, dict)
                and row.keys() == columns | {"rank", "count"}
                and all(type(v) is int and v >= 0 for v in row.values())
                and (row["rank"], row["count"]) == (rank, n)
                and (side == "candidate" or not any(row[k] for k in zip_replay.FIELDS)),
                "Invalid ZIP worker counter",
            )
            delta = {k: row[k] - previous[k] for k in columns}
            require(
                min(delta.values()) >= 0
                and delta["cpu_ns"] > 0
                and delta["elapsed_ns"] > 0
                and delta["native_ns"] + delta["fallback_ns"] <= delta["elapsed_ns"],
                "Inconsistent ZIP worker timing or counters",
            )
            for arm in ("native", "fallback"):
                if not delta[f"{arm}_members"]:
                    require(
                        not any(
                            delta[k] for k in zip_replay.FIELDS if k.startswith(arm)
                        ),
                        "ZIP traffic without members",
                    )
            # The 221–244 window is contained in both longer audited windows.
            if side == "candidate" and n == 44:
                require(
                    all(
                        delta[k] > 0
                        for k in zip_replay.FIELDS
                        if k.startswith("native")
                    ),
                    "Missing native ZIP dispatch on a rank",
                )
            rows[n].append(row)
            previous = row
    windows = {}
    for lo, hi in ((0, 200), (20, 44), (20, 200)):
        key = f"{201 + lo}_{200 + hi}"
        deltas = [
            {k: rows[hi][r][k] - (rows[lo][r][k] if lo else 0) for k in columns}
            for r in ranks
        ]
        totals = {k: sum(row[k] for row in deltas) for k in sorted(columns)}
        observed = {k: totals[k] for k in VOLUME}
        want = expected[key] if side == "candidate" else dict.fromkeys(VOLUME, 0)
        require(observed == want, "ZIP traffic differs from the audited CPU window")
        if proof16 is not None:
            volumes = [{k: row[k] for k in VOLUME} for row in deltas]
            require(
                volumes == proof16["stream"][key][side]["volume_by_rank"],
                "ZIP rank volumes differ from the audited CPU window",
            )
            windows[key] = {
                side: dict(
                    volume_by_rank=volumes,
                    elapsed_s_by_rank=[d["elapsed_ns"] / 1e9 for d in deltas],
                    cpu_s_by_rank=[d["cpu_ns"] / 1e9 for d in deltas],
                    total=totals,
                )
            }
    if proof16 is not None:
        return windows


def check_attempt(run, attempt, key):
    """Stop the dependency chain on missing decoder dispatch or telemetry."""
    from scripts.openbind.profiling import compare_runs, suite

    root = attempt.parent.parent
    side = attempt.parent.name
    plan = graph.read(root / "plan.json")
    scaled = (
        attempt.parent / "src/scripts/openbind/profiling/zip16_stage.py"
    ).is_file()
    if scaled:
        from scripts.openbind.profiling import zip16_stage

        proof16 = zip16_stage.stage(root, plan)
        mode = zip16_stage.profile()
    else:
        mode = validate_plan(plan)
    world = 16 if scaled else 8
    # The launcher writes the verified marker only after this check succeeds.
    job = (attempt / "id").read_text().strip()
    require(
        side in SIDES
        and [side, key, "off"] in plan["jobs"]
        and job.isdecimal()
        and run == attempt.parent / "runs" / f"compare-cueq-384-{job}"
        and Path((attempt / "run").read_text().strip()) == run
        and (attempt / "config").read_text().split()
        == ["cueq", "384", "off", "232", "238", "400", "0"]
        and (run / "runtime-8399.sha256").is_file()
        and Path((attempt.parent / "plan" / key).read_text().splitlines()[-1])
        == attempt,
        "Unexpected worker attempt",
    )
    calls = graph.read(run / "dispatch.json")
    dispatch = {
        graph.GRAPH: 20,
        graph.CLIP: 1,
        "_cueq_triangle_attn": 376,
        "_cueq_triangle_mult": 328,
    }
    require(
        all(type(calls.get(k)) is int and calls[k] == v for k, v in dispatch.items()),
        "Unexpected first-batch dispatch",
    )
    suite.check_prefetch(
        (attempt / "job.log").read_text(errors="replace"), mode.depth, world
    )
    if scaled:
        zip16_stage.workers(attempt, side, proof16)
    else:
        expected = check_helpers(attempt.parent / "src", mode.experiment)
        check_stream(attempt / "zip-stream", side, expected)
        rss(attempt, side)
    audit, _ = graph.audit(attempt, run, compare_runs.load_run(run), world=world)
    if scaled:
        require(audit == "audit-8431", "Wrong 16-rank schedule")
    hardware(root, plan, f"{side}-{key}", run, world=world)


def validate(root, plan):
    """Check all six GPU runs and reconcile decoder traffic with the CPU replay."""
    mode = validate_plan(plan)
    root = Path(root)
    pairs = graph.validate_pairs(root, plan, dict.fromkeys(SIDES, mode.depth))
    expected = check_helpers(root / "baseline/src", mode.experiment)
    require(
        check_helpers(root / "candidate/src", mode.experiment) == expected,
        "ZIP helpers differ",
    )
    ledger = (root / "submission/ids").read_text().splitlines()
    attempts, hardware_by_run = {}, {}
    for line in ledger[:-1]:
        side, key, job = line.split()
        attempts[side, key], run = graph.receipt(root, side, key, job)
        hardware_by_run[side, key] = hardware(root, plan, f"{side}-{key}", run)
    for index, pair in enumerate(pairs, 1):
        dirs = {side: attempts[side, f"clean-{index}"] for side in SIDES}
        windows = zip_replay.summarize(
            dirs["baseline"] / "zip-stream",
            200,
            candidate_folder=dirs["candidate"] / "zip-stream",
        )
        require(
            counts(windows) == expected,
            "Decoder member or byte counts differ from replay",
        )
        pair["worker_peak_kib"] = {s: rss(path, s) for s, path in dirs.items()}
        pair["hardware"] = {s: hardware_by_run[s, f"clean-{index}"] for s in SIDES}
        pair["stream"] = windows
    return pairs


if __name__ == "__main__":
    check_attempt(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
