"""Check a 16-rank CPU replay receipt and report only measured CPU costs.

Run zip16_proof.py FILE --job ID --manifest SHA256 using the independent
submission and staging records. Without those pins validation checks internal
consistency only. Worker times are sums across concurrent logical ranks.
"""

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import hopper_checks as checks
    from scripts.openbind.profiling import rerun, zip_compare
    from scripts.openbind.profiling.graph_depth import digest, require
else:
    import hopper_checks as checks
    import rerun
    import zip_compare
    from graph_depth import digest, require


RANKS = 16
UPDATES = 200
WINDOWS = ("221_244", "221_400", "201_400")  # nested, smallest first
SIDES = zip_compare.SIDES
LIMITS = zip_compare.WIDE_LIMITS
VOLUME = zip_compare.VOLUME


def seconds(value):
    # Per-rank nanoseconds must fit the exact integer range of a JSON double.
    return type(value) in (float, int) and 0 < value < 2**53 / 1e9


def schema():
    clocks = [seconds] * RANKS
    arm = dict(
        depth=12,
        tensors=checks.count,
        max_rank_rss_kib=checks.count,
        max_worker_rss_kib=checks.count,
        min_sampled_node_shm_free_bytes=checks.count,
        elapsed_s_by_rank=clocks,
        worker_cpu_s_by_rank=clocks,
        median_next_s=seconds,
        p95_next_s=seconds,
        p99_next_s=seconds,
    )
    pair = {}
    for side in SIDES:
        active = checks.count if side == "candidate" else 0
        traffic = {k: active if k.startswith("native_") else 0 for k in VOLUME}
        pair[side] = dict(
            total=dict(
                elapsed_ns=checks.count,
                cpu_ns=checks.count,
                native_ns=active,
                fallback_ns=0,
                **traffic,
            ),
            elapsed_s_by_rank=clocks,
            cpu_s_by_rank=clocks,
            volume_by_rank=[traffic] * RANKS,
        )
    return dict(
        job=checks.count,
        manifest_sha256=digest,
        loader_sha256=rerun.READER_LOADERS[12],
        reader_sha256=rerun.READER_SHA256,
        crop=384,
        train_seed=42,
        turbo_runtime=8399,
        parent_job=8433,
        audit_job=8431,
        workers_per_rank=1,
        nodes=1,
        cpus_per_task=4,
        ranks=RANKS,
        updates=UPDATES,
        audited_batches_per_arm=RANKS * UPDATES,
        matched_batches=RANKS * UPDATES,
        different_batches=0,
        limits_mib=LIMITS,
        baseline=arm,
        candidate=arm,
        stream=dict.fromkeys(WINDOWS, pair),
    )


def check_windows(data, side):
    """Reconstruct disjoint worker intervals 221–244, 245–400 and 201–220."""
    previous = None
    for window in WINDOWS:
        row = data["stream"][window][side]
        total = row["total"]
        for clock in ("cpu", "elapsed"):
            key = clock + "_s_by_rank"
            times = row[key]
            ns = [round(t * 1e9) for t in times]
            require(
                sum(ns) == total[clock + "_ns"]
                and all(
                    ns[i] / 1e9 == t and (not previous or previous[key][i] < t)
                    for i, t in enumerate(times)
                ),
                "Inconsistent rank clocks",
            )
        ranks = row["volume_by_rank"]
        require(
            all(sum(r[k] for r in ranks) == total[k] for k in VOLUME),
            "Inconsistent rank volumes",
        )
        for i, volume in enumerate(ranks):
            before = previous["volume_by_rank"][i] if previous else {}
            members = volume["native_members"] - before.get("native_members", 0)
            for field, limit in (("input", "compressed"), ("output", "output")):
                key = f"native_{field}_bytes"
                delta = volume[key] - before.get(key, 0)
                require(
                    0 <= members <= delta <= members * LIMITS[limit] * 2**20,
                    "Invalid per-worker ZIP traffic",
                )
        old = previous["total"] if previous else {}
        duration = total["native_ns"] - old.get("native_ns", 0)
        require(
            0 <= duration <= total["elapsed_ns"] - old.get("elapsed_ns", 0)
            and (duration > 0)
            == (total["native_members"] > old.get("native_members", 0)),
            "Inconsistent decoder time",
        )
        previous = row
    arm = data[side]
    require(
        arm["median_next_s"]
        <= arm["p95_next_s"]
        <= arm["p99_next_s"]
        <= max(arm["elapsed_s_by_rank"])
        and all(
            previous["elapsed_s_by_rank"][i] <= t
            and previous["cpu_s_by_rank"][i] <= arm["worker_cpu_s_by_rank"][i]
            for i, t in enumerate(arm["elapsed_s_by_rank"])
        ),
        "Inconsistent loader timings",
    )


def validate(receipt, *, job=None, manifest=None):
    """Validate parity, provenance and traffic. Return anonymous CPU aggregates."""
    checks.expect(receipt, schema())
    require(
        (job is None or (checks.count(job) and job == receipt["job"]))
        and (manifest is None or manifest == receipt["manifest_sha256"]),
        "Wrong CPU replay provenance",
    )
    tensors = receipt["baseline"]["tensors"]
    require(
        tensors == receipt["candidate"]["tensors"] >= RANKS * UPDATES,
        "Mismatched tensor counts",
    )
    loader = {}
    for side in SIDES:
        check_windows(receipt, side)
        arm = receipt[side]
        loader[side] = dict(
            rank_elapsed_sum_s=sum(arm["elapsed_s_by_rank"]),
            worker_cpu_sum_s=sum(arm["worker_cpu_s_by_rank"]),
            max_worker_rss_kib=arm["max_worker_rss_kib"],
            min_sampled_node_shm_free_bytes=arm["min_sampled_node_shm_free_bytes"],
        )
    return dict(
        ranks=RANKS,
        updates=UPDATES,
        matched_batches=receipt["matched_batches"],
        different_batches=0,
        tensors_per_arm=tensors,
        cpu_loader=loader,
        worker_windows={
            w: {s: receipt["stream"][w][s]["total"].copy() for s in SIDES}
            for w in WINDOWS
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="CPU replay JSON file or - for stdin")
    parser.add_argument("--job", type=int)
    parser.add_argument("--manifest")
    args = parser.parse_args()
    raw = sys.stdin.read() if args.file == "-" else Path(args.file).read_bytes()
    receipt = json.loads(raw, object_pairs_hook=checks.unique)
    summary = validate(receipt, job=args.job, manifest=args.manifest)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
