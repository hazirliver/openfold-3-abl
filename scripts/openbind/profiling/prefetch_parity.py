"""CPU-only comparison of the ordered PDB continuation at two prefetch depths.

Run via prefetch_parity.sbatch in an isolated tools directory. Per-batch hashes
stay in ephemeral scratch. Only counts and memory peaks leave the allocation.
"""

import hashlib
import json
import os
import resource
import shutil
import statistics
import sys
import time
from functools import partial
from numbers import Integral
from pathlib import Path

DEPTHS = {"baseline": 2, "candidate": 4}
PACKING = ("pack-perms", "pack-readinto")
RANKS = 8
STEPS = 200
PROFILE_STOP = 44


def require(ok, message):
    if not ok:
        raise ValueError(message)


STREAM_MODES = (
    "zip-prefix",
    "zip-full",
    "zip-wide-prefix",
    "zip-wide-full",
    "zip-wide-12-full",
)


def stream_limits(operation, cost):
    """Authorize exactly one of two budgets in the private CPU snapshot."""
    require(operation in STREAM_MODES, "Unknown replay budget")
    wide = operation.startswith("zip-wide-")
    unit = 1024 * 1024
    actual = dict(
        output=cost.OUTPUT_LIMIT,
        compressed=cost.COMPRESSED_LIMIT,
        disk=cost.ARCHIVE_LIMIT,
        inflated=getattr(cost, "INFLATED_LIMIT", cost.ARCHIVE_LIMIT),
    )
    limits = dict(
        output=768 if wide else 256,
        compressed=64,
        disk=512,
        inflated=1280 if wide else 512,
    )
    require(
        unit == cost.MIB
        and cost.MAX_ENTRIES == 8
        and actual == {k: v * unit for k, v in limits.items()},
        "Unexpected archive budget",
    )
    return limits


def select_depth(pair):
    plan = json.loads((pair / "plan.json").read_bytes())
    if plan.get("experiment") in (*PACKING, "msa-readinto"):
        depth = plan.get("shared_prefetch")
        require(
            plan.get("case") == "suite"
            and (depth == 8 or (depth == 12 and plan["experiment"] == "msa-readinto"))
            and not plan.get("shared_readinto")
            and plan.get("turbo_runtime") == 8399
            and int(os.getenv("RUNTIME", "8399")) == plan["turbo_runtime"]
            and "reference_prefetch" not in plan,
            "Expected shared depth 8 or an isolated reader comparison at depth 12",
        )
        return depth
    experiments = {
        "prefetch-4": 4,
        "prefetch-8": 8,
        "prefetch-12": 12,
        "msa-parallel": 2,
    }
    require(
        plan.get("case") == "S01" and plan.get("experiment") in experiments,
        "Expected an S01 input snapshot",
    )
    depth = experiments[plan["experiment"]]
    ref = plan.get("reference_prefetch", 2)
    require(
        ref == 2 or (ref, depth) in ((4, 8), (8, 12)),
        "Unexpected reference depth",
    )
    return depth


def permutation_receipt(batch):
    """Check per-conformer key order, including for inputs with no permutations."""
    maps = batch.get("ref_space_uid_to_perm", [])
    keys = [list(d) for d in maps]
    values = [t for d in maps for t in d.values()]
    storages = {t.untyped_storage().data_ptr() for t in values}
    return (
        hashlib.sha256(json.dumps(keys, allow_nan=False).encode()).hexdigest(),
        len(values),
        len(storages),
    )


def fingerprint(batch):
    """Hash logical CPU tensor contents, dtype, shape, names and nesting."""
    import torch

    digest = hashlib.sha256()
    count = 0

    def tag(*fields):
        digest.update(json.dumps(fields, allow_nan=False).encode() + b"\n")

    def visit(value):
        nonlocal count
        if torch.is_tensor(value):
            require(value.device.type == "cpu", "Non-CPU tensor")
            # Byte view supports scalar, empty, and BF16 tensors without downcasts.
            raw = value.detach().contiguous().reshape(-1).view(torch.uint8)
            tag("tensor", str(value.dtype), list(value.shape), raw.numel())
            digest.update(memoryview(raw.numpy()))
            count += 1
        elif isinstance(value, dict):
            tag("dict", len(value))
            for key in sorted(value, key=lambda k: (type(k).__name__, str(k))):
                visit(key)
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            tag(type(value).__name__, len(value))
            for child in value:
                visit(child)
        elif isinstance(value, Integral):
            tag(type(value).__name__, int(value))
        elif value is None or isinstance(value, (str, float)):
            tag(type(value).__name__, value)
        else:
            raise ValueError("Unsupported batch field")

    visit(batch)
    require(count > 0, "No tensors in batch")
    return digest.hexdigest(), count


def worker_stats(iterator):
    # The forkserver owns worker processes. RUSAGE_CHILDREN would miss them.
    try:
        (worker,) = iterator._workers
        root = Path(f"/proc/{worker.pid}")
        # After the final ')' the first field is state (field 3).
        fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
        cpu = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        for line in (root / "status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]), cpu
    except (AttributeError, OSError, ValueError, IndexError):
        pass
    return 0, 0


def profiler(key):
    if key == "archive":
        import archive_cost

        return archive_cost
    require(key == "worker", "Unknown worker diagnostic")
    import worker_cost

    return worker_cost


def run_rank(side, scratch, *, profile=None, stream=False):
    import torch
    from audit_loader import build_loader, inspect_batch

    from openfold3.core.data.framework import data_module

    stage = Path(os.environ["STAGE"])
    rank = int(os.environ["SLURM_PROCID"])
    require(0 <= rank < RANKS and int(os.environ["SLURM_NTASKS"]) == RANKS, "Bad rank")
    # Both stream arms start from the same bounded reader. Only the worker
    # initializer of the experimental arm can opt into native decoding.
    src = Path(os.environ["PAIR_ROOT"]) / ("candidate" if stream else side) / "src"
    require(
        Path(data_module.__file__).resolve().is_relative_to(src.resolve()),
        "Wrong module",
    )
    expected = (stage / os.environ["AUDIT_384"] / f"rank-{rank:05d}.jsonl").read_bytes()
    rows = [json.loads(line) for line in expected.splitlines()]
    require(len(rows) == 2 * STEPS, "Missing audit rows")
    parent = stage / "runs" / os.environ["PARENT"]
    replay = parent / "replay/epoch-00001" / f"rank-{rank:05d}.pt"
    state = torch.load(replay, map_location="cpu", weights_only=True)
    identity = dict(
        format=1,
        rank=rank,
        world_size=RANKS,
        epoch=1,
        step=200,
        data_seed=42,
        workers=1,
        batch_size=1,
        epoch_len=RANKS * STEPS,
        device="cuda",
    )
    require(state["identity"] == identity, "Incompatible replay identity")
    work = scratch / f"{side}-{rank}"
    work.mkdir()
    loader = build_loader(stage, work, 384, rank)
    require(
        loader.prefetch_factor == DEPTHS[side]
        and loader.num_workers == 1
        and not loader.persistent_workers
        and getattr(loader, "in_order", True),
        "Unexpected effective loader settings",
    )
    loader.generator.set_state(state["loader"])
    loader.sampler.set_epoch(1)
    order = list(loader.sampler)
    require(len(order) == STEPS, "Incomplete sampler")
    table = loader.sampler.datasets[0].datapoint_cache
    if stream:
        import zip_replay

        require(profile in (None, "prefix"), "Unexpected stream instrumentation")
        loader.worker_init_fn = partial(
            zip_replay.install,
            original=loader.worker_init_fn,
            folder=scratch / "stream",
            side=side,
            rank=rank,
            stop=PROFILE_STOP if profile else STEPS,
        )
    if profile in ("worker", "archive"):
        # Start the profiler in the forkserver child, after the normal worker
        # seed initializer. The unchanged sampler still draws the full epoch.
        loader.worker_init_fn = partial(
            profiler(profile).install,
            original=loader.worker_init_fn,
            folder=scratch / "cost",
            rank=rank,
        )
    if profile:
        order = order[:PROFILE_STOP]
    started = time.perf_counter()
    iterator = iter(loader)
    digests = []
    permutations = []
    packing = (
        json.loads((src.parents[1] / "plan.json").read_bytes()).get("experiment")
        in PACKING
    )
    peak = cpu = 0
    waits = []
    shm_free = shutil.disk_usage("/dev/shm").free
    for i, (dataset, index) in enumerate(order):
        request = time.perf_counter()
        batch = next(iterator)
        waits.append(time.perf_counter() - request)
        record = inspect_batch(batch, table.iloc[index], 384)
        record.update(rank=rank, epoch=1, batch_idx=i, datapoint_index=index)
        require(dataset == 0 and record == rows[STEPS + i], "Audit mismatch")
        if profile == "worker":
            del batch
            continue
        digests.append(fingerprint(batch))
        if packing:
            permutations.append(permutation_receipt(batch))
        rss, worker_cpu = worker_stats(iterator)
        peak, cpu = max(peak, rss), max(cpu, worker_cpu)
        shm_free = min(shm_free, shutil.disk_usage("/dev/shm").free)
        del batch
    elapsed = time.perf_counter() - started
    if profile:
        # Compare only the requested prefix. Prefetch can run beyond it.
        del iterator
        if side == "candidate":
            (scratch / f"prefix-{rank}").write_text(str(len(order)))
        if profile == "worker":
            return
    else:
        require(next(iterator, None) is None, "Extra batch")
        elapsed = time.perf_counter() - started
    receipt = dict(
        rank=rank,
        depth=loader.prefetch_factor,
        elapsed_s=elapsed,
        waits_s=waits,
        worker_cpu_s=cpu,
        draws=digests,
        audit=hashlib.sha256(expected).hexdigest(),
        generator=hashlib.sha256(
            loader.generator.get_state().numpy().tobytes()
        ).hexdigest(),
        rank_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        worker_peak_kib=peak or None,
        min_shm_free_bytes=shm_free,
    )
    if packing:
        receipt["permutations"] = permutations
    with (scratch / f"{side}-{rank}.json").open("x") as f:
        json.dump(receipt, f, allow_nan=False)


def compare(scratch, packing=False, *, prefix=False):
    matches = 0
    if prefix:
        require(
            not packing and DEPTHS == {"baseline": 8, "candidate": 8},
            "Expected two depth-8 archive prefixes",
        )
    steps = PROFILE_STOP if prefix else STEPS
    total = RANKS * steps
    sides = {}
    for side, depth in DEPTHS.items():
        ranks = []
        for rank in range(RANKS):
            row = json.loads((scratch / f"{side}-{rank}.json").read_bytes())
            require(
                row["rank"] == rank
                and row["depth"] == depth
                and len(row["draws"]) == steps,
                "Missing or swapped rank",
            )
            require(
                all(len(h) == 64 and n > 0 for h, n in row["draws"]),
                "Invalid tensor receipt",
            )
            ranks.append(row)
        sides[side] = ranks
    for a, b in zip(sides["baseline"], sides["candidate"], strict=True):
        require(
            a["audit"] == b["audit"] and a["generator"] == b["generator"],
            "Audit or generator state changed",
        )
        matches += sum(x == y for x, y in zip(a["draws"], b["draws"], strict=True))
        if packing:
            require(
                len(a["permutations"]) == len(b["permutations"]) == STEPS
                and all(
                    x[:2] == y[:2] and 0 <= y[2] <= x[2] <= x[1]
                    for x, y in zip(a["permutations"], b["permutations"], strict=True)
                ),
                "Permutation keys or tensor counts changed, or more storages used",
            )
    result = dict(
        ranks=RANKS,
        updates=steps,
        audited_batches_per_arm=total,
        matched_batches=matches,
        different_batches=total - matches,
    )
    for side, ranks in sides.items():
        peaks = [r["worker_peak_kib"] for r in ranks]
        result[side] = dict(
            depth=DEPTHS[side],
            tensors=sum(n for r in ranks for _, n in r["draws"]),
            max_rank_rss_kib=max(r["rank_peak_kib"] for r in ranks),
            max_worker_rss_kib=max(peaks) if all(peaks) else None,
            min_sampled_node_shm_free_bytes=min(r["min_shm_free_bytes"] for r in ranks),
        )
        if "elapsed_s" in ranks[0]:
            waits = [t for r in ranks for t in r["waits_s"][1:]]
            require(len(waits) == (steps - 1) * RANKS, "Missing delivery timings")
            result[side].update(
                elapsed_s_by_rank=[r["elapsed_s"] for r in ranks],
                worker_cpu_s_by_rank=[r["worker_cpu_s"] for r in ranks],
                median_next_s=statistics.median(waits),
                p95_next_s=statistics.quantiles(waits, n=20, method="inclusive")[-1],
                p99_next_s=statistics.quantiles(waits, n=100, method="inclusive")[-1],
            )
        if packing:
            maps = [m for r in ranks for m in r["permutations"]]
            result[side].update(
                permutation_tensors=sum(m[1] for m in maps),
                permutation_storages=sum(m[2] for m in maps),
                multi_tensor_batches=sum(m[1] > 1 for m in maps),
                multi_storage_batches=sum(m[2] > 1 for m in maps),
            )
    if packing:
        require(
            result["candidate"]["permutation_storages"]
            < result["baseline"]["permutation_storages"],
            "No packed batches observed",
        )
    return result


def check_profile_plan(plan, operation=None):
    depth = 12 if operation == "zip-wide-12-full" else 8
    require(
        plan["experiment"] == "msa-readinto" and plan.get("shared_prefetch") == depth,
        f"Expected depth-{depth} bounded reader",
    )


def profile_summary(folder, profile="worker"):
    require(
        all(
            (folder / f"prefix-{rank}").read_text() == str(PROFILE_STOP)
            for rank in range(RANKS)
        ),
        "Incomplete audited prefix",
    )
    result = dict(
        ranks=RANKS,
        depth=8,
        first=221,
        last=244,
        audited_batches=RANKS * PROFILE_STOP,
        profile=profiler(profile).summarize(folder / "cost"),
    )
    if profile == "archive":
        result["prefix_parity"] = compare(folder, prefix=True)
        require(
            result["prefix_parity"]["different_batches"] == 0,
            "Archive prefix fingerprints changed",
        )
    return result


if __name__ == "__main__":
    pair = Path(os.environ["PAIR_ROOT"])
    DEPTHS["candidate"] = select_depth(pair)
    plan = json.loads((pair / "plan.json").read_bytes())
    DEPTHS["baseline"] = plan.get("shared_prefetch", plan.get("reference_prefetch", 2))
    operation = sys.argv[1]
    directory = Path(sys.argv[2])
    if operation in STREAM_MODES:
        import archive_cost
        import zip_replay

        limits = stream_limits(operation, archive_cost)

        check_profile_plan(plan, operation)
        side = sys.argv[3]
        prefix = operation.endswith("-prefix")
        if side == "compare":
            summary = compare(directory, prefix=prefix)
            summary["limits_mib"] = limits
            summary["stream"] = zip_replay.summarize(
                directory / "stream", PROFILE_STOP if prefix else STEPS
            )
            print(json.dumps(summary, allow_nan=False))
            if summary["different_batches"]:
                sys.exit(1)
        else:
            require(side in DEPTHS, "Unknown CPU stream arm")
            run_rank(side, directory, profile="prefix" if prefix else None, stream=True)
    elif operation in (
        "worker-cost",
        "worker-summary",
        "archive-cost",
        "archive-reference",
        "archive-summary",
    ):
        check_profile_plan(plan)
        profile, action = operation.split("-")
        if action == "reference":
            run_rank("baseline", directory, profile=action)
        elif action == "cost":
            run_rank("candidate", directory, profile=profile)
        else:
            print(json.dumps(profile_summary(directory, profile), allow_nan=False))
    elif operation == "compare":
        summary = compare(directory, packing=plan["experiment"] in PACKING)
        print(json.dumps(summary, indent=2, allow_nan=False))
        if summary["different_batches"]:
            sys.exit(1)
    elif operation in DEPTHS:
        run_rank(operation, directory)
    else:
        raise ValueError("Unexpected operation")
