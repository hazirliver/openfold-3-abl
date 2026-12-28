"""Replay only CPU batch delivery from the two completed depth-12 jobs.

Run preflight once, sync and receive in separate eight-task steps, then
compare once, passing the same private scratch directory to each mode.
Each task sees one H100 for the PyTorch result-thread protocol. No trainer,
model, process group or device transfer of a batch is involved.
"""

import hashlib
import json
import os
import random
import resource
import shutil
import sys
from contextlib import ExitStack, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import graph_depth as graph
from scripts.openbind.profiling import queue_thread, zip_receive, zip_replay

require = graph.require
JOBS = {"sync": 9360, "receive": 9361}
SIDES = {"sync": "baseline", "receive": "candidate"}  # parity file names only
TOOLS = Path(__file__).resolve().parent
HELPERS = {
    "audit_loader.py": (
        "6295f30b236e7e8a15eaff0bddd339802f2ba3769cd1ce4e0885fffbbff8341d"
    ),
    "prefetch_parity.py": (
        "5c9af8cea058391f7153e2d3743a7ada952aaba9de0256eebbc957dda020a851"
    ),
}


def write(path, row):
    with path.open("x") as f:
        json.dump(row, f, allow_nan=False)


def sha(path):
    require(path.is_file() and not path.is_symlink(), "Missing regular source")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths(stage, rank):
    name = f"rank-{rank:05d}"
    return (
        stage / "audit-8047" / f"{name}.jsonl",
        stage / "runs/parent-cueq-384-8051/replay/epoch-00001" / f"{name}.pt",
    )


def environment(scratch):
    env = os.environ
    stage, root = Path(env["STAGE"]), Path(env["PAIR_ROOT"])
    src = root / "candidate/src"
    tools = src / "scripts/openbind/profiling"
    require(
        stage.is_absolute()
        and root.is_absolute()
        and root.parent == stage / "profiling"
        and scratch.is_dir()
        and not scratch.is_relative_to(root.resolve())
        and env["AUDIT_384"] == "audit-8047"
        and env["PARENT"] == "parent-cueq-384-8051"
        and env["RUNTIME"] == "8399"
        and env["OF3_TRAIN_SEED"] == env["PYTHONHASHSEED"] == "42"
        and env.get("OF3_AUDIT_RANKS", "8") == "8"
        and all(sha(TOOLS / name) == value for name, value in HELPERS.items())
        and all(
            Path(m.__file__).resolve().parent == tools.resolve()
            for m in (zip_receive, queue_thread, graph, zip_replay)
        )
        and sha(tools / "queue_thread.py") == zip_receive.rerun.ZIP_RECEIVER_SHA256
        and sha(tools / "zip_replay.py")
        == zip_receive.zip_compare.WIDE_HELPERS[
            "scripts/openbind/profiling/zip_replay.py"
        ],
        "Unverified replay environment",
    )
    return stage, root


def archived(stage, root):
    """Recheck source manifests, both verified jobs and their ordered audits."""
    from scripts.openbind import check_audit

    saved = zip_receive.extract(root, *JOBS.values())
    require(saved["comparison"]["matched_samples"] == 1600, "Incomplete archived pair")
    ranks, _ = check_audit.load_audit(stage / "audit-8047", 2)
    parent = stage / "runs/parent-cueq-384-8051"
    check_audit.preflight(parent, ranks, 384, 42)
    check_audit.compare(ranks, parent, 0)
    expected = saved["candidate_traffic_per_run"]
    traffic = {}
    for key, (mode, job) in zip(zip_receive.KEYS, JOBS.items(), strict=True):
        attempt, run = graph.receipt(root, "candidate", key, str(job))
        check_audit.compare(ranks, run, 1)
        traffic[mode], _ = zip_receive._workers(attempt, expected)
    require(traffic["sync"] == traffic["receive"], "Archived traffic changed")
    return dict(
        files=[[sha(p) for p in paths(stage, r)] for r in range(8)],
        traffic=traffic,
        expected=expected,
        plan=sha(root / "plan.json"),
        job=int(os.environ["SLURM_JOB_ID"]),
    )


def preflight(stage, root, scratch):
    reference = archived(stage, root)
    for mode in JOBS:
        base = scratch / mode
        base.mkdir()
        (base / "zip-stream").mkdir()
        (base / "zip-rss").mkdir()
    write(scratch / "preflight.json", reference)


def restore(state):
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"], 0)
    alg, keys, pos, cached, value = np.random.get_state()
    require(
        random.getstate() == state["python"]
        and (alg, keys.tolist(), pos, cached, value) == state["numpy"]
        and torch.equal(torch.get_rng_state(), state["cpu"])
        and torch.equal(torch.cuda.get_rng_state(0), state["cuda"]),
        "Main RNG restore failed",
    )


def consume(loader, state, threaded, visit):
    """Match EpochReplay ordering. The loader alone consumes one seed draw."""
    import torch

    generator = loader.generator
    require(
        loader.prefetch_factor == 12
        and loader.batch_size == loader.num_workers == 1
        and loader.in_order is True
        and not loader.persistent_workers
        and not loader.pin_memory
        and not loader.pin_memory_device
        and loader.multiprocessing_context.get_start_method() == "forkserver"
        and generator is not torch.default_generator
        and torch.equal(generator.get_state(), state["loader"]),
        "Unexpected training loader",
    )
    shadow = torch.Generator().set_state(state["loader"])
    seed = torch.empty((), dtype=torch.int64).random_(generator=shadow).item()
    with ExitStack() as stack:
        with (
            queue_thread.startup_guard(),
            queue_thread.install(loader) if threaded else nullcontext() as check,
        ):
            iterator = iter(loader)
            stack.callback(queue_thread._shutdown, iterator)
            require(
                iterator._base_seed == seed
                and iterator._index_sampler is loader.batch_sampler
                and torch.equal(generator.get_state(), shadow.get_state())
                and iterator._pin_memory is threaded,
                "Unexpected iterator startup or worker seed",
            )
        # Restore the global RNGs after construction, before the first fetch.
        restore(state)
        with queue_thread.startup_guard():
            if threaded:

                def receive():
                    return check.fetch(iterator, type(iterator)._next_data)

            with (
                patch.object(iterator, "_next_data", receive)
                if threaded
                else nullcontext()
            ):
                for index in range(200):
                    batch = next(iterator)
                    mask = batch["token_mask"]
                    require(
                        mask.shape == (1, 384) and mask.is_shared(),
                        "Unexpected CPU batch",
                    )
                    tensors = (
                        check.draws[-1]["cpu_unpinned"]
                        if threaded
                        else queue_thread._ordinary_cpu(batch)
                    )
                    visit(index, batch, tensors)
                    del mask, batch
            require(
                iterator._rcvd_idx == iterator._send_idx == 200
                and next(iterator, None) is None
                and (not threaded or not check.thread.is_alive())
                and torch.equal(generator.get_state(), shadow.get_state()),
                "Changed generator state or extra delivery",
            )
    return check.receipt(200) if threaded else None


def run_rank(stage, root, scratch, mode, parity):
    import torch

    rank = int(os.environ["SLURM_PROCID"])
    require(
        0 <= rank < 8
        and os.environ["SLURM_NTASKS"] == "8"
        and str(torch.__version__) == "2.10.0+cu128"
        and torch.cuda.device_count() == 1
        and "H100" in torch.cuda.get_device_name(0),
        "Expected eight independent CPU ranks sharing one visible H100",
    )
    torch.cuda.set_device(0)
    torch.cuda.init()
    import audit_loader

    from openfold3.core.data.framework import data_module

    reference = graph.read(scratch / "preflight.json")
    audit, replay = paths(stage, rank)
    require(
        torch.cuda.current_device() == 0
        and Path(audit_loader.__file__).resolve() == TOOLS / "audit_loader.py"
        and Path(data_module.__file__).resolve()
        == (
            root / "candidate/src/openfold3/core/data/framework/data_module.py"
        ).resolve()
        and reference["job"] == int(os.environ["SLURM_JOB_ID"])
        and reference["plan"] == sha(root / "plan.json")
        and reference["files"][rank] == [sha(audit), sha(replay)],
        "Unexpected rank inputs",
    )
    rows = [json.loads(line) for line in audit.read_bytes().splitlines()]
    state = torch.load(replay, map_location="cpu", weights_only=True)
    require(
        len(rows) == 400
        and state["identity"]
        == dict(
            format=1,
            rank=rank,
            world_size=8,
            epoch=1,
            step=200,
            data_seed=42,
            workers=1,
            batch_size=1,
            epoch_len=1600,
            device="cuda",
        ),
        "Incompatible parent or audit",
    )
    base = scratch / mode
    work = base / f"rank-{rank}"
    work.mkdir()
    loader = audit_loader.build_loader(stage, work, 384, rank)
    loader.generator.set_state(state["loader"])
    loader.sampler.set_epoch(1)
    order = list(loader.sampler)
    require(
        len(order) == len(loader) == 200
        and loader.sampler.rank == rank
        and loader.sampler.num_replicas == 8
        and loader.sampler.seed == 42,
        "Wrong sampler",
    )
    table = loader.sampler.datasets[0].datapoint_cache
    loader.worker_init_fn = partial(
        zip_replay.install,
        original=loader.worker_init_fn,
        folder=base / "zip-stream",
        rss_folder=base / "zip-rss",
        rank=rank,
        side="candidate",
        stop=200,
    )
    draws = []
    free = shutil.disk_usage("/dev/shm").free

    def visit(i, batch, tensors):
        nonlocal free
        dataset, index = order[i]
        row = audit_loader.inspect_batch(batch, table.iloc[index], 384)
        row.update(rank=rank, epoch=1, batch_idx=i, datapoint_index=index)
        require(dataset == 0 and row == rows[200 + i], "CPU draw differs from audit")
        fingerprint = parity.fingerprint(batch)
        require(fingerprint[1] == tensors, "Unverified tensor storage")
        draws.append(fingerprint)
        free = min(free, shutil.disk_usage("/dev/shm").free)

    deliveries = consume(loader, state, mode == "receive", visit)
    write(
        scratch / f"{SIDES[mode]}-{rank}.json",
        dict(
            rank=rank,
            depth=12,
            draws=draws,
            audit=sha(audit),
            deliveries=deliveries,
            generator=hashlib.sha256(
                loader.generator.get_state().numpy().tobytes()
            ).hexdigest(),
            replay=sha(replay),
            main_rng_unchanged=True,
            rank_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            worker_peak_kib=graph.read(base / "zip-rss" / f"candidate-{rank}.json")[
                "peak_kib"
            ],
            min_shm_free_bytes=free,
        ),
    )


def compare(scratch, reference, parity):
    """No per-batch hashes or identifiers leave the private scratch tree."""
    require(
        graph.read(scratch / "preflight.json") == reference, "Changed replay inputs"
    )
    unpinned = 0
    for mode, side in SIDES.items():
        traffic, _ = zip_receive._workers(scratch / mode, reference["expected"])
        require(traffic == reference["traffic"][mode], "ZIP rank/window mismatch")
        for rank in range(8):
            path = scratch / f"{side}-{rank}.json"
            row = graph.read(path)
            require(
                not path.is_symlink()
                and row["main_rng_unchanged"] is True
                and [row["audit"], row["replay"]] == reference["files"][rank]
                and graph.digest(row["generator"])
                and all(
                    graph.digest(h) and type(n) is int and n > 0
                    for h, n in row["draws"]
                ),
                "Invalid fingerprint receipt",
            )
            deliveries = row["deliveries"]
            if mode == "sync":
                require(deliveries is None, "Unexpected background delivery")
            else:
                queue_thread.validate(deliveries, 200)
                counts = [d["cpu_unpinned"] for d in deliveries["draws"]]
                require(counts == [n for _, n in row["draws"]], "Wrong tensor count")
                unpinned += sum(counts)
    with patch.object(parity, "DEPTHS", dict.fromkeys(SIDES.values(), 12)):
        result = parity.compare(scratch)
    require(
        result["matched_batches"] == result["audited_batches_per_arm"] == 1600
        and result["different_batches"] == 0
        and result["baseline"]["tensors"] == result["candidate"]["tensors"] == unpinned,
        "CPU delivery parity failed",
    )
    return dict(
        ranks=8,
        updates=200,
        depth=12,
        crop=384,
        audited_batches_per_arm=1600,
        matched_batches=result["matched_batches"],
        different_batches=result["different_batches"],
        tensors_per_arm=unpinned,
        receiver_deliveries=1600,
        matched_loader_generators=8,
        unchanged_main_rng_per_arm=8,
        matched_worker_windows_per_arm=24,
        traffic_per_arm=reference["expected"]["201_400"],
    )


def main(mode, scratch):
    import prefetch_parity as parity

    require(
        Path(parity.__file__).resolve() == TOOLS / "prefetch_parity.py",
        "Wrong parity helper",
    )
    stage, root = environment(scratch)
    if mode == "preflight":
        preflight(stage, root, scratch)
    elif mode in SIDES:
        run_rank(stage, root, scratch, mode, parity)
    else:
        require(mode == "compare", "Unknown mode")
        result = compare(scratch, archived(stage, root), parity)
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    try:
        main(sys.argv[1], Path(sys.argv[2]).resolve())
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        name = tb.tb_frame.f_code.co_name
        sys.exit(f"Delivery verification failed in {name} at line {tb.tb_lineno}")
