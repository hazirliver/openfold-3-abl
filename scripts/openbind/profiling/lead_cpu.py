"""Paced, CPU-only replay of the bounded reader. No trainer or CUDA receiver.

Each rank starts its clock when its first worker result is unpickled. Each
following target is the preceding target plus the FULL 9516 step duration,
including historical waits. A miss never pushes the next target back.
The two schedules are open loop, without cross-rank barriers. A missed target
is not an estimate of lost training time. Each result row stores nanoseconds
[reference duration, ready - target, request - target, received - request].
No absolute times, batch contents or individual fingerprints leave scratch.

Validate an export with lead_cpu.py FILE --job JOB --manifest SHA256.
For the separate --overlap comparison keep both wide readers at depth 12.
Only the second reader can decompress bytes during independent serial work.
"""

import argparse
import hashlib
import json
import os
import re
import resource
import sys
import threading
from functools import partial
from pathlib import Path
from queue import Empty, Queue
from time import perf_counter_ns, sleep

HERE = Path(__file__).resolve().parent
TRACE = "zip16-bounded-receive-lead.json"
SCHEDULE = "88bf2927547a37cd331cf7e9ea2b644c073033d07873bc12a9f419601af29efa"
READER = "0c10d003debbbba6133b6b265cb119961cd94563b925a6bd37acd9bb41ef6798"
LOADER = "2586dec24194718e6a51efa42bff5d00a7dd680873e930cfa43bc7f4b17ababc"
DEPTHS = {"baseline": 12, "candidate": 16}
WIDE_DEPTHS = {"baseline": 12, "candidate": 12}
TENSORS = 1_220_264  # Bounded side of the 9372 rank-16 CPU audit.
META = dict(
    ranks=16,
    updates=200,
    parent_job=8433,
    audit_job=8431,
    turbo_runtime=8399,
    train_seed=42,
    crop=384,
    reference_job=9516,
    nodes=1,
    cpus_per_task=4,
    workers_per_rank=1,
    loader_sha256=LOADER,
    reader_sha256=READER,
    schedule_sha256=SCHEDULE,
    audited_batches_per_arm=3200,
    matched_batches=3200,
    different_batches=0,
    matched_generators=16,
    tensors_per_arm=TENSORS,
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule():
    path = HERE / TRACE
    if not path.exists():
        path = HERE.parents[2] / "docs/research/profiling/hopper-20261225" / TRACE
    require(sha(path) == SCHEDULE, "Wrong pacing reference")
    return json.loads(path.read_bytes())["ranks"]


class Pace:
    """Drain only worker IPC on a thread. Normal next() still controls refill."""

    def __init__(self, spans, *, worker=None):
        self.spans = spans
        self.worker = worker
        self.rows = []
        self.stop = threading.Event()
        self.thread = self.iterator = None
        self.peak_fds = self.target = 0

    def _pump(self, source, results):
        try:
            for ordinal in range(len(self.spans)):
                while not self.stop.is_set():
                    try:
                        index, batch = source.get(timeout=0.5)
                        ready = perf_counter_ns()
                        break
                    except Empty:
                        continue
                else:
                    return
                require(index == ordinal and type(batch) is dict, "Wrong worker result")
                results.put_nowait((index, (ready, batch)))
                del batch
        except Exception as exc:
            # Wake a blocked consumer on IPC/worker failure.
            results.put_nowait((ordinal, exc))

    def start(self, loader, depth):
        require(
            self.iterator is None
            and loader.prefetch_factor == 12
            and depth in DEPTHS.values()
            and loader.num_workers == loader.batch_size == 1
            and loader.in_order
            and not loader.persistent_workers
            and loader.multiprocessing_context.get_start_method() == "forkserver"
            and not loader.pin_memory
            and len(loader) == len(self.spans),
            "Unexpected loader",
        )
        if self.worker is not None:
            require(
                depth == 12 and callable(loader.worker_init_fn), "Unexpected worker"
            )
            loader.worker_init_fn = partial(self.worker, original=loader.worker_init_fn)
        loader.prefetch_factor = depth
        self.started = perf_counter_ns()
        it = self.iterator = iter(loader)
        require(
            it._data_queue is it._worker_result_queue
            and not it._pin_memory
            and it._prefetch_factor == depth
            and it._rcvd_idx == 0
            and it._send_idx == depth,
            "Wrong initial queue",
        )
        it._data_queue = Queue(maxsize=depth + 1)
        self.thread = threading.Thread(
            target=self._pump,
            args=(it._worker_result_queue, it._data_queue),
            daemon=True,
        )
        self.thread.start()
        return it

    def fetch(self, i):
        require(i == len(self.rows), "Wrong request order")
        request = perf_counter_ns()
        while request < self.target:
            sleep((self.target - request) / 1e9)
            request = perf_counter_ns()
        result = next(self.iterator)
        received = perf_counter_ns()
        if isinstance(result, Exception):
            raise result
        ready, batch = result
        require(self.iterator._rcvd_idx == i + 1 and ready <= received, "Wrong receipt")
        if not i:
            self.startup = ready - self.started
            self.target = request = ready
        self.rows.append(
            [
                self.spans[i],
                ready - self.target,
                request - self.target,
                received - request,
            ]
        )
        self.target += self.spans[i]
        self.peak_fds = max(self.peak_fds, len(os.listdir("/proc/self/fd")))
        return batch

    def receipt(self):
        self.thread.join(timeout=2)
        require(
            len(self.rows) == self.iterator._send_idx == len(self.spans)
            and not self.thread.is_alive()
            and self.iterator._data_queue.empty(),
            "Incomplete handoff",
        )
        return dict(
            startup_ns=self.startup,
            rows=self.rows,
            max_fds=self.peak_fds,
            fd_limit=resource.getrlimit(resource.RLIMIT_NOFILE)[0],
        )

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=3)
        if self.iterator is not None:
            self.iterator._shutdown_workers()
        require(
            not self.thread or not self.thread.is_alive(), "IPC thread still running"
        )


def window(ranks, ref, first, stop):
    rows = [(rank, i) for rank in range(16) for i in range(first, stop)]
    late = [(r, i) for r, i in rows if ranks[r][i][1] > 0]
    return dict(
        draws=len(rows),
        late=len(late),
        late_steps=len({i for _, i in late}),
        historical_hits=sum(ref[r][i][1] > 0 for r, i in late),
        late_ns=sum(ranks[r][i][1] for r, i in late),
        max_late_ns=max([0] + [ranks[r][i][1] for r, i in late]),
        wait_ns=sum(ranks[r][i][-1] for r, i in rows),
        max_request_slip_ns=max(ranks[r][i][2] for r, i in rows),
        # Outstanding lag can cover multiple deadlines. Avoid summing it
        # repeatedly by counting only time blocked inside a real fetch.
        sum_step_max_wait_ns=sum(
            max(rank[i][-1] for rank in ranks) for i in range(first, stop)
        ),
    )


def validate(row, *, job, manifest, overlap=False):
    depths = WIDE_DEPTHS if overlap else DEPTHS
    keys = {*META, "job", "manifest_sha256", *depths}
    if overlap:
        keys.add("overlap")
    require(
        type(overlap) is bool
        and type(job) is int
        and job > 0
        and re.fullmatch("[0-9a-f]{64}", manifest)
        and set(row) == keys,
        "Bad replay header",
    )
    for key, value in dict(META, job=job, manifest_sha256=manifest).items():
        require(
            type(row[key]) is type(value) and row[key] == value, "Wrong replay proof"
        )
    ref = schedule()
    summary = {}
    for side, depth in depths.items():
        arm = row[side]
        require(
            set(arm)
            == {
                "depth",
                "startup_ns",
                "max_fds",
                "fd_limit",
                "max_rank_rss_kib",
                "max_worker_rss_kib",
                "min_sampled_node_shm_free_bytes",
                "ranks",
            }
            and all(
                type(v) is int and v > 0
                for k, v in arm.items()
                if k not in ("ranks", "startup_ns")
            )
            and arm["depth"] == depth
            and arm["max_fds"] < arm["fd_limit"] >= 65536
            and type(arm["startup_ns"]) is list
            and len(arm["startup_ns"]) == 16
            and all(type(x) is int and 0 < x < 3600 * 10**9 for x in arm["startup_ns"])
            and type(arm["ranks"]) is list
            and len(arm["ranks"]) == 16,
            "Bad CPU resources",
        )
        ranks = arm["ranks"]
        for rank, rows in enumerate(ranks):
            require(type(rows) is list and len(rows) == 200, "Incomplete pacing")
            target = prior = received = 0
            slots = []
            for i, record in enumerate(rows):
                require(
                    type(record) is list
                    and len(record) == 4
                    and all(type(x) is int and abs(x) < 3600 * 10**9 for x in record),
                    "Bad offset",
                )
                span, lag, slip, wait = record
                ready, request = target + lag, target + slip
                require(
                    span == ref[rank][i][0]
                    and (i or lag == slip == 0)
                    and ready >= prior
                    and request >= received
                    and slip >= 0
                    and wait >= 0
                    and ready <= request + wait
                    and (i < depth or ready >= slots[i - depth]),
                    "Order or deadline mismatch",
                )
                slots.append(max(ready, request))
                prior, received = ready, request + wait
                target += span
        summary[side] = {
            k: v for k, v in arm.items() if k not in ("startup_ns", "ranks")
        }
        summary[side].update(
            max_startup_ns=max(arm["startup_ns"]),
            warmup=window(ranks, ref, 0, 20),
            timed=window(ranks, ref, 20, 200),
        )
    if overlap:
        if __package__:
            from scripts.openbind.profiling import zip_overlap_worker
        else:
            import zip_overlap_worker

        summary["overlap"] = zip_overlap_worker.validate(row["overlap"])
    return summary


def compare(parity, scratch, job, manifest, *, overlap=False):
    result = parity.compare(scratch)
    require(
        result["matched_batches"] == 3200
        and result["different_batches"] == 0
        and result["baseline"]["tensors"] == result["candidate"]["tensors"] == TENSORS,
        "Batch mismatch",
    )
    receipt = dict(META, job=job, manifest_sha256=manifest)
    depths = WIDE_DEPTHS if overlap else DEPTHS
    for side, depth in depths.items():
        paths = [scratch / f"{side}-{r}.json" for r in range(16)]
        require(
            set(paths) == set(scratch.glob(f"{side}-*.json"))
            and not any(p.is_symlink() for p in paths),
            "Wrong rank receipts",
        )
        raw = [json.loads(p.read_bytes()) for p in paths]
        for r, rec in enumerate(raw):
            require(
                rec["rank"] == r
                and rec["depth"] == depth
                and 0 < rec["pace"]["max_fds"] < rec["pace"]["fd_limit"] >= 65536
                and rec["worker_peak_kib"] > 0
                and rec["rank_peak_kib"] > 0
                and rec["waits_s"] == [row[3] / 1e9 for row in rec["pace"]["rows"]]
                and all(
                    re.fullmatch("[0-9a-f]{64}", x)
                    for x in (
                        rec["audit"],
                        rec["generator"],
                        *(d[0] for d in rec["draws"]),
                    )
                ),
                "Invalid rank replay",
            )
        paced = [rec["pace"] for rec in raw]
        receipt[side] = dict(
            depth=depth,
            startup_ns=[p["startup_ns"] for p in paced],
            ranks=[p["rows"] for p in paced],
            max_fds=max(p["max_fds"] for p in paced),
            fd_limit=min(p["fd_limit"] for p in paced),
            **{
                k: result[side][k]
                for k in (
                    "max_rank_rss_kib",
                    "max_worker_rss_kib",
                    "min_sampled_node_shm_free_bytes",
                )
            },
        )
    if overlap:
        import zip_overlap_worker

        receipt["overlap"] = zip_overlap_worker.summarize(scratch)
    validate(receipt, job=job, manifest=manifest, overlap=overlap)
    return receipt


def run(side, scratch, *, overlap=False):
    import prefetch_parity as parity

    env = os.environ
    job = int(env["SLURM_JOB_ID"])
    pair = HERE / "snapshot"
    data = pair / "candidate/src/openfold3/core/data"
    require(
        all(
            env.get(k) == v
            for k, v in dict(
                SLURM_NTASKS="16",
                SLURM_JOB_NUM_NODES="1",
                SLURM_CPUS_PER_TASK="4",
                CUDA_VISIBLE_DEVICES="",
                PARENT="parent-native-384-8433",
                AUDIT_384="audit-8431",
                OF3_AUDIT_RANKS="16",
                RUNTIME="8399",
                OF3_TRAIN_SEED="42",
                PYTHONHASHSEED="42",
                PAIR_ROOT=str(pair),
            ).items()
        )
        and not env.get("SLURM_JOB_GPUS")
        and not env.get("SLURM_STEP_GPUS")
        and parity.RANKS == 16
        and (WIDE_DEPTHS if overlap else DEPTHS) == parity.DEPTHS
        and (HERE / "zip_overlap_worker.py").is_file() == overlap
        and parity.select_depth(pair) == 12
        and sha(data / "framework/data_module.py") == LOADER
        and sha(data / "io/sequence/msa.py") == READER
        and Path(parity.__file__).resolve() == HERE / "prefetch_parity.py",
        "Unexpected CPU replay inputs",
    )
    ref = schedule()
    if side == "compare":
        print(
            json.dumps(
                compare(
                    parity, scratch, job, sha(HERE / "sha256sums"), overlap=overlap
                ),
                allow_nan=False,
            )
        )
        return
    import torch

    from openfold3.core.data.io.sequence import msa

    require(
        str(torch.__version__).startswith("2.10.")
        and not torch.cuda.is_initialized()
        and Path(msa.__file__).resolve() == data / "io/sequence/msa.py",
        "Unexpected runtime",
    )
    rank = int(env["SLURM_PROCID"])
    worker = None
    if overlap:
        import zip_overlap_worker

        require(
            Path(zip_overlap_worker.__file__).resolve()
            == HERE / "zip_overlap_worker.py",
            "Unexpected worker hook",
        )
        worker = partial(
            zip_overlap_worker.install, folder=scratch, rank=rank, side=side, stop=200
        )
    pace = Pace([x[0] for x in ref[rank]], worker=worker)
    try:
        parity.run_rank(side, scratch, pace)
    finally:
        pace.close()
    require(not torch.cuda.is_initialized(), "Device initialized")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_or_mode")
    parser.add_argument("scratch", type=Path, nargs="?")
    parser.add_argument("--job", type=int)
    parser.add_argument("--manifest")
    parser.add_argument("--overlap", action="store_true")
    args = parser.parse_args()
    if args.file_or_mode in (*DEPTHS, "compare"):
        require(
            args.scratch is not None and args.job is args.manifest is None,
            "Expected private replay directory",
        )
        run(args.file_or_mode, args.scratch, overlap=args.overlap)
    else:
        require(
            args.scratch is None and args.job and args.manifest, "Need job and manifest"
        )
        raw = (
            sys.stdin.read()
            if args.file_or_mode == "-"
            else Path(args.file_or_mode).read_bytes()
        )
        print(
            json.dumps(
                validate(
                    json.loads(raw),
                    job=args.job,
                    manifest=args.manifest,
                    overlap=args.overlap,
                ),
                allow_nan=False,
            )
        )
