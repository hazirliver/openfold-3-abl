"""Single depth arm. Keep the bounded decoder and threaded receiver on both."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

DEPTHS = {"baseline": 16, "candidate": 12}  # Scheduled order, not effect labels.
SAMPLES = (220, 252, 280, 320, 352, 371, 380, 390)


def require(ok):
    if not ok:
        raise ValueError("Invalid effective receiver depth or timing")


class Clock:
    """Collect the actual next-data request interval on the calling thread."""

    def __init__(self, queue, rank, depth):
        self.queue, self.rank, self.depth = queue, rank, depth
        self.requests, self.waits, self.samples = [], [], []

    def __call__(self, iterator, request, received):
        index = len(self.requests) + 1
        require(
            iterator._rcvd_idx == index <= 200
            and iterator._prefetch_factor == self.depth
            and iterator._send_idx == min(index + self.depth, 200)
            and len(iterator._workers) == 1
            and received >= request
        )
        self.requests.append(request)
        self.waits.append(received - request)
        step = 200 + index
        if step in SAMPLES:
            sample = self.queue.usage(step)
            sample["worker_fds"] = len(
                os.listdir(f"/proc/{iterator._workers[0].pid}/fd")
            )
            self.samples.append(sample)

    def receipt(self):
        require(len(self.requests) == 200)
        return dict(
            version=1,
            rank=self.rank,
            depth=self.depth,
            requests_ns=[t - self.requests[0] for t in self.requests],
            waits_ns=self.waits,
            samples=self.samples,
        )


def validate(row, deliveries, rank, depth):
    require(
        type(row) is dict
        and row.keys()
        == {"version", "rank", "depth", "requests_ns", "waits_ns", "samples"}
        and all(type(row[k]) is int for k in ("version", "rank", "depth"))
        and row["version"] == 1
        and row["rank"] == rank in range(16)
        and row["depth"] == depth == deliveries["prefetch"]
        and depth in DEPTHS.values()
        and type(row["samples"]) is list
        and len(row["samples"]) == len(SAMPLES)
        and all(
            type(row[k]) is list and len(row[k]) == 200
            for k in ("requests_ns", "waits_ns")
        )
        and row["requests_ns"][0] == 0
    )
    requests = row["requests_ns"]
    previous, prior = 0, None
    for i, (t, w, d) in enumerate(
        zip(requests, row["waits_ns"], deliveries["draws"], strict=True)
    ):
        require(type(t) is type(w) is int and t >= previous and w == d["wait_ns"] >= 0)
        ready = t + d["ready_minus_request_ns"]
        require(
            (prior is None or ready >= prior)
            and ready <= t + w
            and (i < depth or ready >= requests[i - depth])
        )
        prior, previous = ready, t + w
    for step, s in zip(SAMPLES, row["samples"], strict=True):
        require(
            type(s) is dict
            and s.keys()
            == {
                "step",
                "fds",
                "fd_limit",
                "shared_free",
                "shared_total",
                "peak_kib",
                "worker_fds",
            }
            and all(type(n) is int and n > 0 for n in s.values())
            and s["step"] == step
            and s["shared_free"] <= s["shared_total"]
            and s["fd_limit"] >= 65536
            and max(s["fds"], s["worker_fds"]) < s["fd_limit"]
        )
    return row


def run(path, worker, receiver, queue, metrics, pilot):
    config = worker._config
    attempt, side, rank = original = config(path)
    directory = attempt / f"rank-{rank}"
    depth = DEPTHS[side]
    clock = Clock(queue, rank, depth)
    require(queue.DEPTH == 12 and queue.CLOCK is None)

    def bounded(target):
        require(target == path and config(target) == original)
        return attempt, "baseline", rank

    with (
        patch.object(worker, "_config", bounded),
        patch.object(queue, "DEPTH", depth),
        patch.object(queue, "CLOCK", clock),
    ):
        receiver.run(path, rank, "candidate-receive", directory, metrics, pilot, queue)
        receiver_proof = json.loads((directory / "receiver.json").read_bytes())
        queue.check_record(receiver_proof, rank, count=200)
        proof = validate(clock.receipt(), receiver_proof["deliveries"], rank, depth)
    with (directory / "depth.json").open("x") as f:
        json.dump(proof, f, allow_nan=False)


if __name__ == "__main__":
    from scripts.openbind import metrics, pilot_rank
    from scripts.openbind.profiling import (
        queue_thread,
        receive_rank,
        zip16_depth,
        zip_worker,
    )

    root = Path(os.environ["PAIR_ROOT"])
    zip16_depth.validate_plan(zip16_depth.read(root / "plan.json"))
    zip16_depth.check_rank_files(Path(__file__).parent)
    run(Path(sys.argv[1]), zip_worker, receive_rank, queue_thread, metrics, pilot_rank)
