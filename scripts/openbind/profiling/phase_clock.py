"""Private, rank-local host and current-stream intervals for updates 221–244.

Construct after update 220. Call finish after draining 244, before fetching 245.
Keep the receipt private: absolute perf_counter_ns readings are for joining
local monitor samples only. A CUDA interval can include waits for submissions
and work on other streams. It does not establish GPU busy time.
"""

import math
from contextlib import contextmanager
from time import perf_counter_ns

FIRST, LAST = 221, 244
AUX_LABELS = frozenset(("aux_embedding", "post_rollout"))
LABELS = frozenset(
    (
        "wait",
        "transfer",
        "run_trunk",
        "_train_diffusion",
        "_rollout",
        "template",
        "msa_module",
        "pairformer_stack",
        "aux_heads",
        "sample_diffusion",
        "loss",
        "backward",
        "clip_and_accumulate",
        "_sync_and_average_grads",
        "reset_accumulator",
        "adam",
        "ema",
    )
)


def require(ok):
    if not ok:
        raise ValueError("Inconsistent phase clock")


def midpoint(bounds):
    return (bounds[0] + bounds[1]) // 2


def calibration(start, end, elapsed):
    # Signed difference between the two clocks over the entire measurement.
    drift = midpoint(end) - midpoint(start) - round(elapsed * 1e6)
    uncertainty = max((hi - lo + 1) // 2 for lo, hi in (start, end))
    return dict(drift_ns=drift, uncertainty_ns=uncertainty)


def host_ns(record, elapsed_ms):
    """Interpolate between calibration midpoints, preserving integer host ns."""
    total = record["elapsed_ms"]
    require(type(elapsed_ms) in (int, float) and 0 <= elapsed_ms <= total)
    start = midpoint(record["start_ns"])
    end = midpoint(record["end_ns"])
    return start + round((elapsed_ms / total) * (end - start))


def pair(values, kind):
    require(type(values) is list and len(values) == 2)
    require(all(type(x) is kind for x in values) and 0 <= values[0] <= values[1])
    if kind is float:
        require(math.isfinite(values[1]))
    else:
        require(values[1] < 2**63)
    return values


def phase(step, label):
    require(type(step) is int and FIRST <= step <= LAST)
    require(type(label) is str and (label in LABELS or label in AUX_LABELS))


def validate(record):
    """Validate private receipts offline with the standard library only."""
    require(
        type(record) is dict
        and record.keys()
        == {
            "version",
            "start_ns",
            "end_ns",
            "elapsed_ms",
            "drift_ns",
            "uncertainty_ns",
            "spans",
        }
    )
    require(type(record["version"]) is int and record["version"] == 1)
    start, end = (pair(record[k], int) for k in ("start_ns", "end_ns"))
    require(start[1] < end[0])
    total = record["elapsed_ms"]
    require(type(total) is float and 0 < total < 2**63 / 1e6)
    for k, v in calibration(start, end, total).items():
        require(type(record[k]) is int and record[k] == v)
    require(type(record["spans"]) is list)
    # An event may be delayed arbitrarily by queued work. It cannot execute
    # before submission. Allow calibration bounds, observed clock divergence
    # and the finite resolution of CUDA's float32 elapsed milliseconds.
    slack = (
        2 * record["uncertainty_ns"]
        + abs(record["drift_ns"])
        + math.ceil(total * 1e6 / 2**23)
        + 1000
    )
    previous_step, previous_host, previous_gpu = FIRST - 1, start[1], 0.0
    stack = []
    for row in record["spans"]:
        require(
            type(row) is dict and row.keys() == {"step", "label", "host_ns", "cuda_ms"}
        )
        step = row["step"]
        phase(step, row["label"])
        a, b = pair(row["host_ns"], int)
        x, y = pair(row["cuda_ms"], float)
        require(previous_step <= step <= previous_step + 1)
        require(previous_host <= a <= b <= end[0])
        require(previous_gpu <= x <= y <= total)
        require(a <= host_ns(record, x) + slack and b <= host_ns(record, y) + slack)
        # Entry order is stable. Both timelines must agree on which earlier
        # spans have closed, allowing events with equal rounded timestamps.
        while stack and a >= stack[-1][1] and x >= stack[-1][2]:
            stack.pop()
        if stack:
            owner, host_end, gpu_end = stack[-1]
            require(step == owner and b <= host_end and y <= gpu_end)
        stack.append((step, b, y))
        previous_step, previous_host, previous_gpu = step, a, x
    require(previous_step == LAST)


class Clock:
    def __init__(self, device):
        import torch

        self.cuda = torch.cuda
        self.device = device
        self.stream = self.cuda.current_stream(device)
        self.rows = []
        self.active = []
        self.closed = False
        self.cuda.synchronize(device)
        self.start, self.anchor = self._calibrate()

    def _mark(self):
        stream = self.cuda.current_stream(self.device)
        require(stream == self.stream)
        event = self.cuda.Event(enable_timing=True)
        before = perf_counter_ns()
        event.record(stream)
        return before, event

    def _calibrate(self):
        before, event = self._mark()
        event.synchronize()
        return [before, perf_counter_ns()], event

    @contextmanager
    def span(self, step, label):
        phase(step, label)
        require(not self.closed)
        if self.active:
            require(step == self.active[-1][0])
        row = [step, label, self._mark()]
        self.rows.append(row)
        self.active.append(row)
        try:
            yield
        finally:
            require(self.active.pop() is row)
            row.append(self._mark())

    def finish(self):
        """Finalize once after the caller's last device drain. No per-span waits."""
        require(not self.closed and not self.active)
        self.closed = True
        end, stop = self._calibrate()
        total = self.anchor.elapsed_time(stop)
        spans = [
            dict(
                step=step,
                label=label,
                host_ns=[a, b],
                cuda_ms=[
                    self.anchor.elapsed_time(begin),
                    self.anchor.elapsed_time(last),
                ],
            )
            for step, label, (a, begin), (b, last) in self.rows
        ]
        self.rows.clear()
        record = dict(
            version=1,
            start_ns=self.start,
            end_ns=end,
            elapsed_ms=total,
            **calibration(self.start, end, total),
            spans=spans,
        )
        validate(record)
        return record
