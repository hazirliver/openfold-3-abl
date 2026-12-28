"""Bill explicit trainer collections to the existing D12 receiver clock.

Wrap zip_gc_rank.run(..., "candidate-receive", ...) in install(). Both arms
drain at the last warmup and twice at the last timed update. Only the
scheduled arm also collects on intermediate sample points. Automatic GC
stays enabled. The trainer clocks, GC callbacks and receiver are unchanged.

Read gc-schedule.json together with trainer-gc.json. Timestamps are private
host monotonic ns. The explicit call cost is end minus start, including the
call overhead. Other gen2 time uses callback intervals clipped to 221–400.
"""

import gc
import json
from contextlib import contextmanager
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch

from scripts.openbind.profiling import zip_gc_rank

POINTS = range(220, 401, 12)
_OPTIONAL = ("headroom_bytes", "pressure", "oom")


def _require(ok):
    if not ok:
        raise ValueError("Invalid ZIP collection schedule evidence")


def _groups(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    """Use visible cgroup v2 ancestors. Keep group identifiers out of receipts."""
    try:
        lines = membership.read_text().splitlines()
    except OSError:
        return ()
    for line in lines:
        if line.startswith("0::/"):
            group = root / line[4:]
            if ".." in group.parts or not group.is_relative_to(root):
                return ()
            if group.is_dir() and (root / "cgroup.controllers").is_file():
                return (group, *group.parents[: len(group.parts) - len(root.parts)])
    return ()


def _read(path):
    try:
        return path.read_text().strip()
    except (FileNotFoundError, PermissionError):
        return None


def _memory(groups):
    """Minimum slack to a hard or high limit, plus pressure sentinels.

    Read local counters along the hierarchy to avoid counting a pressure
    event more than once. On older kernels use just the leaf events.
    Counters can include activity outside the trainer. They are never
    additive across ranks. An unavailable gauge remains null.
    """
    slack, pressure, oom = [], None, None
    for i, group in enumerate(groups):
        current = _read(group / "memory.current")
        if current is not None:
            used = int(current)
            _require(used >= 0)
            for key in ("memory.max", "memory.high"):
                cap = _read(group / key)
                if cap not in (None, "max"):
                    slack.append(int(cap) - used)
        events = _read(group / "memory.events.local")
        if events is None and i == 0:
            events = _read(group / "memory.events")
        if events is not None:
            counts = dict(line.split() for line in events.splitlines())
            pressure = (pressure or 0) + int(counts["high"]) + int(counts["max"])
            oom = (oom or 0) + int(counts["oom"]) + int(counts["oom_kill"])
    return min(slack, default=None), pressure, oom


def _sample(step, groups):
    kb = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "RssAnon:")):
            key, amount, unit = line.split()
            _require(unit == "kB")
            kb[key] = int(amount)
    slack, pressure, oom = _memory(groups)
    return dict(
        step=step,
        time=monotonic_ns(),
        rss_kib=kb["VmRSS:"],
        anon_kib=kb["RssAnon:"],
        garbage=len(gc.garbage),
        headroom_bytes=slack,
        pressure=pressure,
        oom=oom,
    )


def _natural(n):
    return type(n) is int and n >= 0


def _other(calls, trace):
    """Identify each explicit call by one contained full collection."""
    events = trace["gc"]["events"]
    _require(not any(e["uncollectable"] for e in events))
    full = [e for e in events if e["generation"] == 2]
    _require(all(e["start"] < e["end"] for e in full))
    for call in calls:
        matches = [
            e for e in full if call["start"] <= e["start"] and e["end"] <= call["end"]
        ]
        _require(len(matches) == 1)
        event = matches[0]
        _require(
            event["step"] == call["step"] and event["collected"] == call["collected"]
        )
        full.remove(event)
    warmup = trace["gc"]["boundaries"][19]
    timed = [e["end"] - max(warmup, e["start"]) for e in full if e["end"] > warmup]
    return dict(other_gen2_count=len(timed), other_gen2_ns=sum(timed))


def validate(payload, rank, scheduled, trace):
    """Verify one private receipt against the complete passive trainer trace."""
    zip_gc_rank.validate(trace, rank)
    _require(
        trace["enabled"]
        and not trace["changed"]
        and trace["thresholds"][0] > 0
        and type(payload) is dict
        and payload.keys()
        == {
            "version",
            "rank",
            "scheduled",
            "calls",
            "samples",
            "other_gen2_count",
            "other_gen2_ns",
        }
        and type(payload["version"]) is int
        and payload["version"] == 1
        and type(payload["rank"]) is int
        and payload["rank"] == rank
        and type(scheduled) is bool
        and payload["scheduled"] is scheduled
        and type(payload["calls"]) is list
        and len(payload["calls"]) == (17 if scheduled else 3)
        and type(payload["samples"]) is list
        and len(payload["samples"]) == len(POINTS)
    )
    calls = iter(payload["calls"])
    previous = None
    for step, sample in zip(POINTS, payload["samples"], strict=True):
        row = trace["steps"][step - 201]
        after = row["sync_out"]
        for _ in range(_count(step, scheduled)):
            call = next(calls)
            _require(
                type(call) is dict
                and call.keys() == {"step", "start", "end", "collected"}
                and all(map(_natural, call.values()))
                and call["step"] == step
                and after < call["start"] < call["end"]
            )
            after = call["end"]
        _require(
            type(sample) is dict
            and sample.keys()
            == {"step", "time", "rss_kib", "anon_kib", "garbage", *_OPTIONAL}
            and all(
                _natural(v) or (k in _OPTIONAL and v is None) for k, v in sample.items()
            )
            and sample["step"] == step
            and after < sample["time"] < row["end"]
            and 0 < sample["anon_kib"] <= sample["rss_kib"]
            and sample["headroom_bytes"] != 0
            and (sample["pressure"] is None) == (sample["oom"] is None)
        )
        if previous is not None:
            _require(
                all((sample[k] is None) == (previous[k] is None) for k in _OPTIONAL)
                and sample["garbage"] == previous["garbage"]
                and sample["oom"] == previous["oom"]
                and (
                    sample["pressure"] is None
                    or sample["pressure"] >= previous["pressure"]
                )
            )
        previous = sample
    for key, value in _other(payload["calls"], trace).items():
        _require(_natural(payload[key]) and payload[key] == value)
    return payload


def _count(step, scheduled):
    return 2 if step == 400 else int(scheduled or step == 220)


@contextmanager
def install(metrics, rank, directory, scheduled):
    """Wrap the passive rank runner and publish only after it succeeds."""
    directory = Path(directory)
    _require(
        type(rank) is int
        and rank in range(8)
        and type(scheduled) is bool
        and directory.name == f"rank-{rank}"
        and not directory.is_symlink()
    )
    calls, samples, groups = [], [], _groups()

    class Metrics(metrics.UpdateMetrics):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            step = trainer.global_step
            _require(step == self.step + 1 == batch_idx + 201)
            if step in POINTS:
                _require(gc.isenabled() and gc.get_threshold()[0] > 0)
                for _ in range(_count(step, scheduled)):
                    start = monotonic_ns()
                    collected = gc.collect(2)
                    end = monotonic_ns()
                    calls.append(
                        dict(step=step, start=start, end=end, collected=collected)
                    )
                samples.append(_sample(step, groups))
            # The original callback charges the work before its end stamp.
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

    with patch.object(metrics, "UpdateMetrics", Metrics):
        yield
    source = directory / "trainer-gc.json"
    _require(not directory.is_symlink() and not source.is_symlink())
    trace = zip_gc_rank.validate(json.loads(source.read_bytes()), rank)
    payload = dict(
        version=1,
        rank=rank,
        scheduled=scheduled,
        calls=calls,
        samples=samples,
        **_other(calls, trace),
    )
    validate(payload, rank, scheduled, trace)
    target = directory / "gc-schedule.json"
    stream = target.open("x")
    try:
        with stream:
            json.dump(payload, stream, allow_nan=False)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
