"""Aggregate cProfile costs from a one-worker-per-rank loader replay.

Use partial(install, original=loader.worker_init_fn, folder=scratch, rank=rank)
as the worker initializer. Reserve scratch exclusively for all eight workers.
The caller verifies the ordered replay. Here the 21st structure/MSA pair is
update 221. Timings include profiler overhead, and inclusive costs overlap.
Only owner-thread calls are attributed. Wall time includes scheduling waits.
Reported self/inclusive inversions are preserved as measured, never clamped.
"""

import cProfile
import json
import re
import sys
from collections import Counter, defaultdict
from functools import wraps
from pathlib import Path
from threading import get_ident
from time import perf_counter_ns
from types import ModuleType

STAGES = ("structure", "msa")
RANKS = range(8)
STEPS = range(221, 245)
TOP = 12
IDENT = r"[A-Za-z_][A-Za-z_0-9]{0,99}"
DOTTED = rf"{IDENT}(?:\.{IDENT}){{0,7}}"
PY_NAME = rf"{IDENT}|<(?:lambda|genexpr|dictcomp|listcomp|setcomp)>"
DISABLE = "<method 'disable' of '_lsprof.Profiler' objects>"


def _check(ok):
    if not ok:
        raise ValueError("Invalid worker profile")


def _valid(file, line, name):
    if type(line) is not int or not isinstance(name, str) or not isinstance(file, str):
        return False
    if file == "builtin":
        return line == 0 and re.fullmatch(DOTTED, name)
    if file == "generated":
        return line == 0 and name == "unknown"
    return (
        0 < line < 10**7
        and re.fullmatch(rf"{IDENT}\.py", file)
        and re.fullmatch(PY_NAME, name)
    )


def _label(code, sources):
    # Never stringify code objects or arbitrary profiler descriptions. Python
    # source files must already belong to imported modules at worker startup.
    if isinstance(code, str):
        match = re.fullmatch(rf"<built-in method ({DOTTED})>", code)
        if match:
            return "builtin", 0, match[1]
        match = re.fullmatch(rf"<method '({IDENT})' of '({DOTTED})' objects>", code)
        if match and _valid("builtin", 0, f"{match[2]}.{match[1]}"):
            return "builtin", 0, f"{match[2]}.{match[1]}"
        return "builtin", 0, "unknown"
    if code.co_filename in sources:
        key = Path(code.co_filename).name, code.co_firstlineno, code.co_name
        if _valid(*key):
            return key
    return "generated", 0, "unknown"


def _path(folder, rank, step, stage):
    return folder / f"rank-{rank}-{step}-{stage}.json"


def _measure(method, args, kwargs):
    # On CPython 3.12–3.14, cProfile registers callbacks interpreter-wide.
    # Mixing the queue feeder into one call stack corrupts both call counts
    # and timings. Scope just this profiler's callbacks to the worker thread.
    profile = cProfile.Profile(subcalls=False)
    owner = get_ident()
    other_events = 0
    active = False

    def scoped(callback):
        def dispatch(*args):
            nonlocal other_events, active
            if get_ident() != owner:
                other_events += 1
                return None
            active = True
            return callback(*args)

        return dispatch

    hooks = [k for k in dir(profile) if k.endswith("_callback")]
    _check(
        {
            "_pystart_callback",
            "_pyreturn_callback",
            "_ccall_callback",
            "_creturn_callback",
        }.issubset(hooks)
    )
    for name in hooks:
        setattr(profile, name, scoped(getattr(profile, name)))
    start = perf_counter_ns()
    try:
        # runcall() uses enable() with default arguments, restoring edges.
        profile.enable(subcalls=False)
        try:
            result = method(*args, **kwargs)
        finally:
            profile.disable()
        elapsed = perf_counter_ns() - start
    finally:
        for name in hooks:
            delattr(profile, name)  # Release callbacks bound to the profiler.
    _check(active)
    return result, profile.getstats(), elapsed, other_events


def _counters(rows):
    """Account for every raw entry before merging identical display labels."""
    counts = Counter(
        rows=len(rows),
        calls=0,
        self_ns=0,
        zero_call_rows=0,
        self_gt_inclusive_rows=0,
        self_gt_inclusive_ns=0,
        bad_type_rows=0,
        negative_rows=0,
        timed_without_calls_rows=0,
    )
    for _, _, _, calls, own, inclusive in rows:
        if any(type(x) is not int for x in (calls, own, inclusive)):
            counts["bad_type_rows"] += 1
        elif min(calls, own, inclusive) < 0:
            counts["negative_rows"] += 1
        elif not calls and (own or inclusive):
            counts["timed_without_calls_rows"] += 1
        else:
            counts["calls"] += calls
            counts["self_ns"] += own
            counts["zero_call_rows"] += calls == 0
            if own > inclusive:
                counts["self_gt_inclusive_rows"] += 1
                counts["self_gt_inclusive_ns"] += own - inclusive
    return counts


def _record(method, args, kwargs, path, key, sources):
    result, entries, elapsed, other_events = _measure(method, args, kwargs)
    rows = []
    for entry in entries:
        if entry.code == DISABLE:
            continue
        rows.append(
            (
                *_label(entry.code, sources),
                entry.callcount,
                round(entry.inlinetime * 1e9),
                round(entry.totaltime * 1e9),
            )
        )
    receipt = dict(
        key=key,
        rows=rows,
        counters=_counters(rows),
        elapsed_ns=elapsed,
        other_thread_events=other_events,
    )
    with path.open("x") as stream:
        json.dump(receipt, stream, separators=(",", ":"))
    return result


def install(worker_id, *, original, folder, rank):
    """Initialize the original RNG once, then instrument this process only."""
    _check(worker_id == 0 and type(rank) is int and rank in RANKS)
    original(worker_id)
    from openfold3.core.data.framework.single_datasets.base_of3 import BaseOF3Dataset

    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    sources = {
        vars(module).get("__file__")
        for module in tuple(sys.modules.values())
        if isinstance(module, ModuleType)
        and isinstance(vars(module).get("__file__"), str)
    }
    methods = {
        stage: getattr(BaseOF3Dataset, f"create_{stage}_features") for stage in STAGES
    }
    step = 201
    expected = "structure"

    def wrap(stage, method):
        @wraps(method)
        def measured(*args, **kwargs):
            nonlocal step, expected
            _check(stage == expected)
            # A failed call must not shift subsequent receipts on a retry.
            expected = None
            if step in STEPS:
                result = _record(
                    method,
                    args,
                    kwargs,
                    _path(folder, rank, step, stage),
                    (rank, step, stage),
                    sources,
                )
            else:
                result = method(*args, **kwargs)
            if stage == "msa":
                step += 1
                if step == STEPS.stop:
                    for name, fn in methods.items():
                        setattr(BaseOF3Dataset, f"create_{name}_features", fn)
                expected = "structure"
            else:
                expected = "msa"
            return result

        return measured

    for stage, method in methods.items():
        setattr(BaseOF3Dataset, f"create_{stage}_features", wrap(stage, method))


def _summary(totals, counters):
    samples = len(RANKS) * len(STEPS)
    total = sum(v[1] for v in totals.values())
    _check(total == counters["self_ns"] > 0)

    def top(index):
        ranked = sorted(totals, key=lambda key: (-totals[key][index], key))
        result = []
        for key in ranked[:TOP]:
            calls, own, inclusive = totals[key]
            file, line, name = key
            result.append(
                dict(
                    file=file,
                    line=line,
                    function=name,
                    calls=calls,
                    self_s=own / 1e9,
                    inclusive_s=inclusive / 1e9,
                    self_ms_per_sample=own / (1e6 * samples),
                    inclusive_ms_per_sample=inclusive / (1e6 * samples),
                )
            )
        return result

    return dict(
        samples=samples,
        total_s=total / 1e9,
        mean_ms=total / (1e6 * samples),
        calls=counters["calls"],
        diagnostics={
            k: counters[k]
            for k in (
                "rows",
                "other_thread_events",
                "other_thread_samples",
                "zero_call_rows",
                "self_gt_inclusive_rows",
                "self_gt_inclusive_ns",
                "anomalous_samples",
            )
        }
        | {"profile_window_s": counters["elapsed_ns"] / 1e9},
        top_self=top(1),
        top_inclusive=top(2),
    )


def summarize(folder):
    """Require the complete grid. Return aggregate costs and static names only."""
    folder = Path(folder)
    paths = {
        _path(folder, rank, step, stage): (rank, step, stage)
        for rank in RANKS
        for step in STEPS
        for stage in STAGES
    }
    totals = {stage: defaultdict(lambda: [0, 0, 0]) for stage in STAGES}
    diagnostics = {stage: Counter() for stage in STAGES}
    _check(set(folder.iterdir()) == paths.keys())
    for path, key in paths.items():
        _check(path.is_file() and not path.is_symlink())
        receipt = json.loads(path.read_bytes())
        _check(
            set(receipt)
            == {
                "key",
                "rows",
                "counters",
                "elapsed_ns",
                "other_thread_events",
            }
        )
        _check(receipt["key"] == list(key) and receipt["rows"])
        counts = _counters(receipt["rows"])
        elapsed, other = receipt["elapsed_ns"], receipt["other_thread_events"]
        _check(
            type(elapsed) is int and elapsed > 0 and type(other) is int and other >= 0
        )
        if (
            dict(counts) != receipt["counters"]
            or counts["bad_type_rows"]
            or counts["negative_rows"]
            or counts["timed_without_calls_rows"]
            or not 0 < counts["self_ns"] <= elapsed
            or any(row[5] > elapsed for row in receipt["rows"])
        ):
            # Only fixed counter names and numeric diagnostics reach logs.
            raise ValueError(
                "Invalid worker counters "
                + json.dumps(dict(counts, elapsed_ns=elapsed))
            )
        counts.update(
            elapsed_ns=elapsed,
            other_thread_events=other,
            other_thread_samples=int(other > 0),
            anomalous_samples=int(
                bool(counts["zero_call_rows"] or counts["self_gt_inclusive_rows"])
            ),
        )
        diagnostics[key[2]].update(counts)
        for file, line, name, calls, own, inclusive in receipt["rows"]:
            _check(_valid(file, line, name))
            values = totals[key[2]][file, line, name]
            values[0] += calls
            values[1] += own
            values[2] += inclusive
    return dict(
        ranks=len(RANKS),
        first_update=STEPS.start,
        last_update=STEPS.stop - 1,
        receipts=len(paths),
        **{k: _summary(v, diagnostics[k]) for k, v in totals.items()},
    )
