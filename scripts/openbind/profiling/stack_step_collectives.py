"""Locate the five unassigned NCCL launches in the historical 9359 trace."""

import argparse
import inspect
import json
import sys
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_phase_report as evidence
from scripts.openbind.profiling import stack_kernels as sk
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.stack_patterns import fingerprint

PIN = "41b5a2032319cd59b169e1927dd1e4bcc1ed2a5d7660626f9e58a7a472faafac"


def collective(raw):
    name = raw.lower()
    choices = ("allreduce", "broadcast", "allgather", "reducescatter", "sendrecv")
    return next((s for s in choices if s in name), "other")


def export(path, expected):
    symbols, bounds, events = {}, {}, []
    label = sk.symbol
    parse = sk.markers

    def identify(raw, geometry):
        family, key = label(raw, geometry)
        if family == "nccl":
            symbols[key] = collective(raw)
        return family, key

    def locate(db, names):
        result = parse(db, names)
        spans = result[1]
        for i, key in enumerate(spans):
            if key[3] == "unassigned" and 0 < i < len(spans) - 1:
                bounds[key] = (spans[i - 1][3], spans[i + 1][3])
        return result

    class Trace(sk.Timeline):
        def record(self, a, b, key, other, family, sha, geometry, size):
            super().record(a, b, key, other, family, sha, geometry, size)
            if key and family == "nccl":
                events.append(
                    [key[2], key[3], *bounds.get(key, ("", "")), symbols[sha], b - a]
                )

    with patch.multiple(sk, Timeline=Trace, symbol=identify, markers=locate):
        trace = sk.read(path, 9359)
    if fingerprint(trace) != expected:
        raise ValueError("Unexpected trace")
    return dict(job=9359, reference=expected, events=events)


def emit():
    ref = evidence.side("stack-compile-768-kernels")
    core, marker, _ = (
        Path(sk.__file__).read_text().partition('if __name__ == "__main__":')
    )
    require(marker)
    text = "\n".join(
        [
            core,
            "from unittest.mock import patch\nsk=sys.modules[__name__]",
            *(inspect.getsource(fn) for fn in (fingerprint, collective, export)),
            f"print(json.dumps(export(sys.argv[1], {fingerprint(ref)!r}),"
            "allow_nan=False))",
        ]
    )
    compile(text, "collectives", "exec")
    return text


def validate(data):
    ref = evidence.side("stack-compile-768-kernels")
    require(
        type(data) is dict
        and data.keys() == {"job", "reference", "events"}
        and type(data["job"]) is int
        and data["job"] == 9359
        and data["reference"] == fingerprint(ref)
        and type(data["events"]) is list
    )
    events = data["events"]
    labels = {
        "_sync_and_average_grads": ("", "", "allreduce", 6),
        "unassigned": ("ema", "wait", "broadcast", 1),
    }
    for row in events:
        require(type(row) is list and len(row) == 6)
        step, phase, prev, next_, kind, ns = row
        require(
            type(step) is int
            and step in sk.STEPS
            and type(phase) is str
            and phase in labels
            and type(ns) is int
            and ns > 0
            and (prev, next_, kind) == labels[phase][:3]
        )
    for phase, (*_, per_step) in labels.items():
        totals = ref["phases"][phase]["families"]["nccl"]
        rows = [r for r in events if r[1] == phase]
        require(
            len(rows) == totals["calls"]
            and sum(r[-1] for r in rows) == round(totals["work_ms"] * 1e6)
            and all(sum(r[0] == step for r in rows) == per_step for step in sk.STEPS)
        )
    require(fingerprint(data) == PIN)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    if parser.parse_args().emit:
        print(emit())
    else:
        print(
            json.dumps(
                validate(json.load(sys.stdin, object_pairs_hook=unique)), indent=2
            )
        )
