"""Time the two width-128 triangle projections separately and together.

Build the input kernel from its own copy of the installed source. Assemble
the two forward entries in Python and use the installed contraction and
backward everywhere. Each ordering appears twice per orientation.
"""

import json
import math
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_trimul as out
from scripts.openbind.profiling import tpf_trimul_input_variant as entry

sr = out.sr
require = out.require
MODULES = ("wheel", "stock", "input", "wide")
ROUTES = {
    "wheel": ["wheel", "wheel"],
    "stock": ["stock", "stock"],
    "input": ["input", "stock"],
    "wide": ["stock", "wide"],
    "joint": ["input", "wide"],
}
ARMS = list(ROUTES)
CYCLE = [ARMS[i:] + ARMS[:i] for i in range(5)]
ORDERS = CYCLE + [r[::-1] for r in CYCLE]
SERIES = [
    (outgoing, order) for outgoing in (False, True, True, False) for order in ORDERS
]
PROTOCOL = dict(
    **{
        k: out.PROTOCOL[k]
        for k in ("crop", "width", "gpu", "torch", "arch", "seed", "checks")
    },
    sources=dict(**out.PROTOCOL["sources"], input=entry.VARIANT),
    input_grid=[1, 132, 1],
    input_threads=512,
    input_dynamic_bytes=entry.SHARED,
    routes=ROUTES,
    warmup=len(ORDERS),
    timed=[[flag, order] for flag, order in SERIES],
    columns_ms=["input_saved", "forward", "forward_backward"],
)
POINTS = 63856 / 180


def disassemble(module, kernel):
    dump, usage = (
        subprocess.check_output([out.TOOL, opt, module.__file__], text=True, timeout=60)
        for opt in ("--dump-sass", "--dump-resource-usage")
    )
    # Use the same instruction parser with a different symbol selector.
    with patch.object(out.variant, "KERNEL", kernel):
        return out.machine(dump, usage, "wide")


def compile_all(torch, root, ext, source):
    modules, build = out.compile_all(torch, root, ext, source)
    trial = entry.apply(source.decode()).encode()
    folder = root / "input"
    folder.mkdir()
    with (
        patch.object(sr, "ENTRY", "trimul_in_fwd"),
        patch.object(sr, "SOURCE", out.CUDA),
    ):
        modules["input"] = sr.compile_module(folder, "input", trial, torch)
    build["binary_sha256"]["input"] = sr.digest(modules["input"].__file__)
    build["output_machine"] = build.pop("machine")
    build["input_machine"] = {
        k: disassemble(
            modules[k], entry.KERNEL if k == "input" else "trimul_in_fwd_kernel"
        )
        for k in ("wheel", "stock", "input")
    }
    return modules, build


def compare(samples):
    def paired(control, trial):
        cols = list(
            zip(
                *[
                    [a - b for a, b in zip(x, y, strict=True)]
                    for x, y in zip(samples[control], samples[trial], strict=True)
                ],
                strict=True,
            )
        )
        # The final pass is replayed in backward. Do not count it twice.
        combined = [
            f * (POINTS - 104) + b * 104 for f, b in zip(cols[1], cols[2], strict=True)
        ]
        return dict(
            wins=[sum(t > 0 for t in c) for c in cols],
            median_saved_us=[1000 * median(c) for c in cols],
            projected_ms=median(combined),
            orientation_ms=[
                median(
                    t
                    for (flag, _), t in zip(SERIES, combined, strict=True)
                    if flag is value
                )
                for value in (False, True)
            ],
        )

    return dict(
        median_ms={k: list(map(median, zip(*samples[k], strict=True))) for k in ARMS},
        joint={k: paired(k, "joint") for k in ARMS[:-1]},
        input_only=paired("stock", "input"),
        output_only=paired("stock", "wide"),
    )


def audit_machine(row):
    fixed = ("registers", "stack", "HMMA", "LDL", "STL", "LDGSTS")
    for name, roles, counts in (
        ("input_machine", {"wheel", "stock", "input"}, [128, 40, 460, 3, 5, 0]),
        ("output_machine", {"wheel", "stock", "wide"}, [128, 272, 156, 62, 61, 2]),
    ):
        machines = row[name]
        require(
            set(machines) == roles and [machines["wheel"][k] for k in fixed] == counts
        )
        for m in machines.values():
            require(
                set(m) == set(fixed) | {"local", "static_shared", "HGMMA"}
                and all(type(x) is int and x >= 0 for x in m.values())
                and 0 < m["registers"] <= 255
                and m["HMMA"] > 0
                and m["HGMMA"] == 0
            )
    m = row["output_machine"]["wide"]
    require(m["HMMA"] == 128 and m["stack"] == m["LDL"] == m["STL"] == 0)


def eligible(row):
    m = row["input_machine"]["input"]
    return (
        m["registers"] <= 128
        and m["HMMA"] == 160
        and m["stack"] == m["LDL"] == m["STL"] == 0
        and all(row["joint"][k]["projected_ms"] >= 100 for k in ("wheel", "stock"))
        and all(min(row["joint"][k]["orientation_ms"]) > 0 for k in ("wheel", "stock"))
    )


def validate(row):
    require(
        row.keys()
        == PROTOCOL.keys()
        | {
            "binary_sha256",
            "tools",
            "input_machine",
            "output_machine",
            "samples_ms",
            "statistics",
            "eligible",
        }
    )

    def same(a, b):
        return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
            b, sort_keys=True, allow_nan=False
        )

    require(
        same({k: row[k] for k in PROTOCOL}, PROTOCOL)
        and entry.SOURCE == out.variant.SOURCE
        and re.fullmatch("[0-9a-f]{64}", entry.VARIANT)
    )
    hashes = row["binary_sha256"]
    require(
        set(hashes) == set(MODULES)
        and hashes["wheel"] == out.WHEEL
        and len(set(hashes.values())) == 4
        and all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values())
    )
    require(
        set(row["tools"]) == {"nvcc", "cuobjdump"}
        and all(re.fullmatch(r"\d+\.\d+\.\d+", v) for v in row["tools"].values())
    )
    audit_machine(row)
    samples = row["samples_ms"]
    require(list(sorted(samples)) == sorted(ARMS))
    for rows in samples.values():
        require(len(rows) == len(SERIES))
        for times in rows:
            require(
                len(times) == 3
                and all(type(t) is float and math.isfinite(t) and t > 0 for t in times)
                and times[2] > times[1]
            )
    stats = compare(samples)
    require(
        same(row["statistics"], stats)
        and row["eligible"] is eligible(dict(row, **stats))
    )
    return row


def run(torch, op, modules):
    ext = modules["wheel"]
    values, dy = out.inputs(torch)
    initial = [(t.data_ptr(), t._version) for t in (*values, dy)]
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    dispatch = {
        k: SimpleNamespace(
            trimul_in_fwd=modules[i].trimul_in_fwd,
            trimul_out_fwd=modules[o].trimul_out_fwd,
        )
        for k, (i, o) in ROUTES.items()
    }

    def forward(arm, direction, save):
        return op._trimul_forward_impl(dispatch[arm], *values, direction, save)

    def backward(state):
        grads = op._trimul_backward_impl(ext, dy, *state[1:])
        require(len(grads) == 13 and grads[1] is None and grads[-1] is None)
        return (grads[0], *grads[2:-1])

    for direction in (False, True):
        for save in (True, False):
            control = forward("wheel", direction, save)
            require(len(control[1]) == 21)
            ref = backward(control) if save else ()
            for arm in ARMS:
                trial = forward(arm, direction, save)
                require(trial[2:] == control[2:])
                out.equal_bits(torch, (trial[0], *trial[1]), (control[0], *control[1]))
                if save:
                    out.equal_bits(torch, backward(trial), ref)
                del trial
            del ref, control

    # Record the input measurement after a complete pass to keep work queued.
    args = (
        values[0].view(out.ROWS, out.WIDTH),
        *values[2:7],
        values[1].view(-1),
        *values[8:10],
        1,
        out.ROWS,
        out.WIDTH,
        out.WIDTH,
        True,
    )
    samples = {k: [] for k in ARMS}
    ticks = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    for tick in ticks:
        tick.record()
    torch.cuda.synchronize()
    for i, (direction, order) in enumerate(SERIES[: len(ORDERS)] + SERIES):
        for arm in order:
            ticks[0].record()
            state = forward(arm, direction, True)
            ticks[1].record()
            backward(state)
            ticks[2].record()
            dispatch[arm].trimul_in_fwd(*args)
            ticks[3].record()
            ticks[3].synchronize()
            if i >= len(ORDERS):
                samples[arm].append(
                    [
                        ticks[a].elapsed_time(ticks[b])
                        for a, b in ((2, 3), (0, 1), (0, 2))
                    ]
                )
            del state
    require(
        initial == [(t.data_ptr(), t._version) for t in (*values, dy)]
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state())
    )
    return samples


def main(base):
    import torch
    from turbopairformer import _trimul as op

    require(base.is_dir() and not base.is_symlink())
    torch.cuda.set_device(0)
    require(
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_properties(0).multi_processor_count == 132
        and torch.cuda.get_device_name() == PROTOCOL["gpu"]
        and torch.__version__ == PROTOCOL["torch"]
        and sr.digest(op.__file__) == out.PYTHON
    )
    source = Path(op.__file__).with_name(out.CUDA).read_bytes()
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        modules, build = compile_all(torch, Path(tmp).resolve(), op._get_ext(), source)
        samples = run(torch, op, modules)
        stats = compare(samples)
        return validate(
            dict(
                **PROTOCOL,
                **build,
                samples_ms=samples,
                statistics=stats,
                eligible=eligible(dict(build, **stats)),
            )
        )


if __name__ == "__main__":
    require(len(sys.argv) == 2)
    signal.alarm(1080)
    print(json.dumps(main(Path(sys.argv[1])), allow_nan=False))
