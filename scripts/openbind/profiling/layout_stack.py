"""Does the projection-layout saving survive a complete tuned stack?

Compile a private backward dependency once. Replace only the native
backward and its returned view in the three trial arms. The original
dispatch still checks all TPF layouts, streams, counts and hook removal.
"""

import ctypes
import hashlib
import json
import signal
import tempfile
from collections import Counter
from contextlib import ExitStack, contextmanager, redirect_stderr
from functools import partial
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import projection_store as store
from scripts.openbind.profiling import retention_768 as retained
from scripts.openbind.profiling import tpf_wave as wave
from scripts.openbind.profiling.tpf_stack import exact, require

base, combo = retained.base, retained.combo
ARMS = ("0", "direct", "split", "split_keep1")
KEEP = dict(zip(ARMS, (0, 0, 0, 1), strict=True))
# Each treatment visits every position once per quartet.
ORDERS = (ARMS, ARMS[::-1]) + tuple(
    arms[i:] + arms[:i] for arms in (ARMS, ARMS[::-1], ARMS) for i in range(4)
)
BASE_DISPATCH = retained.dispatch
META = dict(**retained.META, source=store.DIRECT_PIN, retain=KEEP, grid=1024)


def compile_backward(torch, root):
    from turbopairformer import triangle_dq_dbias as backward

    sr = wave.sr
    source = Path(backward.__file__).with_name(sr.SOURCE).read_bytes()
    packed = store.stores(wave.transform(source))
    require(hashlib.sha256(packed).hexdigest() == store.DIRECT_PIN)
    with tempfile.TemporaryFile(mode="w+") as log, redirect_stderr(log):
        module = sr.compile_module(root, "backward_joint_direct", packed, torch)
        log.seek(0)
        stats = wave.joint.inspect_binary(
            ctypes.CDLL("libcuda.so.1"),
            root,
            module.__file__,
            "backward",
            "joint",
            log.read(),
        )
    return module, stats


def launch_direct(kernel, split, *args):
    # The C++ schedule and receipt are thread_local. Autograd dispatches
    # CUDA work on a different thread from the forward context manager.
    kernel.set_blocks(META["grid"] if split else -1)
    result = getattr(kernel, wave.sr.ENTRY)(*args)
    require(kernel.parts() == (4 if split else 0))
    return result


@contextmanager
def dispatch(kernel, stack, calls, modules, arm, observe=None):
    from turbopairformer import triangle_dq_dbias as adapter

    counter = Counter()
    timing = combo.attention
    launch = timing._dispatch
    compute = adapter.turbopairformer_triangle_sr_backward
    enabled = arm != "0"
    direct = partial(launch_direct, kernel, arm in ("split", "split_keep1"))

    def route(torch, device, crop, joint, counts, backward, original, trial, args):
        if backward and enabled:
            require(joint and args[0].shape == (1, 768, 4, 768, 32))
            trial = direct
        launch(torch, device, crop, joint, counts, backward, original, trial, args)
        if backward:
            counter["kernel"] += 1

    def result(*args, **kwargs):
        before = counter["kernel"]
        grads = compute(*args, **kwargs)
        require(counter["kernel"] == before + 1)
        counter["logical"] += 1
        return store.as_logical(grads) if enabled else grads

    with (
        patch.object(timing, "_dispatch", route),
        patch.object(adapter, "turbopairformer_triangle_sr_backward", result),
        BASE_DISPATCH(stack, calls, modules, str(KEEP[arm]), observe),
    ):
        yield
    exact(dict(counter), dict(kernel=96, logical=96))


def compare(run, args, seed, pad):
    torch, stack, params, calls, modules = args
    data, upstream = base.draw(torch, seed, pad)
    saved = [x.detach().clone() for x in (*data, *upstream)]
    checks = {}

    def state():
        return torch.get_rng_state(), torch.cuda.get_rng_state()

    def same(a, b):
        require(all(torch.equal(x, y) for x, y in zip(a, b, strict=True)))

    order = []
    with ExitStack() as stack_hooks:
        for i, block in enumerate(stack.blocks):
            handle = block.register_forward_pre_hook(lambda *_, i=i: order.append(i))
            stack_hooks.callback(handle.remove)
        for name in ("0", "repeat", *ARMS[1:]):
            arm = "0" if name == "repeat" else name
            order.clear()
            with run(stack, calls, modules, arm):
                torch.manual_seed(seed)
                before = state()
                with torch.autocast("cuda", torch.bfloat16):
                    output = stack(*data)
                after = state()
                require(not torch.equal(before[1], after[1]))
                grads = torch.autograd.grad(output, (*data[:2], *params), upstream)
                require(order == [*range(48), *reversed(range(48 - KEEP[arm]))])
                same(after, state())
                same(saved, (*data, *upstream))
            values = (*[t.detach() for t in output], *grads)
            if name == "0":
                reference, rng = values, after
                require(all(torch.count_nonzero(t) for t in reference[:4]))
            else:
                same(rng, after)
                checks[name] = base.base.compare(reference, values)
                require(all(c["different"] == 0 for c in checks[name].values()))
            del output, grads, values
    return dict(seed=seed, checks=checks, rng_and_inputs_unchanged=True)


def copy_counts(record):
    """Count only materializations with the observed inverse pack strides."""
    rows = record["copies"]
    target = [
        row
        for row in rows
        if row[0] == "backward"
        and row[1].endswith("ViewBackward0")
        and row[2] == "aten.clone.default"
        and tuple(row[3][0]) == (1, 768, 768, 4, 32)
        and tuple(row[3][1]) == (75497472, 98304, 32, 24576, 1)
        and tuple(row[4][1]) == (75497472, 98304, 128, 32, 1)
        and not row[5]
    ]
    return dict(
        qkv=sum(r[-1] for r in target),
        total_copy_bytes=sum(r[-1] * r[-2] for r in rows if not r[5]),
    )


def summary(rows):
    with patch.object(retained, "ARMS", ARMS):
        return retained.summarize(rows)


def validate(row):
    exact({k: row[k] for k in META}, META)
    wave.joint.verify_machine("backward", "joint", row["machine"])
    for seed, c in zip(base.CHECKS, row["checks"], strict=True):
        require(c["seed"] == seed and c["rng_and_inputs_unchanged"] is True)
        expected = {
            k: dict(different=0, max_relative_l2=0.0)
            for k in ("outputs", "inputs", "parameters")
        }
        exact(c["checks"], dict.fromkeys(("repeat", *ARMS[1:]), expected))
    for i, (order, r) in enumerate(zip(ORDERS, row["samples"], strict=True)):
        exact(r["order"], list(order))
        require(r["seed"] == 201 + i and r["valid_tokens"] == 767 - i)
        for arm in ARMS:
            s = r[arm]
            exact(s["dispatch"], retained.coverage(KEEP[arm]))
            require(
                s["limit_w"] == 700
                and 0 < s["peak_mib"] <= META["max_mib"]
                and all(0 < s[k] < 900000 for k in base.TIMES)
                and s["forward_ms"] + s["backward_ms"] <= 1.02 * s["wall_ms"] + 1
                and s["wall_ms"] < s["energy_ms"]
                and 0 < s["energy_mj"] <= 840 * s["energy_ms"]
            )
    copies = row["copies"]
    require(copies["reference"]["qkv"] == 288 and 0 <= copies["trial"]["qkv"] <= 288)
    require(all(0 < x["total_copy_bytes"] < 2**44 for x in copies.values()))
    exact(row["summary"], summary(row["samples"]))
    return row


def benchmark(kernel, args, nv, device):
    run = partial(dispatch, kernel)
    checks = [compare(run, args, seed, i + 1) for i, seed in enumerate(base.CHECKS)]
    with patch.multiple(base, dispatch=run, ORDERS=ORDERS):
        rows = base.timed(*args, nv, device)

    # Compare copies under the same keep-last-one policy on both sides.
    copies = {}
    for name in ("reference", "trial"):

        def traced(stack, calls, modules, keep, observe):
            require(keep == "1")
            return run(stack, calls, modules, "split_keep1", observe)

        with patch.object(
            retained, "dispatch", BASE_DISPATCH if name == "reference" else traced
        ):
            copies[name] = copy_counts(retained.observe(*args))
    return dict(checks=checks, samples=rows, copies=copies, summary=summary(rows))


def main():
    import pynvml as nv
    import torch

    from openfold3.entry_points.import_utils import _configure_torch_backend
    from scripts.openbind import turbo
    from scripts.openbind.profiling import tpf_joint_build as builder

    _configure_torch_backend()
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(
        META["max_mib"] * 2**20 / props.total_memory, 0
    )
    torch.set_float32_matmul_precision("high")
    modules = base.build.load(expected=base.PINS)
    manifest = builder._private(None) / "build.json"
    receipt = json.loads(manifest.read_bytes(), object_pairs_hook=base.build._unique)
    builder.validate(receipt["receipt"], combo.ATTENTION_PINS)
    torch.manual_seed(42)
    stack = base.base.build(True)
    stack.blocks_per_ckpt = 1
    params = tuple(stack.parameters())
    require(len(params) == META["parameter_gradients"])
    calls = Counter()
    turbo.install(stack, "turbo", lambda name: calls.update([name]))
    nv.nvmlInit()
    try:
        device = base.power.assigned(nv, props.uuid)
        with tempfile.TemporaryDirectory() as root:
            kernel, machine = compile_backward(torch, Path(root))
            results = benchmark(
                kernel, (torch, stack, params, calls, modules), nv, device
            )
    finally:
        nv.nvmlShutdown()
    return validate(dict(**META, machine=machine, **results))


if __name__ == "__main__":
    signal.alarm(780)
    print(json.dumps(main(), allow_nan=False), flush=True)
