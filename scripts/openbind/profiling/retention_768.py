"""Time the tuned 48-block synthetic stack with zero, one or three live blocks.

Keep instrumentation out of timing. A fourth independent traversal records
large PyTorch copies, plus the distinct storages saved by the last block.
"""

import json
import math
import signal
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from itertools import permutations
from statistics import median
from unittest.mock import patch

from scripts.openbind.profiling import tpf_stack_combo as combo
from scripts.openbind.profiling.tpf_stack import exact, require

base = combo.base
ARMS = ("0", "1", "3")
DESIGN = tuple(permutations(ARMS))
ORDERS = (ARMS, ARMS[::-1], *DESIGN, *reversed(DESIGN))
META = dict(
    crop=768,
    blocks=48,
    dropout=0.25,
    warmup=2,
    projections=base.PINS,
    attention=combo.ATTENTION_PINS,
    parameter_gradients=2736,
    max_mib=base.base.MAX_MIB,
)


def coverage(keep):
    require(str(keep) in ARMS)
    return dict(turbo_attention=192 - 2 * keep, turbo_trimul=192 - 2 * keep)


def run_blocks(original, keep, observe, blocks, args, blocks_per_ckpt, use_reentrant):
    require(len(blocks) == 48 and blocks_per_ckpt == 1 and use_reentrant is False)
    split = len(blocks) - keep
    result = original(blocks[:split], args=args, blocks_per_ckpt=1, use_reentrant=False)
    if not keep:
        return result
    with observe(result) if observe else nullcontext():
        return original(
            blocks[split:], args=result, blocks_per_ckpt=None, use_reentrant=False
        )


@contextmanager
def dispatch(stack, calls, modules, arm, observe=None):
    from functools import partial

    from openfold3.core.model.latent import pairformer

    keep = int(arm)
    expected = coverage(keep)
    wrapper = partial(run_blocks, pairformer.checkpoint_blocks, keep, observe)
    calls.clear()
    with ExitStack() as cleanup:
        cleanup.enter_context(patch.object(pairformer, "checkpoint_blocks", wrapper))
        hook = combo.attention.install(stack, joint=True)
        cleanup.callback(hook.remove)
        probe = base.route.install(stack, *modules, mode="joint")
        cleanup.callback(probe.remove)
        yield
        probe._active()
        counts = dict.fromkeys(base.route._counts(0, "joint"), 0)
        count = expected["turbo_attention"]
        counts.update(
            forward=count, outgoing=96 - keep, backward=96, joint_forward=count
        )
        exact(probe.counts, counts)
        p = hook.probe
        require(
            not (p.closed or p.failed or p.busy)
            and p._compare_call is hook.dispatch
            and not any(p.counts.values())
        )
        exact(
            hook.counts,
            dict(
                forward=count,
                backward=96,
                stock16_forward=0,
                stock16_backward=0,
                joint_forward=count,
                joint_backward=96,
            ),
        )
        exact(dict(calls), expected)


def check(torch, stack, params, calls, modules, i):
    seed = base.CHECKS[i]
    data, upstream = base.draw(torch, seed, i + 1)
    saved = [t.detach().clone() for t in (*data, *upstream)]
    row = dict(seed=seed)

    def rng():
        return torch.get_rng_state(), torch.cuda.get_rng_state()

    def same(xs, ys):
        require(all(torch.equal(x, y) for x, y in zip(xs, ys, strict=True)))

    with ExitStack() as cleanup:
        order = []
        for j, block in enumerate(stack.blocks):
            hook = block.register_forward_pre_hook(lambda *_, j=j: order.append(j))
            cleanup.callback(hook.remove)
        for name, arm in (("reference", "0"), ("repeat", "0"), ("1", "1"), ("3", "3")):
            order.clear()
            with dispatch(stack, calls, modules, arm):
                torch.manual_seed(seed)
                before = rng()
                with torch.autocast("cuda", torch.bfloat16):
                    out = stack(*data)
                after = rng()
                require(not torch.equal(before[1], after[1]))
                grad = torch.autograd.grad(out, (*data[:2], *params), upstream)
                require(order == [*range(48), *reversed(range(48 - int(arm)))])
                same(after, rng())
                same(saved, (*data, *upstream))
            values = (*[t.detach() for t in out], *grad)
            if name == "reference":
                reference, states = values, after
                require(all(torch.count_nonzero(t) for t in values[:4]))
            else:
                same(states, after)
                row[name] = base.base.compare(reference, values)
            del values, grad, out
    return dict(row, rng_equal=True, replay_verified=True, inputs_unchanged=True)


def layout(t):
    return tuple(t.shape), tuple(t.stride()), str(t.dtype), t.storage_offset()


def storage(t):
    return t.untyped_storage().data_ptr()


def observe(torch, stack, params, calls, modules):
    from torch.utils._python_dispatch import TorchDispatchMode

    data, upstream = base.draw(torch, 401, 1)
    copies = Counter()
    saved = Counter()
    sizes = {}
    phase = "forward"

    # Classify recompute by forward block execution during the backward pass.
    # Non-reentrant checkpoint can terminate a block with an early-stop exception.
    def enter(module, inputs):
        nonlocal phase
        if phase == "backward":
            phase = "replay"

    def leave(module, inputs, result):
        nonlocal phase
        if phase == "replay":
            phase = "backward"

    def capture(args):
        excluded = {storage(t) for t in (*args, *params)}

        def pack(t):
            key = storage(t)
            if key not in excluded and t.is_cuda and t.numel():
                fresh = key not in sizes
                size = t.untyped_storage().nbytes()
                require(size == sizes.setdefault(key, size))
                saved[layout(t), size, fresh] += 1
            return t.detach()

        return torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t)

    class Copies(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func in watched:
                src = args[1] if func == torch.ops.aten.copy_.default else args[0]
                if out.is_cuda and out.nbytes >= 64 * 2**20:
                    node = torch._C._current_autograd_node()
                    name = node.name() if node is not None else ""
                    copies[
                        phase,
                        name,
                        str(func),
                        layout(src),
                        layout(out),
                        storage(src) == storage(out),
                        out.nbytes,
                    ] += 1
            return out

    watched = {
        torch.ops.aten.copy_.default,
        torch.ops.aten.clone.default,
        torch.ops.aten._to_copy.default,
    }
    with ExitStack() as cleanup:
        for block in stack.blocks:
            cleanup.callback(block.register_forward_pre_hook(enter).remove)
            cleanup.callback(
                block.register_forward_hook(leave, always_call=True).remove
            )
        with dispatch(stack, calls, modules, "1", capture), Copies():
            torch.manual_seed(401)
            with torch.autocast("cuda", torch.bfloat16):
                out = stack(*data)
            phase = "backward"
            torch.autograd.grad(out, (*data[:2], *params), upstream)
    require(sizes and copies)
    return dict(
        saved_bytes=sum(sizes.values()),
        distinct_storages=len(sizes),
        saved_columns=["layout", "storage_bytes", "first", "count"],
        saved=[[*key, n] for key, n in saved.most_common()],
        copy_columns=[
            "phase",
            "node",
            "op",
            "source",
            "destination",
            "same_storage",
            "destination_bytes",
            "count",
        ],
        copies=[[*key, n] for key, n in copies.most_common()],
    )


def summarize(rows):
    rows = rows[META["warmup"] :]
    result = {}

    def peak(arm):
        return max(r[arm]["peak_mib"] for r in rows)

    for arm in ARMS:
        saved = [r["0"]["wall_ms"] - r[arm]["wall_ms"] for r in rows]
        extra = (peak(arm) - peak("0")) / 1024
        result[arm] = dict(
            **{k: median(r[arm][k] for r in rows) for k in base.TIMES},
            peak_mib=peak(arm),
            extra_gib=extra,
            saved_ms=median(saved),
            faster_pairs=sum(s > 0 for s in saved),
            ms_per_gib=median(saved) / extra if extra > 0 else None,
        )
    return result


def validate(row):
    exact({k: row[k] for k in META}, META)
    require(row.keys() == META.keys() | {"checks", "samples", "layout", "summary"})
    for c, seed in zip(row["checks"], base.CHECKS, strict=True):
        require(
            c["seed"] == seed
            and all(
                c[k] is True
                for k in ("rng_equal", "replay_verified", "inputs_unchanged")
            )
        )
        for arm in ("repeat", "1", "3"):
            for k, n in (("outputs", 0), ("inputs", 2), ("parameters", 2736)):
                v = c[arm][k]
                require(
                    0 <= v["different"] <= n
                    and 0 <= v["max_relative_l2"] < math.inf
                    and (v["different"] or v["max_relative_l2"] == 0)
                )
    for i, (order, r) in enumerate(zip(ORDERS, row["samples"], strict=True)):
        exact(r["order"], list(order))
        require(r["seed"] == 201 + i and r["valid_tokens"] == 767 - i)
        for arm in ARMS:
            s = r[arm]
            exact(s["dispatch"], coverage(int(arm)))
            require(
                s["limit_w"] == 700
                and 0 < s["peak_mib"] <= META["max_mib"]
                and all(0 < s[k] < 900000 for k in base.TIMES)
                and s["forward_ms"] + s["backward_ms"] <= 1.02 * s["wall_ms"] + 1
                and s["wall_ms"] < s["energy_ms"]
                and 0 < s["energy_mj"] <= 840 * s["energy_ms"]
            )
    layout = row["layout"]
    require(
        sum(n * b for _, b, f, n in layout["saved"] if f) == layout["saved_bytes"] > 0
    )
    require(
        sum(n for _, _, f, n in layout["saved"] if f) == layout["distinct_storages"] > 0
    )
    require({r[0] for r in layout["copies"]} == {"forward", "backward", "replay"})
    exact(row["summary"], summarize(row["samples"]))
    return row


def run():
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
    args = (torch, stack, params, calls, modules)
    nv.nvmlInit()
    try:
        device = base.power.assigned(nv, props.uuid)
        checks = [check(*args, i) for i in range(len(base.CHECKS))]
        with patch.multiple(base, dispatch=dispatch, ORDERS=ORDERS):
            rows = base.timed(*args, nv, device)
        measurement = observe(*args)
    finally:
        nv.nvmlShutdown()
    return validate(
        dict(
            **META,
            checks=checks,
            samples=rows,
            layout=measurement,
            summary=summarize(rows),
        )
    )


if __name__ == "__main__":
    signal.alarm(720)
    print(json.dumps(run(), allow_nan=False), flush=True)
