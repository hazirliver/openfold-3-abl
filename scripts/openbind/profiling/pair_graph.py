"""Screen two CUDA Graphs for the last gradient-enabled 384-token pass.

Synthetic single-GPU data only. Run as a module in the isolated probe.
Keep the forward and backward separate so an upstream can arrive later.
Charge input, mask, output, incoming gradient and returned gradient copies.
"""

import json
import math
import sys
from statistics import median
from time import perf_counter

from scripts.openbind.profiling import check_pair_groups as base
from scripts.openbind.profiling import graph_dropout

ARMS = ("stock", "graphs")
ORDERS = (ARMS, ARMS[::-1]) + (ARMS, ARMS[::-1], ARMS[::-1], ARMS) * 4
DRAWS = (101, 102, 103, 104)
BASE = dict(
    crop=384,
    blocks=48,
    parameters=2736,
    stock_job=9219,
    updates=200,
    warmup=2,
    graphs=2,
    copies=2746,
    device="NVIDIA H100 80GB HBM3",
    torch="2.10.0+cu128",
    autocast="bfloat16",
    dropout=0.25,
)
TIMES = ("forward_host_ms", "forward_ms", "backward_ms", "wall_ms")


def require(value):
    if not value:
        raise ValueError("Invalid synthetic graph screen")


def exact(a, b):
    require(
        json.dumps(a, sort_keys=True, allow_nan=False)
        == json.dumps(b, sort_keys=True, allow_nan=False)
    )


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def summarize(rows, setup_ms, checks):
    timed = rows[BASE["warmup"] :]
    saved = [r["stock"]["wall_ms"] - r["graphs"]["wall_ms"] for r in timed]
    cost = setup_ms / BASE["updates"]
    median_net = median(saved) - cost
    phases = {arm: {k: median(r[arm][k] for r in timed) for k in TIMES} for arm in ARMS}
    orders = {
        arm: median(
            x for r, x in zip(timed, saved, strict=True) if r["order"][0] == arm
        )
        - cost
        for arm in ARMS
    }

    def worst(kind, part):
        return max(row[kind][part]["max_relative_l2"] for row in checks)

    envelope = all(
        worst("graphs", part) <= worst("repeat", part)
        for part in ("inputs", "parameters")
    )
    return dict(
        median_ms=phases,
        median_saved_ms=median(saved),
        setup_per_update_ms=cost,
        median_net_saved_ms=median_net,
        by_first_net_ms=orders,
        faster_pairs=sum(x > cost for x in saved),
        within_repeat_max=envelope,
        eligible=envelope and median_net >= 100 and min(orders.values()) > 0,
    )


def validate(data):
    fields = {
        "setup_ms",
        "mask_bytes",
        "graph_live_bytes",
        "peak_bytes",
        "coverage",
        "checks",
        "samples",
        "summary",
    }
    require(type(data) is dict and data.keys() == BASE.keys() | fields)
    exact({k: data[k] for k in BASE}, BASE)
    require(number(data["setup_ms"]) and 0 < data["setup_ms"] < 900000)
    for k in ("mask_bytes", "graph_live_bytes", "peak_bytes"):
        require(type(data[k]) is int and 0 < data[k] <= base.MAX_MIB * 2**20)
    require(data["mask_bytes"] <= data["graph_live_bytes"] <= data["peak_bytes"])
    coverage = data["coverage"]
    require(
        type(coverage) is dict
        and type(coverage.get("recompute")) is int
        and 144 <= coverage["recompute"] <= 192
    )
    exact(coverage, dict(blocks=48, forward=192, recompute=coverage["recompute"]))
    checks = data["checks"]
    require(type(checks) is list and len(checks) == len(DRAWS))
    for i, row in enumerate(checks):
        require(type(row) is dict and {"graphs", "repeat"} <= row.keys())
        exact(
            {k: v for k, v in row.items() if k not in ("graphs", "repeat")},
            dict(
                seed=DRAWS[i],
                valid_tokens=383 - i,
                rng_equal=True,
                inputs_unchanged=True,
                cueq_attention=192,
                cueq_multiply=192,
            ),
        )
        for key in ("graphs", "repeat"):
            values = row[key]
            require(
                type(values) is dict
                and values.keys() == {"outputs", "inputs", "parameters"}
            )
            for part, bound in (("outputs", 0), ("inputs", 2), ("parameters", 2736)):
                pair = values[part]
                require(
                    type(pair) is dict
                    and pair.keys() == {"different", "max_relative_l2"}
                )
                n, error = pair["different"], pair["max_relative_l2"]
                require(
                    type(n) is int
                    and 0 <= n <= bound
                    and number(error)
                    and error >= 0
                    and (n or error == 0)
                )
    rows = data["samples"]
    require(type(rows) is list and len(rows) == len(ORDERS))
    for i, r in enumerate(rows):
        require(type(r) is dict and r.keys() == {"order", "seed", *ARMS})
        exact([r["order"], r["seed"]], [list(ORDERS[i]), 201 + i])
        for key in ARMS:
            m = r[key]
            require(
                type(m) is dict
                and m.keys() == set(TIMES)
                and all(number(x) and 0 < x < 900000 for x in m.values())
                and m["forward_host_ms"] <= m["wall_ms"]
                and m["forward_ms"] + m["backward_ms"] <= m["wall_ms"] * 1.02 + 1
            )
    exact(data["summary"], summarize(rows, data["setup_ms"], checks))
    return data


def rng(torch):
    return (torch.get_rng_state(), torch.cuda.get_rng_state())


def same(torch, left, right):
    require(all(torch.equal(x, y) for x, y in zip(left, right, strict=True)))


class Replay:
    """One input shape and strictly alternating forward and backward."""

    def __init__(self, torch, stack, params):
        self.torch = torch
        self.ready = False
        self.data, self.upstream = base.draw(True, 97, 3)
        self.plan = graph_dropout.prepare(stack, self.data)
        self.fwd, self.bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        targets = (*self.data[:2], *params)

        # Warm up side-stream allocations, autograd and vendor libraries.
        for _ in range(3):
            self.plan.stage()
            before = rng(torch)
            with self.plan.override() as warm:
                out = base.forward(stack, self.data, "1")
                grads = torch.autograd.grad(out, targets, self.upstream)
            same(torch, before, rng(torch))
            del grads, out

        stream = torch.cuda.current_stream()
        self.plan.stage()
        before = rng(torch)
        with self.plan.override() as counts:
            with torch.cuda.graph(self.fwd, stream=stream):
                outputs = base.forward(stack, self.data, "1")
            with torch.cuda.graph(self.bwd, stream=stream, pool=self.fwd.pool()):
                self.grads = torch.autograd.grad(outputs, targets, self.upstream)
        self.outputs = tuple(t.detach() for t in outputs)
        self.coverage = counts
        exact(counts, warm)
        require(
            sum(map(len, (self.data, self.upstream, self.outputs, self.grads)))
            == BASE["copies"]
        )
        same(torch, before, rng(torch))
        # Include lazy instantiation and the initial launches in setup.
        self.fwd.replay()
        self.bwd.replay()
        torch.cuda.synchronize()
        same(torch, before, rng(torch))

    def _copy(self, target, source):
        with self.torch.no_grad():
            for a, b in zip(target, source, strict=True):
                require(
                    a.shape == b.shape
                    and a.stride() == b.stride()
                    and a.dtype == b.dtype
                    and a.device == b.device
                )
                a.copy_(b)

    def forward(self, data):
        require(not self.ready)
        self._copy(self.data, data)
        self.plan.stage()
        self.fwd.replay()
        self.ready = True
        return tuple(t.clone() for t in self.outputs)

    def backward(self, upstream):
        require(self.ready)
        self._copy(self.upstream, upstream)
        self.bwd.replay()
        self.ready = False
        return tuple(t.clone() for t in self.grads)


def check(torch, stack, params, replay, i, seed):
    data, upstream = base.draw(True, seed, i + 1)
    ref, state, dispatch = base.inspected(stack, data, upstream, params, "1", seed)
    require(all(torch.count_nonzero(t) for t in ref[:4]))
    repeat, after, again = base.inspected(stack, data, upstream, params, "1", seed)
    same(torch, state, after)
    exact(dispatch, again)
    stock = base.compare(ref, repeat)
    del repeat
    torch.manual_seed(seed)
    result = replay.forward(data)
    same(torch, state, rng(torch))
    gradients = replay.backward(upstream)
    same(torch, state, rng(torch))
    same(torch, (*data, *upstream), (*replay.data, *replay.upstream))
    graph = base.compare(ref, (*result, *gradients))
    require(stock["outputs"]["different"] == graph["outputs"]["different"] == 0)
    return dict(
        seed=seed,
        valid_tokens=383 - i,
        rng_equal=True,
        inputs_unchanged=True,
        **dispatch,
        repeat=stock,
        graphs=graph,
    )


def measure(torch, stack, params, replay):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for event in events:
        event.record()
    rows = []
    for i, order in enumerate(ORDERS):
        seed = 201 + i
        data, upstream = base.draw(True, seed, i + 1)
        targets = (*data[:2], *params)
        row = dict(seed=seed, order=list(order))
        states = []
        for k in order:
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            start = perf_counter()
            events[0].record()
            out = (
                base.forward(stack, data, "1") if k == "stock" else replay.forward(data)
            )
            submitted = perf_counter()
            events[1].record()
            if k == "stock":
                grads = torch.autograd.grad(out, targets, upstream)
            else:
                grads = replay.backward(upstream)
            events[2].record()
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            row[k] = dict(
                wall_ms=elapsed * 1000,
                forward_host_ms=(submitted - start) * 1000,
                forward_ms=events[0].elapsed_time(events[1]),
                backward_ms=events[1].elapsed_time(events[2]),
            )
            states.append(rng(torch))
            del out, grads
        same(torch, *states)
        rows.append(row)
    return rows


def run():
    import torch

    from openfold3.entry_points.import_utils import _configure_torch_backend

    _configure_torch_backend()
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    require(
        torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0)
    )
    require(
        str(torch.__version__) == BASE["torch"]
        and torch.cuda.get_device_name() == BASE["device"]
    )
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(base.MAX_MIB * 2**20 / total, 0)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        stack = base.build(True)
        params = tuple(stack.parameters())
        # Pay common library initialization once before timing extra setup.
        data, upstream = base.draw(True, 96, 2)
        out = base.forward(stack, data, "1")
        grads = torch.autograd.grad(out, (*data[:2], *params), upstream)
        del grads, out, data, upstream
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        start = perf_counter()
        replay = Replay(torch, stack, params)
        setup = 1000 * (perf_counter() - start)
        live = torch.cuda.memory_allocated() - before
        masks = sum(t.nbytes for t in replay.plan.buffers)
        checks = [
            check(torch, stack, params, replay, i, seed) for i, seed in enumerate(DRAWS)
        ]
        rows = measure(torch, stack, params, replay)
        peak = torch.cuda.max_memory_allocated()
        result = dict(
            **BASE,
            setup_ms=setup,
            mask_bytes=masks,
            graph_live_bytes=live,
            peak_bytes=peak,
            coverage=replay.coverage,
            checks=checks,
            samples=rows,
            summary=summarize(rows, setup, checks),
        )
        return validate(result)


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 1)
        print(json.dumps(run(), allow_nan=False))
    except Exception as error:
        tb = error.__traceback__
        while tb:
            source = tb.tb_frame.f_code.co_filename.rsplit("/", 1)[-1]
            if source in ("graph_dropout.py", "pair_graph.py", "check_pair_groups.py"):
                print(source, tb.tb_lineno, file=sys.stderr)
            tb = tb.tb_next
        sys.exit(f"Graph screen failed ({type(error).__name__})")
