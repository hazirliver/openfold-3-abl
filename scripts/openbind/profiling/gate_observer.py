"""One-update layout census for 52 large pair gates, including checkpoint replay.

Install before forward and close after backward. The only intercepted operations
are the selected gates' ATen SiLU and product calls and their own autograd nodes.
Each operand is [layout index, site-local storage number]. Weak storage handles
distinguish new allocations from old buffers at recycled addresses. They retain
no tensor data. The receipt contains no addresses or raw device identifiers.

A match establishes the observed dense BF16 operator chain, including dy and
the actual saved operands consumed in backward. Distinct storage within this
chain does not establish exclusive ownership for in-place writes. A CUDA grid
attribution needs a separate trace. This instrumentation is unsuitable for timing.
"""

import json
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from threading import get_ident
from unittest.mock import patch

STACKS = (("msa_module", 4), ("pairformer_stack", 48))
SITES = sum(n for _, n in STACKS)
FORWARD = ("no_grad", "forward", "recompute")
BACKWARD = ("mul_grad", "silu_grad")
ARITY = {"silu": 1, "mul": 2, "silu_backward": 2}
DTYPES = ("bfloat16", "float32", "float16", "float64", "other")


def require(ok):
    if not ok:
        raise ValueError("Invalid SiLU product observation")


def _fields(row, keys):
    require(type(row) is dict and row.keys() == set(keys))


def _layout_errors(layout, crop):
    _fields(
        layout, ("shape", "stride", "dtype", "device", "offset", "full", "aligned16")
    )
    shape, stride = layout["shape"], layout["stride"]
    require(
        type(shape) is list
        and type(stride) is list
        and 0 <= len(shape) == len(stride) <= 8
        and all(
            type(n) is int and 0 <= n < 2**53
            for n in [*shape, *stride, layout["offset"]]
        )
        and layout["dtype"] in DTYPES
        and layout["device"] in ("cpu", "cuda", "other")
        and type(layout["full"]) is bool
        and type(layout["aligned16"]) is bool
    )
    expected = dict(
        shape=[1, crop, crop, 512],
        stride=[crop * crop * 512, crop * 512, 512, 1],
        dtype="bfloat16",
        offset=0,
        full=True,
        aligned16=True,
    )
    return {k for k, v in expected.items() if layout[k] != v}


def _forward(v, errors):
    calls = v["calls"]
    if [c[0] for c in calls] != ["silu", "mul"] or len(v["outputs"]) != 1:
        errors.add(v["phase"] + "_chain")
        return None
    (_, a, s), (_, left, b, y) = calls
    if s != left or v["outputs"] != [y]:
        errors.add("product_lineage")
    if len({ref[1] for ref in [v["input"], a, s, b, y]}) != 5:
        errors.add("alias")
    return a, s, b


def _backward(mul, silu, operands, errors):
    if (
        [c[0] for c in mul["calls"]] != ["mul", "mul"]
        or [c[0] for c in silu["calls"]] != ["silu_backward"]
        or len(mul["outputs"]) != 2
        or len(silu["outputs"]) != 1
        or None in mul["outputs"]
    ):
        errors.add("backward_chain")
        return
    dy = mul["input"]
    ds, db = mul["outputs"]
    ((_, incoming, a, da),) = silu["calls"]
    if incoming != ds or silu["input"] != ds or silu["outputs"] != [da]:
        errors.add("silu_gradient")
    if operands is None:
        return
    saved_a, s, b = operands
    if len({a[1], b[1], dy[1]}) != 3:
        errors.add("alias")
    if a != saved_a:
        errors.add("saved_input")
    for other, result in ((b, ds), (s, db)):
        if not any(
            (x, y) in ((dy, other), (other, dy)) and z == result
            for _, x, y, z in mul["calls"]
        ):
            errors.add("product_gradient")


def assess(sites, layouts, crop):
    """Rebuild counts from dispatches, preserving valid counterexamples."""
    require(type(crop) is int and 1 <= crop <= 4096)
    require(type(sites) is list and len(sites) == SITES)
    require(type(layouts) is list and len(layouts) <= 1024)
    defects = [_layout_errors(layout, crop) for layout in layouts]
    used = set()
    operations = {p: dict.fromkeys(ARITY, 0) for p in (*FORWARD, "backward")}
    totals, deviations = Counter(), Counter()
    devices = {layout["device"] for layout in layouts}
    device = next(iter(devices)) if len(devices) == 1 else "mixed" if devices else None
    failures = []
    observed = Counter()
    for visits in sites:
        require(type(visits) is list and len(visits) <= 32)
        errors = set()
        storage = set()
        phases = {p: [] for p in (*FORWARD, *BACKWARD)}
        for v in visits:
            _fields(v, ("phase", "input", "outputs", "calls"))
            phase, calls, outputs = v["phase"], v["calls"], v["outputs"]
            require(type(phase) is str and phase in phases)
            require(type(calls) is list and len(calls) <= 32)
            require(type(outputs) is list and len(outputs) <= 2)
            phases[phase].append(v)
            totals[phase] += 1
            refs = [v["input"], *outputs]
            for c in calls:
                require(type(c) is list and c and type(c[0]) is str and c[0] in ARITY)
                require(len(c) == ARITY[c[0]] + 2)
                operations[phase if phase in FORWARD else "backward"][c[0]] += 1
                refs.extend(c[1:])
            for i, ref in enumerate(refs):
                if ref is None and 1 <= i <= len(outputs) and phase in BACKWARD:
                    errors.add("missing_gradient")
                    continue
                require(type(ref) is list and len(ref) == 2)
                lid, sid = ref
                require(type(lid) is int and 0 <= lid < len(layouts))
                require(type(sid) is int and 0 <= sid < 4096)
                used.add(lid)
                storage.add(sid)
                if i or phase in BACKWARD:
                    errors.update(defects[lid])
        require(storage == set(range(len(storage))))
        count = len(phases["no_grad"])
        if visits:
            observed[count] += 1
        for p in ("forward", "recompute", *BACKWARD):
            if len(phases[p]) != 1:
                errors.add(p + "_visits")
        if [v["phase"] for v in visits if v["phase"] in FORWARD] != (
            ["no_grad"] * count + ["forward", "recompute"]
        ):
            errors.add("order")
        operands = {}
        for phase in FORWARD:
            for v in phases[phase]:
                operands[phase] = _forward(v, errors)
        if len(phases["mul_grad"]) == len(phases["silu_grad"]) == 1:
            mul = phases["mul_grad"][0]
            for p in ("forward", "recompute"):
                if operands.get(p) and any(
                    ref[1] == mul["input"][1] for ref in operands[p]
                ):
                    errors.add("alias")
            _backward(mul, phases["silu_grad"][0], operands.get("recompute"), errors)
        failures.append((count, errors))
    recycles = observed.most_common(1)[0][0] if observed else None
    for count, errors in failures:
        if count != recycles or count not in range(4):
            errors.add("recycle_count")
        if device not in ("cpu", "cuda"):
            errors.add("device")
        if errors:
            deviations.update(sorted(errors))
            totals["failed_sites"] += 1
    require(used == set(range(len(layouts))))
    return dict(
        sites=SITES,
        matched_sites=SITES - totals["failed_sites"],
        matches=not deviations,
        device=device,
        recycles=recycles if not deviations["recycle_count"] else None,
        no_grad=totals["no_grad"],
        forward=totals["forward"],
        recompute=totals["recompute"],
        backward=totals["mul_grad"],
        operations=operations,
        deviations=dict(deviations),
    )


def validate(row, crop=768):
    _fields(row, ("version", "crop", "sites", "layouts", "summary"))
    require(type(row["version"]) is int and row["version"] == 1)
    require(type(row["crop"]) is int and row["crop"] == crop)
    summary = assess(row["sites"], row["layouts"], crop)
    require(
        json.dumps(row["summary"], sort_keys=True, allow_nan=False)
        == json.dumps(summary, sort_keys=True)
    )
    return summary


def _mode(visit, ref):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    def context():
        node = torch._C._current_autograd_node()
        return (
            torch._C._current_graph_task_id(),
            node._sequence_nr() if node is not None else None,
            torch.is_grad_enabled(),
        )

    # Checkpoint unpacking may re-enter the forward inside either node.
    # Its forward observer alone should record these operations.
    owner = context()
    names = {
        torch.ops.aten.silu.default: "silu",
        torch.ops.aten.mul.Tensor: "mul",
        torch.ops.aten.silu_backward.default: "silu_backward",
    }

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func in names and context() == owner and all(map(torch.is_tensor, args)):
                visit["calls"].append([names[func], *map(ref, args), ref(result)])
            return result

    return Observe()


class _Tracker:
    def __init__(self, crop):
        self.crop = crop
        self.hooks = ExitStack()
        self.active = {}
        self.sites = []
        self.layouts = []

    def _exit(self, key):
        from torch.utils._python_dispatch import _get_current_dispatch_mode

        thread, mode, visit = self.active[key]
        require(thread == get_ident() and _get_current_dispatch_mode() is mode)
        mode.__exit__(None, None, None)
        del self.active[key]
        return visit

    def _node(self, node, phase, visits, ref):
        # Handles refer weakly to the autograd hook tables. The callbacks
        # never close over a tensor, the node, or a bound module method.
        key = object()

        def before(grads):
            require(key not in self.active and len(grads) == 1)
            visit = dict(phase=phase, input=ref(grads[0]), outputs=[], calls=[])
            visits.append(visit)
            mode = _mode(visit, ref)
            mode.__enter__()
            self.active[key] = (get_ident(), mode, visit)

        def after(grad_inputs, grad_outputs):
            visit = self._exit(key)
            visit["outputs"] = [ref(t) if t is not None else None for t in grad_inputs]

        self.hooks.callback(node.register_prehook(before).remove)
        self.hooks.callback(node.register_hook(after).remove)

    def watch(self, layer):
        import torch
        from torch.multiprocessing.reductions import StorageWeakRef

        original = layer.forward
        require(not getattr(original, "_gate_observer", False))
        visits = []
        self.sites.append(visits)
        slots = {}
        self.hooks.callback(slots.clear)

        def ref(t):
            storage = t.untyped_storage()
            dtype = str(t.dtype).removeprefix("torch.")
            device = t.device.type
            layout = dict(
                shape=list(t.shape),
                stride=list(t.stride()),
                dtype=dtype if dtype in DTYPES else "other",
                device=device if device in ("cpu", "cuda") else "other",
                offset=t.storage_offset(),
                full=storage.nbytes() == t.numel() * t.element_size(),
                aligned16=t.data_ptr() % 16 == 0,
            )
            if layout not in self.layouts:
                self.layouts.append(layout)
            token = StorageWeakRef(storage)
            return [self.layouts.index(layout), slots.setdefault(token, len(slots))]

        @wraps(original)
        def wrapped(x, *args, **kwargs):
            if not torch.is_grad_enabled():
                phase = "no_grad"
            elif torch._C._current_graph_task_id() >= 0:
                phase = "recompute"
            else:
                phase = "forward"
            visit = dict(phase=phase, input=ref(x), outputs=[], calls=[])
            visits.append(visit)
            with _mode(visit, ref):
                result = original(x, *args, **kwargs)
            visit["outputs"] = [ref(result)]
            if phase == "forward":
                node = result.grad_fn
                if node is not None and node.name() == "MulBackward0":
                    self._node(node, "mul_grad", visits, ref)
                    left = node.next_functions[0][0]
                    if left is not None and left.name() == "SiluBackward0":
                        self._node(left, "silu_grad", visits, ref)
            return result

        wrapped._gate_observer = True
        self.hooks.enter_context(patch.object(layer, "forward", wrapped))

    def remove(self):
        self.hooks.close()
        for key in reversed(list(self.active)):
            self._exit(key)

    def close(self):
        complete = not self.active
        self.remove()
        require(complete)
        return dict(
            version=1,
            crop=self.crop,
            layouts=self.layouts,
            sites=self.sites,
            summary=assess(self.sites, self.layouts, self.crop),
        )


def install(model, crop=768):
    """Observe the four MSA pair updates then 48 trunk updates in block order."""
    require(type(crop) is int and 1 <= crop <= 4096)
    tracker = _Tracker(crop)
    try:
        for path, count in STACKS:
            blocks = model.get_submodule(path).blocks
            require(len(blocks) == count)
            for block in blocks:
                tracker.watch(block.pair_stack.pair_transition.swiglu)
    except BaseException:
        tracker.remove()
        raise
    return tracker
