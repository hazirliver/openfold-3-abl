"""One-batch, instance-local observation of the eight proposed BMM sites.

Install on the model before forward. Call close() after backward and remove()
on abort. Only strided tensor metadata is retained. The forward observer
surrounds each selected projection combiner. The backward observer spans
the associated BmmBackward0 node, including only operations in that node's
execution context. Neither observer reads saved tensors or replaces operands.

Counts describe aten.bmm dispatch after autocast, not backend CUDA launches.
validate() checks the receipt and returns its summary, even when the observed
calls differ from the synthetic 9388 hypothesis. No torch import is required
for validation.
"""

from collections import Counter
from contextlib import ExitStack
from functools import wraps
from threading import get_ident
from unittest.mock import patch

STACK = "aux_heads.pairformer_embedding.pairformer_stack"
SITES = ("tri_mul_out", "tri_mul_in")
PHASES = ("forward", "recompute", "backward", "no_grad")
DTYPES = ("float32", "bfloat16", "float16", "float64", "other")
VIEWS = {
    "PermuteBackward0",
    "ViewBackward0",
    "ReshapeAliasBackward0",
    "UnsafeViewBackward0",
    "TransposeBackward0",
    "AliasBackward0",
}


def require(ok):
    if not ok:
        raise ValueError("Invalid BMM observation")


def fields(row, keys):
    require(type(row) is dict and row.keys() == set(keys))


def layout(tensor):
    dtype = str(tensor.dtype).removeprefix("torch.")
    return dict(
        shape=list(tensor.shape),
        stride=list(tensor.stride()),
        dtype=dtype if dtype in DTYPES else "other",
    )


def check_layout(value):
    fields(value, ("shape", "stride", "dtype"))
    shape, stride = value["shape"], value["stride"]
    require(value["dtype"] in DTYPES and type(shape) is list and type(stride) is list)
    require(0 < len(shape) == len(stride) <= 8)
    require(all(type(n) is int and 0 <= n < 2**53 for n in shape + stride))


def visit(phase):
    return dict(phase=phase, calls=[], hooked=False, upstream=None)


def assess(records, crop):
    """Count calls and classify deviations per site, not per tensor."""
    counts = dict.fromkeys(PHASES, 0)
    deviations = Counter()
    matched = 0
    require(type(crop) is int and 1 <= crop <= 4096)
    require(type(records) is list and len(records) == 8)
    normal, transpose = [1, crop * 128, 128], [1, 128, crop * 128]
    dense = [crop * crop, crop, 1]
    shape = [128, crop, crop]
    for i, record in enumerate(records):
        fields(record, ("block", "swapped", "visits"))
        swapped = bool(i % 2)
        require(record["swapped"] is swapped)
        require(type(record["block"]) is int and record["block"] == i // 2)
        visits = record["visits"]
        require(type(visits) is list and len(visits) <= 64)
        left, right = (transpose, normal) if swapped else (normal, transpose)
        forward = [(left, right, dense)]
        expected = dict(
            forward=forward,
            recompute=forward,
            backward=[(right, normal, dense), (normal, left, dense)],
            no_grad=[],
        )
        errors = set()
        visited = Counter()
        for v in visits:
            fields(v, ("phase", "calls", "hooked", "upstream"))
            phase, calls = v["phase"], v["calls"]
            require(phase in PHASES and type(calls) is list and len(calls) <= 64)
            require(type(v["hooked"]) is bool)
            visited[phase] += 1
            counts[phase] += len(calls)
            if phase == "forward":
                if not v["hooked"]:
                    errors.add("unhooked")
            else:
                require(not v["hooked"])
            if phase == "backward":
                if v["upstream"] is not None:
                    check_layout(v["upstream"])
                if v["upstream"] != dict(shape=shape, stride=normal, dtype="float32"):
                    errors.add("upstream")
            else:
                require(v["upstream"] is None)
            if len(calls) != len(expected[phase]):
                errors.add(phase + "_calls")
            for j, call in enumerate(calls):
                require(type(call) is list and len(call) == 3)
                for arg, meta in enumerate(call):
                    check_layout(meta)
                    if meta["shape"] != shape:
                        errors.add("shape")
                    dtype = "bfloat16" if phase == "backward" else "float32"
                    if meta["dtype"] != dtype:
                        errors.add("dtype")
                    if (
                        j < len(expected[phase])
                        and meta["stride"] != expected[phase][j][arg]
                    ):
                        errors.add("stride")
        for phase in PHASES:
            if visited[phase] != int(phase != "no_grad"):
                errors.add(phase + "_visits")
        deviations.update(sorted(errors))
        matched += int(not errors)
    return dict(
        sites=len(records),
        matched_sites=matched,
        matches=matched == len(records),
        **counts,
        deviations=dict(deviations),
    )


def validate(row, crop=768):
    fields(row, ("version", "crop", "sites", "summary"))
    require(type(row["version"]) is int and row["version"] == 1)
    require(type(row["crop"]) is int and row["crop"] == crop)
    summary = assess(row["sites"], crop)
    fields(row["summary"], summary)
    for k, expected in summary.items():
        value = row["summary"][k]
        require(type(value) is type(expected) and value == expected)
    require(all(type(v) is int for v in row["summary"]["deviations"].values()))
    return summary


def _mode(record):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    def context():
        node = torch._C._current_autograd_node()
        return (
            torch._C._current_graph_task_id(),
            node._sequence_nr() if node is not None else None,
            torch.is_grad_enabled(),
        )

    # Reentrant execution can unpack a checkpoint from inside BmmBackward0.
    # Only the inner forward scope should see the recomputed BMM.
    owner = context()

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.bmm.default and owner == context():
                record["calls"].append([layout(t) for t in (*args, result)])
            return result

    return Observe()


def _node(output):
    """Only follow the single-output views of this operation to its own BMM."""
    node = output.grad_fn
    for _ in range(12):
        if node is None:
            break
        if node.name() == "BmmBackward0":
            return node
        if node.name() not in VIEWS or len(node.next_functions) != 1:
            break
        node = node.next_functions[0][0]
    return None


class _Tracker:
    def __init__(self, crop):
        self.crop = crop
        self.sites = []
        self.hooks = ExitStack()
        self.active = {}

    def watch_backward(self, node, visits):
        # The removable handles keep weak references to callback tables.
        # Neither closure captures the node, its operands or its output.
        key = object()

        def before(grads):
            require(key not in self.active and len(grads) == 1)
            v = visit("backward")
            visits.append(v)
            if grads[0] is not None:
                v["upstream"] = layout(grads[0])
            mode = _mode(v)
            mode.__enter__()
            self.active[key] = (get_ident(), mode)

        def after(grad_inputs, grad_outputs):
            self._exit(key)

        self.hooks.callback(node.register_prehook(before).remove)
        self.hooks.callback(node.register_hook(after).remove)

    def _exit(self, key):
        from torch.utils._python_dispatch import _get_current_dispatch_mode

        thread, mode = self.active[key]
        require(get_ident() == thread and _get_current_dispatch_mode() is mode)
        mode.__exit__(None, None, None)
        del self.active[key]

    def watch(self, block, swapped, layer):
        import torch

        original = layer._combine_projections
        require(callable(original) and layer._outgoing is (not swapped))
        visits = []
        self.sites.append(dict(block=block, swapped=swapped, visits=visits))

        @wraps(original)
        def wrapped(*args, **kwargs):
            if not torch.is_grad_enabled():
                phase = "no_grad"
            elif torch._C._current_graph_task_id() >= 0:
                phase = "recompute"
            else:
                phase = "forward"
            v = visit(phase)
            visits.append(v)
            with _mode(v):
                result = original(*args, **kwargs)
            if phase == "forward" and len(v["calls"]) == 1:
                node = _node(result)
                if node is not None:
                    self.watch_backward(node, visits)
                    v["hooked"] = True
            return result

        self.hooks.enter_context(patch.object(layer, "_combine_projections", wrapped))

    def remove(self):
        """Restore every instance. Never continue after an aborted engine task."""
        self.hooks.close()
        for key in reversed(list(self.active)):
            self._exit(key)

    def close(self):
        incomplete = bool(self.active)
        self.remove()
        require(not incomplete)
        row = dict(
            version=1,
            crop=self.crop,
            sites=self.sites,
            summary=assess(self.sites, self.crop),
        )
        validate(row, self.crop)
        return row


def install(model, crop=768):
    """Attach to the four selected blocks only. A bypass is a valid observation."""
    require(type(crop) is int and 1 <= crop <= 4096)
    blocks = model.get_submodule(STACK).blocks
    require(len(blocks) == 4)
    tracker = _Tracker(crop)
    seen = set()
    try:
        for i, block in enumerate(blocks):
            for index, name in enumerate(SITES):
                layer = getattr(block.pair_stack, name)
                require(id(layer) not in seen)
                seen.add(id(layer))
                tracker.watch(i, bool(index), layer)
    except BaseException:
        tracker.remove()
        raise
    return tracker
