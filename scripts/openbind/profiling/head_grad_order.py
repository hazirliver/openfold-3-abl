"""Observe the five shared-input edges on one detached attention replay.

Hook the actual producer of each contribution. Retain no graph in the
result. The diagnostic performs extra copies and is unsuitable for timing.
"""

from contextlib import ExitStack

from scripts.openbind.profiling.hopper_checks import require


def edge(output, x):
    """Locate the last autograd node on a projection's path to exactly x."""
    from torch.autograd.graph import get_gradient_edge

    target = get_gradient_edge(x)
    stack = [output.grad_fn]
    seen, hits = set(), []
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        require(len(seen) <= 16)
        for position, (parent, out) in enumerate(node.next_functions):
            if parent is target.node and out == target.output_nr:
                hits.append((node, position))
            elif parent is not None:
                stack.append(parent)
    require(len(hits) == 1)
    return hits[0]


class Order(ExitStack):
    """Use observe() at the five projection outputs of one detached replay."""

    def __init__(self):
        super().__init__()
        self.bound = set()
        self.values = {}
        self.source = None
        self.closed = False
        self.callback(self._finish)

    def _finish(self):
        self.closed = True
        self.values.clear()
        self.source = None

    def observe(self, name, x, y):
        import torch

        require(
            not self.closed
            and name in tuple("zqkvg")
            and name not in self.bound
            and x.requires_grad
            and y.requires_grad
            and x.dtype == y.dtype == torch.bfloat16
            and x.shape[-1] == 128
            and x.is_contiguous()
            and y.shape[:-1] == x.shape[:-1]
            and y.shape[-1] == (4 if name == "z" else 128)
            and (not self.bound or self.source is x)
        )
        node, position = edge(y, x)
        self.bound.add(name)
        self.source = x

        def capture(inputs, _outputs):
            value = inputs[position]
            require(
                not self.closed
                and name not in self.values
                and value.shape == x.shape
                and value.device == x.device
                and value.dtype == x.dtype
                and not value.requires_grad
            )
            # Autograd may reuse the first contribution as its in-place accumulator.
            self.values[name] = value.detach().clone()

        self.callback(node.register_hook(capture).remove)

    def compare(self, dx):
        """Check actual summation order and a separate QKV subtotal."""
        import torch

        require(
            not self.closed
            and self.bound == set("zqkvg") == self.values.keys()
            and dx.dtype == self.source.dtype
            and dx.shape == self.source.shape
            and dx.device == self.source.device
            and not dx.requires_grad
        )
        order = "".join(self.values)

        def fold(names):
            out = self.values[names[0]]
            for name in names[1:]:
                out = out + self.values[name]
            return out

        with torch.no_grad(), torch.autocast(dx.device.type, enabled=False):
            require(
                all(torch.isfinite(v).all().item() for v in (dx, *self.values.values()))
            )
            bits = dx.contiguous().view(torch.int16)
            require(torch.equal(fold(order).contiguous().view(torch.int16), bits))
            qkv = "".join(k for k in order if k in "qkv")
            require(order in ("g" + qkv + "z", "z" + qkv + "g"))
            merged = self.values[order[0]] + fold(qkv) + self.values[order[-1]]
            changed = int((merged.contiguous().view(torch.int16) != bits).sum().item())
        return dict(order=order, elements=dx.numel(), regrouped_differences=changed)
