"""Profile only the reused two-sample expression in an isolated training rank.

Export TORCHINDUCTOR_COMPILE_THREADS=2 before starting Python. Install before
the first candidate forward, save finish_step(step) after each backward, and
remove in a finally block. Only smoke mode attaches hooks or runs eager math.
The receipt validator has no PyTorch dependency.
"""

import math
import os

_BACKEND = "inductor"
_ERRORS = ("loss_max_abs", "loss_l2", "grad_max_abs", "grad_l2")
_active = None


def validate(rows, rank, *, smoke=True, heights=None):
    """Require consecutive steps, one graph and 32 dispatches per update.

    Return the ordered heights for optional comparison with independent
    rank-local shape evidence. A prefix can never qualify as a clean run.
    """
    length = 5 if smoke else 200
    if (
        type(rank) is not int
        or rank < 0
        or type(smoke) is not bool
        or type(rows) is not list
        or len(rows) != length
    ):
        raise ValueError("Incomplete compiled chunk receipts")
    observed = []
    for step, row in enumerate(rows, 201):
        expected = dict(
            rank=rank,
            step=step,
            calls=32,
            graphs=1,
            backend="inductor",
            threads=2,
            smoke=smoke,
        )
        fields = {*expected, "height"}
        if smoke:
            expected.update(sampled=1, rng_equal=True, within_tolerance=True)
            fields = {*expected, "height", *_ERRORS}
        if (
            type(row) is not dict
            or row.keys() != fields
            or any(
                type(row[k]) is not type(v) or row[k] != v for k, v in expected.items()
            )
            or type(row["height"]) is not int
            or row["height"] <= 0
            or smoke
            and any(
                type(row[k]) is not float
                or not math.isfinite(row[k])
                or not 0 <= row[k] <= 1e-5
                for k in _ERRORS
            )
        ):
            raise ValueError(f"Invalid compiled chunk receipt at update {step}")
        observed.append(row["height"])
    if heights is not None:
        expected_heights = list(heights)
        if (
            any(type(h) is not int for h in expected_heights)
            or observed != expected_heights
        ):
            raise ValueError("Compiled chunk heights do not match")
    return observed


def _rng(device):
    import torch

    states = [torch.get_rng_state()]
    if device.type == "cuda":
        states.append(torch.cuda.get_rng_state(device))
    return tuple(bytes(s.tolist()) for s in states)


def _errors(expected, actual):
    import torch

    # Match check_loss_compile.errors, including the exact zero requirement.
    result = {}
    for name, a, b in zip(("loss", "grad"), expected, actual, strict=True):
        if (
            (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device)
            or not torch.isfinite(a).all()
            or not torch.isfinite(b).all()
        ):
            raise ValueError("Invalid compiled chunk output or gradient")
        delta = b.double() - a.double()
        norm = a.double().norm().item()
        if norm == 0 and delta.ne(0).any():
            raise ValueError("Nonzero value for a zero reference")
        result[name + "_max_abs"] = delta.abs().max().item()
        result[name + "_l2"] = delta.norm().item() / (norm or 1.0)
    return dict(within_tolerance=max(result.values()) <= 1e-5, **result)


class _Sample:
    """Observe the real first chunk, without backward inside a checkpoint."""

    def __init__(self, x, reference, eps):
        self.x = x.detach()
        self.reference = reference
        self.eps = eps
        self.versions = self._versions()
        self.before = _rng(x.device)
        self.handles = []
        self.grads = {}

    def _versions(self):
        return tuple(t._version for t in (self.x, *self.reference))

    def observe(self, x, output):
        if _rng(x.device) != self.before:
            raise ValueError("Compiled expression changed RNG state")
        self.output = output.detach().clone()

        def capture(name):
            def hook(grad):
                if name in self.grads:
                    raise ValueError("Repeated chunk gradient hook")
                self.grads[name] = grad.detach().clone()

            return hook

        self.handles.append(output.register_hook(capture("upstream")))
        self.handles.append(x.register_hook(capture("input")))

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def compare(self, expression):
        import torch

        self.remove()
        if (
            self.grads.keys() != {"upstream", "input"}
            or not torch.isfinite(self.grads["upstream"]).all()
            or self._versions() != self.versions
        ):
            raise ValueError("Missing chunk gradients or mutated inputs")
        # A fresh leaf aliases exactly the same storage. Use the live incoming
        # gradient and never backpropagate through the training graph again.
        before = _rng(self.x.device)
        with torch.enable_grad(), torch.autocast(self.x.device.type, enabled=False):
            x = self.x.detach().requires_grad_()
            eager = expression(x, reference=self.reference, eps=self.eps)
            (grad,) = torch.autograd.grad(eager, (x,), self.grads["upstream"])
        if _rng(x.device) != before or self._versions() != self.versions:
            raise ValueError("Eager chunk check changed inputs or RNG state")
        result = _errors((eager.detach(), grad), (self.output, self.grads["input"]))
        return dict(sampled=1, rng_equal=True, **result)


class _Tracker:
    def __init__(self, rank, smoke):
        self.rank, self.smoke = rank, smoke
        self.backend = _BACKEND
        self.next_step = 201
        self.graphs = self.calls = 0
        self.height = self.expression = self.sample = None

    def _bind(self, expression):
        import torch
        from torch._dynamo.backends.registry import lookup_backend
        from torch._inductor import config

        self.threads = config.compile_threads
        if self.threads != 2:
            raise RuntimeError("Inductor initialized with the wrong thread count")
        compile_graph = lookup_backend(self.backend)

        def counted(gm, example_inputs):
            self.graphs += 1
            if self.graphs != 1:
                raise RuntimeError("Unexpected chunk recompilation")
            return compile_graph(gm, example_inputs)

        self.body = torch.compile(
            expression, fullgraph=True, dynamic=True, backend=counted
        )
        self.expression = expression

    def call(self, expression, x, reference, eps):
        if self.expression is None:
            self._bind(expression)
        if self.expression is not expression:
            raise RuntimeError("Compiled expression changed")
        if not self.calls:
            self.height = x.shape[-2]
        elif self.height != x.shape[-2]:
            raise RuntimeError("Unexpected chunk height within one update")
        # Count before entering the body. Non-reentrant checkpointing may
        # stop recomputation before a Python return.
        self.calls += 1
        if self.smoke and self.calls == 1:
            self.sample = _Sample(x, reference, eps)
            output = self.body(x, reference=reference, eps=eps)
            self.sample.observe(x, output)
            return output
        return self.body(x, reference=reference, eps=eps)

    def finish_step(self, step):
        if (
            _active is not self
            or type(step) is not int
            or step != self.next_step
            or step > (205 if self.smoke else 400)
            or self.graphs != 1
            or self.calls != 32
        ):
            raise ValueError("Expected one graph and 32 calls per consecutive update")
        row = dict(
            rank=self.rank,
            step=step,
            calls=self.calls,
            graphs=self.graphs,
            height=self.height,
            backend=self.backend,
            threads=self.threads,
            smoke=self.smoke,
        )
        if self.smoke:
            row.update(self.sample.compare(self.expression))
            self.sample = None
        self.calls = 0
        self.next_step += 1
        return row

    def remove(self):
        global _active
        if _active is self:
            if self.sample is not None:
                self.sample.remove()
                self.sample = None
            _active = None


def install(rank, *, smoke=False):
    """Start counting in a candidate rank. The first supported call binds Dynamo."""
    global _active
    if os.environ.get("TORCHINDUCTOR_COMPILE_THREADS") != "2":
        raise RuntimeError(
            "Export TORCHINDUCTOR_COMPILE_THREADS=2 before Python starts"
        )
    if type(rank) is not int or rank < 0 or type(smoke) is not bool:
        raise ValueError("Invalid rank or compiled chunk mode")
    if _active is not None:
        raise RuntimeError("Chunk tracker already installed")
    _active = _Tracker(rank, smoke)
    return _active


def dispatch(expression, x, *, reference, eps):
    """Called only from the guarded branch of the isolated reuse overlay."""
    if _active is None:
        raise RuntimeError("Missing candidate chunk tracker")
    return _active.call(expression, x, reference, eps)
