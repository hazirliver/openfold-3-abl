"""Check detached BF16 normalization at the 48 trunk attention bias inputs.

Only the stock result and stock gradient flow through training. Replay the
actual incoming gradient through two separate graphs, each with its own mean
and reciprocal standard deviation. Retain a detached input until the gradient
arrives. This observer synchronizes and must be excluded from timings.
"""

import hashlib
import math
from collections import Counter
from pathlib import Path

SITES = 48
LIMITS = dict(output=1e-4, input=1e-4, weight=1e-5, bias=1e-5)
NORM = "7f2e0adcfc7471e588d3d8a4e6899c3f69a07528f3610709373f3188fd484ec8"
BF16 = "199808ca39f00dfc8b15c32b65bf154ee0a8d84cd3916ba10460af82d849acd2"
PAIR = "cdb66c9553ef42b93835dec92f3e6dcf711dbf139a5a59aa1f2561216435af9f"
ATTENTION = "f5047e2841ec7088d939eb63c436649ef78130f8ba17ee64f7808466b9016e2e"
STOCK = "e39b9599c1711a232b7a52767732920e45e069dc37850192090c1f59440b3d79"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def counts(n):
    return dict(
        no_grad=n * SITES,
        forward=SITES,
        recompute=SITES,
        backward=SITES,
        rng_checks=(n + 3) * SITES,
        version_checks=(n + 3) * SITES,
    )


def validate(row, crop=768):
    n = row["recycles"]
    require(type(n) is int and 0 <= n <= 3, "recycle count")
    expected = dict(crop=768, device="cuda", sites=SITES, recycles=n, **counts(n))
    require(
        type(crop) is int
        and crop == 768
        and type(row) is dict
        and row.keys()
        == expected.keys() | {"relative_l2", "max_abs", "different", "passed"}
        and all(type(row[k]) is type(v) and row[k] == v for k, v in expected.items()),
        "attention bias coverage",
    )
    for field in ("relative_l2", "max_abs", "different"):
        require(
            type(row[field]) is dict and row[field].keys() == LIMITS.keys(),
            "unrecognized error norm",
        )
    for key in LIMITS:
        r, a, d = [row[k][key] for k in ("relative_l2", "max_abs", "different")]
        total = (n + 2) * SITES if key == "output" else SITES
        require(
            type(d) is int
            and 0 <= d <= total
            and all(
                type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in (r, a)
            )
            and (d == 0) == (r == 0) == (a == 0),
            "nonfinite or inconsistent comparison",
        )
    ok = all(row["relative_l2"][k] <= limit for k, limit in LIMITS.items())
    require(row["passed"] is ok, "wrong comparison decision")
    return row


def replay(stock, candidate, inputs, dy):
    """Evaluate public outputs and independent VJPs without touching parameter grads."""
    import torch

    result = []
    with torch.enable_grad(), torch.amp.autocast(dy.device.type, enabled=False):
        for function in (stock, candidate):
            local = tuple(x.detach().requires_grad_() for x in inputs)
            y = function(*local)
            require(y.dtype == dy.dtype and y.shape == dy.shape, "replay output")
            gradients = torch.autograd.grad(y, local, dy.detach(), create_graph=False)
            result.append(tuple(g.detach() for g in gradients))
    return result


def stock(x, w, b):
    import torch

    return torch.nn.functional.layer_norm(x.float(), (128,), w, b, 1e-5).to(x.dtype)


def _key(t):
    return (t.data_ptr(), t._version, t.shape, t.stride(), t.dtype, t.device)


class Tracker:
    def __init__(self, candidate, device, *, sites=SITES, size=768):
        self.candidate = candidate
        self.device = device
        self.sites = sites
        self.shape = (1, size, size, 128)
        self.calls = [Counter() for _ in range(sites)]
        self.errors = {k: [] for k in LIMITS}
        self.handles = []
        self.waiting = set()

    def compare(self, name, reference, trial):
        import torch

        require(
            reference.shape == trial.shape
            and reference.dtype == trial.dtype
            and reference.device == trial.device == self.device
            and reference.data_ptr() != trial.data_ptr(),
            "aliased bias replay",
        )
        base = reference.detach().float()
        diff = trial.detach().float() - base
        norm = torch.linalg.vector_norm(base)
        delta = torch.linalg.vector_norm(diff)
        # Nonzero error at a zero reference always fails.
        rel = torch.where(
            norm > 0, delta / norm, torch.where(delta == 0, delta, 1 + delta)
        )
        self.errors[name].append(torch.stack((rel, diff.abs().amax(), norm)))

    def checked(self, index, phase, data, function):
        import torch

        def rng():
            if self.device.type == "cuda":
                return torch.cuda.get_rng_state(self.device)
            return torch.random.get_rng_state()

        with torch.no_grad(), torch.amp.autocast(self.device.type, enabled=False):
            signature = tuple(map(_key, data))
            before = rng()
            function()
            require(torch.equal(before, rng()), "bias replay changed RNG")
            require(
                signature == tuple(map(_key, data)), "bias replay changed live tensors"
            )
        self.calls[index].update((phase, "rng_checks", "version_checks"))

    def observe(self, index, layer, inputs, y):
        import torch

        (x,) = inputs
        w, b = layer.weight, layer.bias
        require(
            x.shape == y.shape == self.shape
            and x.dtype == y.dtype == torch.bfloat16
            and x.device == y.device == self.device
            and x.is_contiguous()
            and y.is_contiguous()
            and x.data_ptr() != y.data_ptr()
            and all(
                t.shape == (128,)
                and t.dtype == torch.float32
                and t.requires_grad
                and t.device == self.device
                and t.is_contiguous()
                for t in (w, b)
            ),
            "live attention bias layout",
        )
        recompute = torch._C._current_graph_task_id() >= 0
        phase = (
            "recompute"
            if recompute
            else "forward"
            if torch.is_grad_enabled()
            else "no_grad"
        )
        args = tuple(t.detach() for t in (x, w, b))
        self.checked(
            index,
            phase,
            (x, w, b, y),
            lambda: self.compare("output", y, self.candidate(*args)),
        )
        if phase != "forward":
            return
        require(
            x.requires_grad and y.requires_grad and index not in self.waiting,
            "missing or duplicate live graph",
        )
        self.waiting.add(index)
        signature = tuple(map(_key, args))

        def gradient(dy):
            require(
                index in self.waiting
                and signature == tuple(map(_key, args))
                and dy.dtype == torch.bfloat16
                and dy.shape == self.shape
                and dy.device == self.device
                and dy.is_contiguous(),
                "changed replay data or upstream",
            )

            def run():
                control, trial = replay(stock, self.candidate, args, dy)
                for key, a, b in zip(
                    ("input", "weight", "bias"), control, trial, strict=True
                ):
                    self.compare(key, a, b)

            self.checked(index, "backward", (*args, dy), run)
            self.waiting.remove(index)
            # None preserves the original incoming gradient.

        self.handles.append(y.register_hook(gradient))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def close(self):
        import torch

        self.remove()
        n = self.calls[0]["no_grad"]
        require(
            not self.waiting
            and all(
                c == Counter({k: v // SITES for k, v in counts(n).items()})
                for c in self.calls
            ),
            "missing live site",
        )
        relative, absolute, different = {}, {}, {}
        for key, values in self.errors.items():
            require(
                len(values) == self.sites * (n + 2 if key == "output" else 1),
                "missing norm comparisons",
            )
            t = torch.stack(values)
            require(bool(torch.isfinite(t).all()), "nonfinite bias comparison")
            relative[key], absolute[key] = t[:, :2].amax(dim=0).tolist()
            different[key] = int(torch.count_nonzero(t[:, 1]).item())
        return dict(
            device=self.device.type,
            crop=self.shape[1],
            sites=self.sites,
            recycles=n,
            **{k: sum(c[k] for c in self.calls) for k in counts(n)},
            relative_l2=relative,
            max_abs=absolute,
            different=different,
            passed=all(relative[k] <= v for k, v in LIMITS.items()),
        )


def install(model, crop=768):
    from functools import partial

    import torch

    from openfold3.core.model.latent import pairformer
    from openfold3.core.model.layers import attention_pair_bias
    from openfold3.core.model.primitives import normalization
    from scripts.openbind.profiling import pair_norm_bf16, pair_norm_grad

    for module, digest in (
        (pairformer, PAIR),
        (attention_pair_bias, ATTENTION),
        (normalization, STOCK),
        (pair_norm_bf16, BF16),
        (pair_norm_grad, NORM),
    ):
        path = Path(module.__file__)
        require(
            path.resolve(strict=True) == path
            and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            "bias probe source",
        )
    device = torch.device("cuda", torch.cuda.current_device())
    stack = model.get_submodule("pairformer_stack")
    require(
        crop == 768
        and type(stack) is pairformer.PairFormerStack
        and stack.training
        and len(stack.blocks) == SITES
        and stack.blocks_per_ckpt == 1
        and stack.use_reentrant is False
        and pair_norm_bf16._h100(device),
        "wrong device or trunk",
    )

    # The existing layout check observes the real 156 backward calls. A
    # separate autograd class keeps the detached replay out of that count.
    fn = pair_norm_grad._PairNormGrad
    require(
        getattr(fn.backward, "_pair_grad_observer", False) is True,
        "existing live gradient check must remain enabled",
    )

    class Detached(torch.autograd.Function):
        forward = staticmethod(fn.forward)
        backward = staticmethod(fn.backward.__wrapped__)

    def candidate(x, w, b):
        pair_norm_bf16._validate(x, w, b, 1e-5)
        return Detached.apply(x, w, b, 1e-5)

    tracker = Tracker(candidate, device)
    seen = set()
    try:
        for i, block in enumerate(stack.blocks):
            module = block.attn_pair_bias
            norm = module.layer_norm_z
            require(
                type(block) is pairformer.PairFormerBlock
                and type(module) is attention_pair_bias.AttentionPairBias
                and type(norm) is normalization.LayerNorm
                and norm.training
                and norm.eps == 1e-5
                and norm.c_in == (128,)
                and id(norm) not in seen,
                "missing or repeated native normalization",
            )
            seen.add(id(norm))
            tracker.handles.append(
                norm.register_forward_hook(partial(tracker.observe, i))
            )
    except Exception:
        tracker.remove()
        raise
    return tracker
