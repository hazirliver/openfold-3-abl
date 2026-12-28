"""One-update, diagnostic-only comparison of the 9553 H100 kernels.

Intercept the two out-parameter functions inside the wheel, after packing,
device selection and workspace planning. Only stock tensors leave the calls.
The candidate sees the same read-only operands and separate poisoned buffers.
Checks synchronize, so this mode provides no timing evidence.
"""

import hashlib
from contextlib import ExitStack, contextmanager
from functools import lru_cache, partial
from inspect import isbuiltin
from pathlib import Path
from unittest.mock import patch

FORWARD = "turbopairformer_triangle_forward_shadow_out"
BACKWARD = "turbopairformer_triangle_sr_backward_out"
PLAIN = "turbopairformer_triangle_forward_out"
PINS = (
    "203a8485e0ba928a8640673a00013de0be09d25b471cacfa572a520942561448",
    "b372c266f76cace790fa12a849f5e1768bc7c6c2769f9707dfbd4bd017da54cb",
    "f17ba655a956f94468e70ddfa0b1bb8fad514386f2e43681d9d8e3b338b5b712",
    "1faa67d430203ddcdcfa81e7159b9bc604333c2adca0779a76d3a0d3ef84abe2",
    "e0d6a608780f013c15ce1e5fb0bba5ffac5a41c780e78c4377cf763b3346a037",
)


def _require(ok, label):
    if not ok:
        raise ValueError(f"TPF joint smoke failed ({label})")


def _crop(n):
    _require(type(n) is int and n == 768, "crop")


def validate(proof, crop=768):
    """Validate one anonymous receipt. The suite checks the draw's recycle count."""
    _crop(crop)
    _require(
        type(proof) is dict and all(type(x) is int for x in proof.values()),
        "receipt types",
    )
    r = proof.get("recycles", -1)
    _require(0 <= r <= 3, "recycles")
    f, b = 104 * (r + 2), 104
    _require(
        proof
        == dict(
            version=1,
            crop=crop,
            recycles=r,
            forward=f,
            backward=b,
            stock16_forward=16 * (r + 2),
            stock16_backward=16,
            checked_forward=f,
            checked_backward=b,
            rng_checks=f + b,
            forward_tensors=3 * f,
            backward_tensors=4 * b,
        ),
        "coverage",
    )
    return proof


def _layout(torch, device, n, backward, args):
    """Guard the exact aligned TMA and full-span, four-wave SR launch plans."""
    _require(
        not torch.is_grad_enabled()
        and len(args) == (19 if backward else 8)
        and isinstance(args[0], torch.Tensor)
        and args[0].ndim == 5,
        "native signature",
    )
    d = args[0].shape[-1]
    _require(d in (16, 32), "head width")
    q = (1, n, 4, n, d)
    out = (1, n, n, 4, d)
    mask, bias = (1, n, 1, 1, n), (1, 1, 4, n, n)
    if backward:
        _require(
            all(type(x) is int for x in args[16:]) and args[16:] == (n, 56, 1),
            "SR plan",
        )
        stats = (n * 4 * n,)
        shapes = (
            q,
            q,
            q,
            out,
            stats,
            stats,
            mask,
            bias,
            q,
            q,
            q,
            bias,
            (56 * 4 * n * n,),
            (n // 64, n, 4, n, d),
            (0,),
            (0,),
        )
        fp32 = (4, 5, 6, 11, 14, 15)
    else:
        shapes = (q, q, q, mask, bias, out, q[:-1], out)
        fp32 = (3, 6)
    spans = []
    for i, shape in enumerate(shapes):
        t = args[i]
        _require(
            isinstance(t, torch.Tensor)
            and t.device == device
            and t.shape == shape
            and t.dtype == (torch.float32 if i in fp32 else torch.bfloat16)
            and t.is_contiguous()
            and not t.is_neg()
            and t.data_ptr() % 16 == 0,
            f"argument {i}",
        )
        if t.nbytes:
            spans.append((t.data_ptr(), t.data_ptr() + t.nbytes))
    # Packed Q, K and V may share a single storage with disjoint byte ranges.
    spans.sort()
    _require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "alias")
    return d


def _stream(torch, device):
    if device.type == "cpu":  # Tiny synthetic fixtures, never via install().
        return None
    _require(
        torch.cuda.current_device() == device.index
        and not torch.cuda.is_current_stream_capturing()
        and (
            not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") == torch.bfloat16
        ),
        "CUDA context",
    )
    return torch.cuda.current_stream(device)


@contextmanager
def _unchanged_rng(torch, device):
    cpu = torch.get_rng_state()
    gpu = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    try:
        yield
    finally:
        cpu_ok = torch.equal(cpu, torch.get_rng_state())
        gpu_ok = gpu is None or torch.equal(gpu, torch.cuda.get_rng_state(device))
        if not cpu_ok:
            torch.set_rng_state(cpu)
        if not gpu_ok:
            torch.cuda.set_rng_state(gpu, device)
        _require(cpu_ok and gpu_ok, "RNG")


def _compare(torch, expected, actual, label):
    # Check finiteness without materializing another full-sized mask. Comparing
    # bytes catches signed zero as well as distinct nonzero representations.
    _require(
        torch.isfinite(torch.stack(torch.aminmax(expected))).all().item()
        and torch.equal(expected.view(torch.uint8), actual.view(torch.uint8)),
        label,
    )


class _Probe:
    def __init__(self, torch, device, n, stock, candidate):
        self.torch, self.device, self.n = torch, device, n
        self.hooks = []
        self.failed = self.closed = self.busy = False
        self.counts = dict.fromkeys(
            (
                "forward",
                "backward",
                "stock16_forward",
                "stock16_backward",
                "checked_forward",
                "checked_backward",
                "rng_checks",
                "forward_tensors",
                "backward_tensors",
            ),
            0,
        )
        with ExitStack() as staging:
            for i, name in enumerate((FORWARD, BACKWARD)):
                original = getattr(stock[i], name)
                trial = getattr(candidate[i], name)
                _require(original is not trial and callable(trial), "entry")
                hook = partial(self._call, bool(i), original, trial)
                self.hooks.append((stock[i], name, hook))
            self.hooks.append((stock[0], PLAIN, self._unexpected))
            for module, name, hook in self.hooks:
                staging.enter_context(patch.object(module, name, hook))
            self.scope = staging.pop_all()

    def _unexpected(self, *args, **kwargs):
        self.failed = True
        raise ValueError("TPF joint smoke failed (non-shadow forward)")

    def _call(self, backward, original, trial, *args):
        _require(not (self.busy or self.closed or self.failed), "inactive or nested")
        self.busy = True
        try:
            self._compare_call(backward, original, trial, args)
        except BaseException:
            self.failed = True
            raise
        finally:
            self.busy = False

    def _compare_call(self, backward, original, trial, args):
        torch, device = self.torch, self.device
        width = _layout(torch, device, self.n, backward, args)
        stream = _stream(torch, device)
        key = "backward" if backward else "forward"
        if width == 16:
            _require(original(*args) is None, "stock return")
            self.counts["stock16_" + key] += 1
            return
        start, end, stop = (8, 12, 16) if backward else (5, 8, 8)
        inputs = args[:start]
        versions = tuple(t._version for t in inputs)
        with _unchanged_rng(torch, device):
            _require(original(*args) is None, "stock return")
            self.counts[key] += 1
            fresh = tuple(torch.full_like(t, float("nan")) for t in args[start:stop])
            other = inputs + fresh + args[stop:]
            _layout(torch, device, self.n, backward, other)
            _require(_stream(torch, device) == stream, "stock stream")
            _require(trial(*other) is None, "candidate return")
            _require(_stream(torch, device) == stream, "candidate stream")
            _require(versions == tuple(t._version for t in inputs), "input mutation")
            for i in range(start, end):
                _compare(torch, args[i], other[i], f"{key} result {i - start}")
                self.counts[key + "_tensors"] += 1
            self.counts["checked_" + key] += 1
        self.counts["rng_checks"] += 1

    def remove(self):
        self.closed = True
        self.scope.close()
        self.hooks.clear()

    def close(self):
        try:
            _require(not (self.closed or self.failed or self.busy), "incomplete")
            _require(all(getattr(m, k) is h for m, k, h in self.hooks), "hooks")
            return validate(
                dict(
                    version=1,
                    crop=self.n,
                    recycles=self.counts["forward"] // 104 - 2,
                    **self.counts,
                ),
                crop=self.n,
            )
        finally:
            self.remove()


@lru_cache(maxsize=1)
def _verify_wheel(*modules):
    for module, pin in zip(modules, PINS, strict=True):
        _require(
            hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == pin,
            "wheel pin",
        )


@lru_cache(maxsize=1)
def _load(loader):
    # All five steps in a trainer process use the same verified library pair.
    return loader()


def install(model=None, crop=768):
    """Install on one private rank before an update. Remove on any abort."""
    _crop(crop)
    import torch
    import turbopairformer as api
    from turbopairformer import _triangle_attention as adapter
    from turbopairformer import triangle_dq_dbias as sr

    from scripts.openbind.profiling import tpf_joint_build

    _require(
        (
            model is None
            or (model.training and getattr(model, "_turbo_backend", None) == "turbo")
        )
        and torch.__version__ == "2.10.0+cu128"
        and api.__version__ == "0.1.3.post1"
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3"
        and torch.get_float32_matmul_precision() == "high"
        and adapter.distributed_execution_flag("TURBOPAIRFORMER_SR_SHADOW"),
        "runtime",
    )
    device = torch.device("cuda", torch.cuda.current_device())
    adapter.validate_attention_policy()
    stock = (adapter._forward_extension(), sr.load_extension())
    _verify_wheel(adapter, sr, stock[0], adapter._delta_extension(), stock[1])
    candidate = _load(tpf_joint_build.load)
    _require(
        tuple(m.__name__ for m in candidate)
        == ("_of3_sr_forward_pv", "_of3_sr_backward_joint"),
        "candidate modules",
    )
    for pair in (stock, candidate):
        for m, key in zip(pair, (FORWARD, BACKWARD), strict=True):
            fn = getattr(m, key)
            _require(isbuiltin(fn) and fn.__name__ == key, "native entry")
    return _Probe(torch, device, crop, stock, candidate)
