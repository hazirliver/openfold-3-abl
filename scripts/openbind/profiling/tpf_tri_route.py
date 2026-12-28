"""Scoped 768-token triangle projection probe for a private training rank.

The installed Python forward takes its extension as its first argument. This
keeps the contraction, state packing, autograd and backward in the wheel.
Shadow runs use private copies of the twelve inputs and return only stock
results. Timing runs dispatch once without copies, reductions or RNG reads.
"""

import hashlib
from contextlib import ExitStack, contextmanager
from functools import lru_cache, partial
from inspect import isbuiltin
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

MODES = ("shadow", "original", "joint")
FORWARD = "_trimul_forward_impl"
BACKWARD = "trimul_gate_split_bwd"
PINS = (
    "4e3de35fc0d94012f0c132ee3df8b9c274780e55784da77f5a9aba0b3fe4d499",
    "ddac3ccceffa4a607c4e783fe7e25cabd8708fef5af8a756aa352b0bb4ca7d0b",
    "ef60e0fdc3e88e20c1cc6b149ff5886a495b94e49f3faf146e83a973a5df8222",
)


def _require(ok, label):
    if not ok:
        raise ValueError(f"TPF trimul probe failed ({label})")


def _scope(crop, mode):
    _require(type(crop) is int and crop == 768, "crop")
    _require(type(mode) is str and mode in MODES, "mode")


def _counts(r, mode):
    f, narrow = 104 * (r + 2), 16 * (r + 2)
    checked = f if mode == "shadow" else 0
    return dict(
        forward=f,
        outgoing=f // 2,
        stock64_forward=narrow,
        stock64_outgoing=narrow // 2,
        backward=104,
        stock64_backward=16,
        joint_forward=f if mode == "joint" else 0,
        checked_forward=checked,
        input_tensors=12 * checked,
        output_tensors=checked,
        saved_tensors=21 * checked,
        rng_checks=checked,
    )


def validate(proof, crop=768, mode="shadow"):
    """Require a complete rank-update. The caller matches recycles to the draw."""
    _scope(crop, mode)
    _require(
        type(proof) is dict and all(type(v) is int for v in proof.values()),
        "receipt types",
    )
    r = proof.get("recycles", -1)
    _require(0 <= r <= 3, "recycles")
    _require(
        proof
        == dict(
            version=1,
            crop=crop,
            recycles=r,
            joint=int(mode == "joint"),
            shadow=int(mode == "shadow"),
            **_counts(r, mode),
        ),
        "coverage",
    )
    return proof


def _layout(torch, device, n, backward, args):
    _require(
        not torch.is_grad_enabled()
        and len(args) == (13 if backward else 14)
        and isinstance(args[0], torch.Tensor)
        and args[0].ndim == (2 if backward else 4),
        "signature",
    )
    w, rows = args[0].shape[-1], n * n
    _require(w in (64, 128), "width")
    if backward:
        _require(
            all(type(x) is int for x in args[-4:]) and args[-4:] == (1, rows, w, w),
            "backward geometry",
        )
        shapes = (
            (rows, w),
            *((w, w),) * 4,
            (rows,),
            (w, rows),
            (w, rows),
            (rows, 5 * w),
        )
        bf, mask = (0, 6, 7, 8), 5
    else:
        _require(all(type(x) is bool for x in args[-2:]), "flags")
        shapes = ((1, n, n, w), (1, n, n), *((w, w),) * 6, *((w,),) * 4)
        bf, mask = (0,), 1
    spans = []
    for i, shape in enumerate(shapes):
        t = args[i]
        _require(
            isinstance(t, torch.Tensor)
            and t.device == device
            and t.shape == shape
            and t.dtype == (torch.bfloat16 if i in bf else torch.float32)
            and t.is_contiguous()
            and not t.is_neg()
            and (i != mask or not t.requires_grad)
            and t.data_ptr() % 16 == 0,
            f"argument {i}",
        )
        spans.append((t.data_ptr(), t.data_ptr() + t.nbytes))
    spans.sort()
    _require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "alias")
    return w


def _stream(torch, device):
    if device.type == "cpu":  # Only for the isolated CPU tests.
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


def _compare(torch, x, y, label):
    # The wheel represents unsaved intermediates by shaped empty tensors.
    _require(
        isinstance(x, torch.Tensor)
        and isinstance(y, torch.Tensor)
        and x.shape == y.shape
        and x.stride() == y.stride()
        and x.dtype == y.dtype
        and x.device == y.device
        and x.is_contiguous()
        and y.is_contiguous()
        and not x.is_neg()
        and not y.is_neg(),
        label,
    )
    if x.numel():
        _require(
            torch.isfinite(torch.stack(torch.aminmax(x))).all().item()
            and torch.equal(x.view(torch.uint8), y.view(torch.uint8)),
            label,
        )


def _versions(values):
    return tuple((x.data_ptr(), x._version) for x in values)


class _Probe:
    def __init__(self, torch, device, n, adapter, stock, candidate, mode):
        self.torch, self.device, self.n = torch, device, n
        self.adapter, self.stock, self.candidate = adapter, stock, candidate
        self.mode = mode
        self.counts = dict.fromkeys(_counts(0, mode), 0)
        self.failed = self.closed = self.busy = False
        self.received = False
        self.hooks = []
        with ExitStack() as scope:
            for module, name, backward in (
                (adapter, FORWARD, False),
                (stock, BACKWARD, True),
            ):
                hook = partial(self._call, backward, getattr(module, name))
                self.hooks.append((module, name, hook))
                scope.enter_context(patch.object(module, name, hook))
            self.scope = scope.pop_all()

    def _shadow(self, forward, args, stream):
        torch, device = self.torch, self.device
        inputs, flags = args[:-2], args[-2:]
        with _unchanged_rng(torch, device):
            copies = tuple(t.clone() for t in inputs)
            versions = _versions(inputs + copies)
            expected = forward(self.stock, *args)
            _require(_stream(torch, device) == stream, "stock stream")
            for i, (x, y) in enumerate(zip(inputs, copies, strict=True)):
                _compare(torch, x, y, f"stock input {i}")
            actual = forward(self.candidate, *copies, *flags)
            _require(_stream(torch, device) == stream, "candidate stream")
            _require(_versions(inputs + copies) == versions, "input mutation")
            for i, (x, y) in enumerate(zip(inputs, copies, strict=True)):
                _compare(torch, x, y, f"candidate input {i}")
                self.counts["input_tensors"] += 1
            _require(
                len(expected) == len(actual) == 5
                and len(expected[1]) == len(actual[1]) == 21
                and expected[2:] == actual[2:],
                "state layout",
            )
            _compare(torch, expected[0], actual[0], "output")
            self.counts["output_tensors"] += 1
            for i, (x, y) in enumerate(zip(expected[1], actual[1], strict=True)):
                _compare(torch, x, y, f"saved {i}")
                self.counts["saved_tensors"] += 1
        self.counts["rng_checks"] += 1
        self.counts["checked_forward"] += 1
        return expected

    def _call(self, backward, original, *args, **kwargs):
        try:
            _require(not (self.failed or self.closed or self.busy or kwargs), "scope")
            self.busy = True
            if not backward:
                _require(args and args[0] is self.stock, "extension")
                args = args[1:]
            width = _layout(self.torch, self.device, self.n, backward, args)
            stream = _stream(self.torch, self.device)
            prefix = "stock64_" if width == 64 else ""
            if backward:
                result = original(*args)
                _require(result.is_set_to(args[8]), "stock d_proj5")
                self.counts[prefix + "backward"] += 1
            else:
                if width == 128 and self.mode == "shadow":
                    result = self._shadow(original, args, stream)
                else:
                    joint = width == 128 and self.mode == "joint"
                    result = original(self.candidate if joint else self.stock, *args)
                    self.counts["joint_forward"] += int(joint)
                self.counts[prefix + "forward"] += 1
                self.counts[prefix + "outgoing"] += int(args[-2])
            _require(_stream(self.torch, self.device) == stream, "stream")
            return result
        except BaseException:
            self.failed = True
            raise
        finally:
            self.busy = False

    def _active(self):
        _require(not (self.closed or self.failed or self.busy), "incomplete")
        _require(
            len(self.hooks) == 2
            and all(getattr(m, k, None) is h for m, k, h in self.hooks)
            and self.adapter._get_ext() is self.stock,
            "hooks",
        )

    def receipt(self, recycles):
        try:
            self._active()
            proof = validate(
                dict(
                    version=1,
                    crop=self.n,
                    recycles=recycles,
                    joint=int(self.mode == "joint"),
                    shadow=int(self.mode == "shadow"),
                    **self.counts,
                ),
                self.n,
                self.mode,
            )
            self.counts = dict.fromkeys(self.counts, 0)
            self.received = True
            return proof
        except BaseException:
            self.failed = True
            raise

    def remove(self):
        self.closed = True
        self.scope.close()
        self.hooks.clear()

    def close(self):
        try:
            self._active()
            if self.received and not any(self.counts.values()):
                return None
            return self.receipt(self.counts["forward"] // 104 - 2)
        finally:
            self.remove()


@lru_cache(maxsize=1)
def _verify_wheel(*modules):
    for module, pin in zip(modules, PINS, strict=True):
        _require(
            hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == pin,
            "wheel pin",
        )


def install(model, input_module, output_module, *, crop=768, mode="shadow"):
    """Install for one private rank. The staging wrapper pins the two builds."""
    _scope(crop, mode)
    import torch
    import turbopairformer as api
    from turbopairformer import _trimul as adapter
    from turbopairformer import trimul_cuda as loader

    _require(
        model.training
        and getattr(model, "_turbo_backend", None) == "turbo"
        and torch.__version__ == "2.10.0+cu128"
        and api.__version__ == "0.1.3.post1"
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3"
        and torch.get_float32_matmul_precision() == "high",
        "runtime",
    )
    device = torch.device("cuda", torch.cuda.current_device())
    stock = adapter._get_ext()
    _verify_wheel(adapter, loader, stock)
    _require(
        stock is loader.load_extension()
        and stock is not input_module
        and stock is not output_module
        and input_module is not output_module
        and getattr(adapter._trimul_forward_impl, "__name__", None) == FORWARD,
        "modules",
    )
    candidate = SimpleNamespace()
    for name, module in (
        ("trimul_in_fwd", input_module),
        ("trimul_out_fwd", output_module),
        (BACKWARD, stock),
    ):
        native = getattr(stock, name)
        trial = getattr(module, name)
        for fn in (native, trial):
            _require(isbuiltin(fn) and fn.__name__ == name, "native entry")
        if module is not stock:
            _require(trial is not native, "duplicate entry")
            setattr(candidate, name, trial)
    return _Probe(torch, device, crop, adapter, stock, candidate, mode)
