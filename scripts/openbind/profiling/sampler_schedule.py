"""Opt-in schedule reuse for a single training sampler in a profiling rank.

The first call uses the original device factory and synchronizes once to stage
the decisions. The schedule stays read-only. As with autograd, writes through
raw storage or .data that bypass version tracking are outside the contract.
"""

import hashlib
import inspect
import math
import textwrap
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from threading import get_ident
from unittest.mock import patch

SOURCE = "1dd31a56b82a7a584af5d3d0db152ecdd99472c01bdee1660b08545cf3736b06"
_SCALARS = ("no_rollout_steps", "sigma_data", "s_max", "s_min", "p")
_FIELDS = frozenset((*_SCALARS, "dtype", "device"))


def stage_flags(schedule, threshold):
    return tuple((schedule[1:] > threshold).tolist())


def _compile(stock):
    if hashlib.sha256(Path(stock.__file__).read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Unexpected sampling source")
    body = textwrap.dedent(inspect.getsource(stock.SampleDiffusion._sample_rollout))
    branch = "self.gamma_0 if c_tau > self.gamma_min else 0"
    if body.count(branch) != 1:
        raise ValueError("Unexpected schedule branch")
    return compile(
        body.replace(branch, "self.gamma_0 if _decisions[tau] else 0"),
        "<staged-scalar-branch>",
        "exec",
    )


def _scalar(value):
    # Keep integer and floating point arithmetic distinct, including signed zero.
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        return value.hex()
    return None


def _stamp(schedule):
    return (
        schedule._version,
        schedule.device,
        schedule.dtype,
        schedule.shape,
        schedule.data_ptr(),
        schedule.requires_grad,
    )


class _Staged:
    def __init__(self, stock, model, schedule, code):
        self.model = model
        self.schedule = schedule
        self.stamp = _stamp(schedule)
        self.threshold = _scalar(model.gamma_min)
        if self.threshold is None or schedule.ndim != 1:
            raise ValueError("Unexpected schedule or threshold")
        # Keep all RNG draws, arithmetic and scalar types in the pinned method.
        self.flags = stage_flags(schedule, model.gamma_min)
        scope = dict(vars(stock), _decisions=self.flags)
        exec(code, scope)
        self.candidate = scope["_sample_rollout"]

    def valid(self, schedule):
        return (
            schedule is self.schedule
            and _stamp(schedule) == self.stamp
            and _scalar(self.model.gamma_min) == self.threshold
        )

    def __call__(self, *args, **kwargs):
        if not self.valid(kwargs.get("noise_schedule")):
            raise ValueError("Stale schedule decision")
        return self.candidate(self.model, *args, **kwargs)


def with_flags(stock, model, schedule):
    """Standalone checked replacement for a single pinned schedule."""
    return _Staged(stock, model, schedule, _compile(stock))


class ScheduleCache:
    """One entry per sampler. Scope install() to a single model and thread."""

    def __init__(self, sampler):
        from openfold3.core.model.structure import diffusion_module as stock

        self.sampler = sampler
        self._original = sampler._sample_rollout
        if (
            getattr(self._original, "__func__", None)
            is not stock.SampleDiffusion._sample_rollout
        ):
            raise ValueError("Expected the original sampler")
        self._factory = stock.create_noise_schedule
        self._stock = stock
        self._code = _compile(stock)
        self._thread = get_ident()
        self._entry = None
        self.counts = Counter()

    def _eligible(self, device):
        torch = self._stock.torch
        if (
            get_ident() != self._thread
            or not self.sampler.training
            or torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()
            or torch.compiler.is_compiling()
            or type(device) is not torch.device
        ):
            return False
        if device.type == "cuda":
            return (
                device.index == torch.cuda.current_device()
                and not torch.cuda.is_current_stream_capturing()
            )
        return device.type == "cpu" and device.index is None

    def _key(self, kwargs):
        torch = self._stock.torch
        if kwargs.keys() != _FIELDS or not self._eligible(kwargs["device"]):
            return None
        steps = kwargs["no_rollout_steps"]
        device, dtype = kwargs["device"], kwargs["dtype"]
        supported = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        if (
            type(steps) is not int
            or steps <= 0
            or type(dtype) is not torch.dtype
            or dtype not in supported
        ):
            return None
        values = tuple(_scalar(kwargs[k]) for k in _SCALARS)
        threshold = _scalar(self.sampler.gamma_min)
        if None in values or threshold is None:
            return None
        amp = (
            torch.get_autocast_dtype(device.type)
            if torch.is_autocast_enabled(device.type)
            else None
        )
        return values, threshold, device, dtype, torch.get_default_dtype(), amp

    def create(self, *args, **kwargs):
        key = None if args else self._key(kwargs)
        if key is None:
            self.counts["factory_fallbacks"] += 1
            return self._factory(*args, **kwargs)
        entry = self._entry
        if entry is not None and self._last_key == key and entry.valid(entry.schedule):
            self.counts["hits"] += 1
            return entry.schedule
        schedule = self._factory(**kwargs)
        if (
            type(schedule) is not self._stock.torch.Tensor
            or schedule.shape != (kwargs["no_rollout_steps"] + 1,)
            or schedule.device != kwargs["device"]
            or schedule.dtype != kwargs["dtype"]
            or schedule.requires_grad
            or schedule.is_inference()
        ):
            self.counts["factory_fallbacks"] += 1
            return schedule
        self._entry = _Staged(self._stock, self.sampler, schedule, self._code)
        self._last_key = key
        self.counts["builds"] += 1
        return schedule

    def decisions(self, schedule):
        """Read the existing CPU tuple for a live schedule without restaging."""
        entry = self._entry
        if entry is None or not entry.valid(schedule):
            raise ValueError("Missing or stale schedule")
        return entry.flags

    def rollout(self, *args, **kwargs):
        entry = self._entry
        if (
            entry is not None
            and not args
            and type(kwargs.get("start_step")) is int
            and kwargs["start_step"] == 0
            and entry.valid(kwargs.get("noise_schedule"))
            and self._eligible(entry.schedule.device)
        ):
            self.counts["staged"] += 1
            return entry.candidate(self.sampler, **kwargs)
        self.counts["rollout_fallbacks"] += 1
        return self._original(*args, **kwargs)

    @contextmanager
    def install(self):
        from openfold3.projects.of3_all_atom import model

        if (
            model.create_noise_schedule is not self._factory
            or self.sampler._sample_rollout != self._original
        ):
            raise RuntimeError("Schedule hooks already installed or replaced")
        with (
            patch.object(model, "create_noise_schedule", self.create),
            patch.object(self.sampler, "_sample_rollout", self.rollout),
        ):
            yield self

    @contextmanager
    def reference(self):
        """Run the original factory and rollout inside install() for replay."""
        from openfold3.projects.of3_all_atom import model

        if (
            model.create_noise_schedule != self.create
            or self.sampler._sample_rollout != self.rollout
        ):
            raise RuntimeError("Expected installed schedule hooks")
        with (
            patch.object(model, "create_noise_schedule", self._factory),
            patch.object(self.sampler, "_sample_rollout", self._original),
        ):
            yield
