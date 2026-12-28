"""Repeat the first input reduction on detached tensors after step 6's loss.

Each mode compares seven replays against its first, plus all eight means
against the live mean. "between" compares the first replay in each mode.
Counts refer to differing FP32 words, excluding the discarded padding bin.
This diagnostic synchronizes and briefly changes a process-wide setting.
Use only in a private single-trainer process, never for timing. No alternate
result enters the training graph. The receipts cannot prove causality for
differences at later layers.
"""

import random
from contextlib import ExitStack, contextmanager

REPEATS = 8
METRICS = ("sum", "count", "mean")
MODES = ("fast", "deterministic")
_SIZE = 384
_MAX_ROWS = 16384
_ELEMENTS = dict(sum=_SIZE**2, count=_SIZE, mean=_SIZE**2, live=_SIZE**2)
_FIXED = dict(version=1, step=6, calls=1, repeats=REPEATS, scatter_calls=4 * REPEATS)


def _require(ok):
    if not ok:
        raise ValueError("Invalid first reduction replay")


def _numbers(row, keys):
    _require(
        type(row) is dict
        and row.keys() == set(keys)
        and all(type(n) is int and n >= 0 for n in row.values())
    )


def _empty():
    return {key + suffix: 0 for key in _ELEMENTS for suffix in ("", "_runs")}


def validate(row):
    """Check anonymous counts using the standard library only."""
    _require(
        type(row) is dict
        and row.keys() == {*_FIXED, "atoms", *MODES, "between"}
        and all(type(row[k]) is int and row[k] == v for k, v in _FIXED.items())
        and type(row["atoms"]) is int
        and 1 <= row["atoms"] <= _MAX_ROWS
    )
    between = row["between"]
    _numbers(between, METRICS)
    for name in METRICS:
        _require(between[name] <= _ELEMENTS[name])
    for mode in MODES:
        counts = row[mode]
        _numbers(counts, _empty())
        for key, size in _ELEMENTS.items():
            runs = counts[key + "_runs"]
            _require(
                runs <= REPEATS - (key != "live") and runs <= counts[key] <= runs * size
            )
        # All live comparisons have the same reference. If the mean never
        # changed, the same mismatch must have been counted eight times.
        if counts["mean_runs"] == 0:
            _require(
                counts["live_runs"] in (0, REPEATS) and counts["live"] % REPEATS == 0
            )
        _require(counts["mean_runs"] <= counts["sum_runs"] + counts["count_runs"])
    for counts in (between, *(row[mode] for mode in MODES)):
        _require(counts["mean"] <= counts["sum"] + _SIZE * counts["count"])
    return row


@contextmanager
def _isolated(torch, device):
    """Restore settings and RNG even if a replay fails in deterministic mode."""
    import numpy as np

    deterministic = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    _require(not deterministic)
    python = random.getstate()
    numpy = np.random.get_state()
    cpu = torch.get_rng_state()
    gpu = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn)
        same_fill = torch.utils.deterministic.fill_uninitialized_memory == fill
        if not same_fill:
            torch.utils.deterministic.fill_uninitialized_memory = fill
        same_python = random.getstate() == python
        current = np.random.get_state()
        same_numpy = (
            numpy[0] == current[0]
            and np.array_equal(numpy[1], current[1])
            and numpy[2:] == current[2:]
        )
        same_cpu = torch.equal(cpu, torch.get_rng_state())
        same_gpu = gpu is None or torch.equal(gpu, torch.cuda.get_rng_state(device))
        if not same_python:
            random.setstate(python)
        if not same_numpy:
            np.random.set_state(numpy)
        if not same_cpu:
            torch.set_rng_state(cpu)
        if not same_gpu:
            torch.cuda.set_rng_state(gpu, device)
    _require(
        same_fill
        and same_python
        and same_numpy
        and same_cpu
        and same_gpu
        and torch.are_deterministic_algorithms_enabled() == deterministic
        and torch.is_deterministic_algorithms_warn_only_enabled() == warn
    )


def _sample(torch, inputs, strict):
    from openfold3.core.utils.atomize_utils import aggregate_atom_feat_to_tokens

    device = inputs[-1].device

    class Capture(torch.overrides.TorchFunctionMode):
        # Intercept only the detached replay. Return each stock operation's
        # actual result, including both in-place scatter_add_ calls. Keep
        # tensors on the instance, never in the local class's closure.
        def __init__(self, shape, deterministic):
            super().__init__()
            self.shape = shape
            self.deterministic = deterministic
            self.values = {}

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            value = func(*args, **kwargs)
            if func is torch.Tensor.scatter_add_:
                _require(len(self.values) < 2)
                name = METRICS[len(self.values)]
                tail = (_SIZE,) if name == "sum" else ()
                _require(
                    len(args) == 1
                    and value is args[0]
                    and value.shape == (1, _SIZE + 1, *tail)
                    and kwargs["dim"] == -1 - len(tail)
                    and kwargs["src"].shape == (*self.shape, *tail)
                    and kwargs["index"].shape == kwargs["src"].shape
                    and kwargs["index"].dtype == torch.long
                    and torch.are_deterministic_algorithms_enabled()
                    == self.deterministic
                    and not torch.is_deterministic_algorithms_warn_only_enabled()
                    and not torch.is_grad_enabled()
                )
                self.values[name] = value[:, :_SIZE]
            return value

    capture = Capture(inputs[2].shape, strict)
    with capture:
        mean = aggregate_atom_feat_to_tokens(*inputs, -2, "mean")
    captured = capture.values
    _require(len(captured) == 2 and mean.shape == (1, _SIZE, _SIZE))
    captured["mean"] = mean
    for value in captured.values():
        _require(
            value.dtype == torch.float32
            and value.device == device
            and not value.requires_grad
            and torch.isfinite(value).all().item()
        )
    return captured


def _compare(torch, inputs, live):
    def diff(left, right):
        return int((left.view(torch.int32) != right.view(torch.int32)).sum().item())

    def add(counts, key, n):
        counts[key] += n
        counts[key + "_runs"] += int(n != 0)

    row = dict(_FIXED, atoms=inputs[2].shape[1])
    first = {}
    with (
        torch.no_grad(),
        torch.autocast(live.device.type, enabled=False),
        _isolated(torch, live.device),
    ):
        _require(torch.isfinite(live).all().item())
        for mode in MODES:
            strict = mode == "deterministic"
            torch.use_deterministic_algorithms(strict, warn_only=False)
            counts = row[mode] = _empty()
            for i in range(REPEATS):
                values = _sample(torch, inputs, strict)
                if i == 0:
                    first[mode] = values
                else:
                    for name in METRICS:
                        add(counts, name, diff(first[mode][name], values[name]))
                add(counts, "live", diff(live, values["mean"]))
                del values
        row["between"] = {
            key: diff(first["fast"][key], first["deterministic"][key])
            for key in METRICS
        }
    return validate(row)


class _Probe:
    ready = False
    row = None

    def result(self):
        _require(self.ready)
        return validate(self.row)


@contextmanager
def observe(module):
    """Enter after the boundary observer and call result() after scope exit."""
    import torch

    probe = _Probe()
    model = module.model
    encoder = model.input_embedder.atom_attn_enc
    held = []
    outputs = None

    def keep(value, shape):
        _require(
            torch.is_tensor(value)
            and value.shape == shape
            and value.device == module.device
            and value.layout == torch.strided
            and not value.is_inference()
        )
        held.append((value.detach(), value._version))

    def begin(_, args, kwargs):
        _require(
            not held
            and module.global_step == 5
            and module.training
            and model.training
            and encoder.training
            and not torch.are_deterministic_algorithms_enabled()
            and module.device.type in ("cpu", "cuda")
            and not args
            and isinstance(kwargs.get("batch"), dict)
        )
        batch = kwargs["batch"]
        mask = batch.get("atom_mask")
        _require(
            torch.is_tensor(mask) and mask.ndim == 2 and 1 <= mask.shape[1] <= _MAX_ROWS
        )
        keep(batch.get("token_mask"), (1, _SIZE))
        keep(batch.get("atom_to_token_index"), (1, mask.shape[1]))
        keep(mask, (1, mask.shape[1]))

    def projection(_, args, result):
        _require(len(held) == 3 and result.dtype == torch.float32)
        keep(result, (*held[2][0].shape, _SIZE))

    def reduced(_, args, result):
        _require(
            len(held) == 4
            and type(result) is tuple
            and len(result) == 4
            and result[0].dtype == torch.float32
        )
        keep(result[0], (1, _SIZE, _SIZE))

    def forward(_, args, result):
        nonlocal outputs
        _require(
            outputs is None
            and len(held) == 5
            and type(result) is tuple
            and len(result) == 2
            and isinstance(result[1], dict)
        )
        outputs = id(result[1])

    def loss(_, args, result):
        _require(
            module.global_step == 5
            and torch.is_grad_enabled()
            and len(args) == 2
            and id(args[1]) == outputs
            and type(result) is tuple
            and len(result) == 2
            and isinstance(result[1], dict)
            and "loss" in result[1]
        )
        hooks.close()
        try:
            _require(all(t._version == version for t, version in held))
            inputs = tuple(t for t, _ in held[:4])
            probe.row = _compare(torch, inputs, held[4][0])
            _require(all(t._version == version for t, version in held))
        finally:
            held.clear()

    with ExitStack() as hooks:
        hooks.callback(
            encoder.register_forward_pre_hook(begin, with_kwargs=True).remove
        )
        hooks.callback(encoder.linear_q.register_forward_hook(projection).remove)
        hooks.callback(encoder.register_forward_hook(reduced).remove)
        hooks.callback(model.register_forward_hook(forward).remove)
        hooks.callback(module.loss.register_forward_hook(loss).remove)
        try:
            yield probe
            _require(probe.row is not None)
        finally:
            held.clear()
    probe.ready = True
