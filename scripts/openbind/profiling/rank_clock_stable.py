"""Localize first-forward differences in two private step-6 replays.

Enable strict PyTorch determinism only during the original input aggregation's
two scatter_add_ calls. This can change their floating-point sums. Return the
live result with its original autograd path. Never apply the setting to other
encoders, checkpoint recomputation, backward or later steps. The setting is
process-wide while active. Use only with one trainer per process, never as a
timing or training policy.
"""

import sys
from contextlib import ExitStack, contextmanager

_FIXED = dict(version=1, step=6, calls=1, scatter_calls=2)
_SIZE = 384


def _require(ok):
    if not ok:
        raise ValueError("Unexpected first-forward deterministic reduction")


def validate(row):
    """Validate an anonymous receipt without importing PyTorch."""
    _require(
        type(row) is dict
        and row.keys() == {*_FIXED, "atoms"}
        and all(type(n) is int for n in row.values())
        and all(row[key] == value for key, value in _FIXED.items())
        and 1 <= row["atoms"] <= 16384
    )
    return row


class _Probe:
    ready = False
    row = None

    def result(self):
        _require(self.ready)
        return validate(self.row)


def _strict(torch, device, func, args, kwargs):
    from scripts.openbind.profiling.rank_clock_reduce import _isolated

    # _isolated saves and verifies the caller's flags and RNG without changing
    # grad mode. Enter and exit it separately for each in-place operation.
    with _isolated(torch, device):
        torch.use_deterministic_algorithms(True, warn_only=False)
        _require(
            torch.are_deterministic_algorithms_enabled()
            and not torch.is_deterministic_algorithms_warn_only_enabled()
        )
        return func(*args, **kwargs)


def _capture(torch, device, atoms, batch_ids, projection_id):
    from openfold3.core.utils.atomize_utils import aggregate_atom_feat_to_tokens

    code = aggregate_atom_feat_to_tokens.__code__

    class Capture(torch.overrides.TorchFunctionMode):
        source = output = None
        calls = 0

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            # Only the stock helper may reduce here. Bind its actual operands
            # at the masking multiply before the helper rebinds local names.
            if func is torch.Tensor.mul and id(args[0]) == projection_id:
                caller = sys._getframe(1)
                _require(caller.f_code is code and self.source is None)
                values = caller.f_locals
                _require(
                    values["atom_dim"] == -2
                    and values["aggregate_fn"] == "mean"
                    and all(id(values[k]) == v for k, v in batch_ids.items())
                )
                value = func(*args, **kwargs)
                self.source = id(value)
                return value
            if func is torch.Tensor.scatter_add_:
                _require(
                    sys._getframe(1).f_code is code
                    and self.source is not None
                    and self.calls < 2
                    and len(args) == 1
                    and kwargs.keys() == {"src", "index", "dim"}
                )
                features = self.calls == 0
                tail = (_SIZE,) if features else ()
                target = args[0]
                source, index = kwargs["src"], kwargs["index"]
                _require(
                    (not features or id(source) == self.source)
                    and kwargs["dim"] == -1 - len(tail)
                    and target.shape == (1, _SIZE + 1, *tail)
                    and source.shape == index.shape == (1, atoms, *tail)
                    and source.dtype == target.dtype == torch.float32
                    and index.dtype == torch.long
                    and target.device == source.device == index.device == device
                    and target.layout == source.layout == index.layout == torch.strided
                    and not target.requires_grad
                    and source.requires_grad is features
                    and torch.is_grad_enabled()
                )
                value = _strict(torch, device, func, args, kwargs)
                _require(value is target and value.requires_grad is features)
                self.calls += 1
                return value
            if func is torch.Tensor.div and sys._getframe(1).f_code is code:
                _require(self.calls == 2 and self.output is None)
                value = func(*args, **kwargs)
                self.output = id(value)
                return value
            return func(*args, **kwargs)

    return Capture()


@contextmanager
def observe(module):
    """Install after the boundary hooks. Read probe.result() after scope exit."""
    import torch

    probe = _Probe()
    model = module.model
    encoder = model.input_embedder.atom_attn_enc
    device = module.device
    atoms = capture = None
    started = finished = False
    batch_ids = {}

    def check_live():
        _require(
            module.global_step == 5
            and module.training
            and model.training
            and encoder.training
            and torch.is_grad_enabled()
            and not torch.are_deterministic_algorithms_enabled()
            and device == module.device
            and (
                device.type == "cpu"
                or (
                    device.type == "cuda"
                    and device.index == torch.cuda.current_device()
                )
            )
        )

    def start(_, args):
        nonlocal started
        check_live()
        _require(not started and len(args) == 1 and isinstance(args[0], dict))
        started = True

    def begin(_, args, kwargs):
        nonlocal atoms
        check_live()
        _require(
            started
            and atoms is None
            and not args
            and isinstance(kwargs.get("batch"), dict)
        )
        batch = kwargs["batch"]
        for key in ("token_mask", "atom_mask", "atom_to_token_index"):
            tensor = batch.get(key)
            _require(
                torch.is_tensor(tensor)
                and tensor.device == device
                and tensor.ndim == 2
                and tensor.shape[0] == 1
            )
            batch_ids[key] = id(tensor)
        atoms = batch["atom_mask"].shape[1]
        _require(
            1 <= atoms <= 16384
            and batch["token_mask"].shape[1] == _SIZE
            and batch["atom_to_token_index"].shape[1] == atoms
        )

    def projection(_, args, result):
        nonlocal capture
        check_live()
        _require(
            capture is None
            and atoms is not None
            and torch.is_tensor(result)
            and result.shape == (1, atoms, _SIZE)
            and result.dtype == torch.float32
            and result.device == device
            and result.requires_grad
        )
        capture = _capture(torch, device, atoms, batch_ids, id(result))
        mode.enter_context(capture)

    def reduced(_, args, result):
        mode.close()
        if result is None:  # always_call also runs during an exceptional exit
            return
        check_live()
        _require(
            capture is not None
            and type(result) is tuple
            and len(result) == 4
            and id(result[0]) == capture.output
            and result[0].dtype == torch.float32
            and result[0].shape == (1, _SIZE, _SIZE)
            and result[0].device == device
            and result[0].requires_grad
        )
        probe.row = validate(
            dict(version=1, step=6, calls=1, atoms=atoms, scatter_calls=capture.calls)
        )

    def finish(_, args, result):
        nonlocal finished
        check_live()
        _require(probe.row is not None)
        hooks.close()
        finished = True

    with ExitStack() as hooks, ExitStack() as mode:
        hooks.callback(model.register_forward_pre_hook(start).remove)
        hooks.callback(
            encoder.register_forward_pre_hook(begin, with_kwargs=True).remove
        )
        hooks.callback(encoder.linear_q.register_forward_hook(projection).remove)
        hooks.callback(
            encoder.register_forward_hook(
                reduced, prepend=True, always_call=True
            ).remove
        )
        hooks.callback(model.register_forward_hook(finish).remove)
        yield probe
        _require(finished)
    probe.ready = True
