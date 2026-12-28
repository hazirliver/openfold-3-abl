"""Authorize a single strict CPU restore before the private replay's forward.

Pass weak references to the constructor's affected Parameters. Verify every
registered alias while Lightning still has the checkpoint on CPU, before DDP
placement. The caller verifies the parent and compares the live state at the
first device forward. Only counts survive a successful guard.
"""

import weakref
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch


def require(ok):
    if not ok:
        raise ValueError("Invalid strict replay restore")


def _weights(changed):
    import torch

    require(type(changed) in (list, tuple) and changed)
    refs = {}
    for ref in changed:
        require(type(ref) is weakref.ReferenceType)
        p = ref()
        require(
            type(p) is torch.nn.Parameter
            and id(p) not in refs
            and p.device.type == "cpu"
            and p.dtype == torch.float32
            and p.layout == torch.strided
            and p.is_contiguous()
            and p.numel() > 0
        )
        refs[id(p)] = ref
    return refs


def _paths(module, refs):
    # A single Parameter may appear under multiple registered module paths.
    paths = {}
    for key, p in module.named_parameters(remove_duplicate=False):
        if id(p) in refs:
            require(key.startswith("model.") and p is refs[id(p)]())
            paths[key] = id(p)
    require(set(paths.values()) == refs.keys())
    return paths


def _sources(state_dict, paths, refs):
    import torch

    expected = {}
    storage = {ref().untyped_storage().data_ptr() for ref in refs.values()}
    for key, identity in paths.items():
        p = refs[identity]()
        src = state_dict.get(key)
        require(
            type(src) is torch.Tensor
            and src.device.type == p.device.type == "cpu"
            and src.layout == p.layout == torch.strided
            and src.shape == p.shape
            and src.dtype == p.dtype == torch.float32
            and src.untyped_storage().data_ptr() not in storage
        )
        expected[key] = src, src._version, p._version
    return expected


def _verify(module, state_dict, expected, paths, refs):
    import torch

    require(_paths(module, refs) == paths)
    for key, identity in paths.items():
        src, version, prior = expected[key]
        p = refs[identity]()
        require(
            state_dict.get(key) is src
            and src._version == version
            and p._version > prior
            and p.device.type == "cpu"
            and p.dtype == src.dtype
            and p.shape == src.shape
            and torch.equal(
                p.detach().reshape(-1).view(torch.uint8),
                src.detach().contiguous().reshape(-1).view(torch.uint8),
            )
        )


class _Receipt:
    row = None

    def result(self):
        require(self.row is not None)
        return self.row.copy()


@contextmanager
def guard(module, changed):
    """Wrap one LightningModule immediately after its constructor returns."""
    import torch

    model = module.model
    original = module.load_state_dict
    forward = model.forward
    require(
        isinstance(model, torch.nn.Module)
        and model is not module
        and getattr(original, "__func__", None) is torch.nn.Module.load_state_dict
    )
    refs = _weights(changed)
    paths = _paths(module, refs)
    owners = {"": module, "model.": model}
    for key in paths:
        name = key.rsplit(".", 1)[0]
        owners[name + "."] = module.get_submodule(name)
    numel = sum(ref().numel() for ref in refs.values())
    receipt = _Receipt()
    phase = "waiting"
    entries = set()
    forwards = 0

    def check(ok):
        nonlocal phase
        if not ok:
            phase = "failed"
            raise ValueError("Unexpected replay restore order")

    def loading(owner, state_dict, prefix, *args):
        # Catch unbound calls that bypass the instance wrapper. PyTorch passes
        # strict=True to internal hooks even if the public caller used False.
        check(
            phase == "loading" and owners.get(prefix) is owner and prefix not in entries
        )
        entries.add(prefix)

    @wraps(original)
    def load(state_dict, strict=True, assign=False):
        nonlocal phase
        check(phase == "waiting")
        phase = "loading"
        try:
            require(
                strict is True
                and assign is False
                and getattr(module, "strict_loading", True) is True
                and module.model is model
                and _paths(module, refs) == paths
            )
            expected = _sources(state_dict, paths, refs)
            result = original(state_dict, strict=strict, assign=assign)
            require(
                phase == "loading"
                and entries == owners.keys()
                and not result.missing_keys
                and not result.unexpected_keys
                and module.model is model
            )
            _verify(module, state_dict, expected, paths, refs)
        except BaseException:
            phase = "failed"
            raise
        phase = "loaded"
        return result

    def before_forward(owner, args):
        check(phase == "loaded" and module.model is model)

    @wraps(forward)
    def checked_forward(*args, **kwargs):
        nonlocal forwards
        before_forward(model, args)
        output = forward(*args, **kwargs)
        forwards += 1
        return output

    with ExitStack() as stack:
        stack.enter_context(patch.object(module, "load_state_dict", load))
        for owner in dict.fromkeys(owners.values()):
            handle = owner.register_load_state_dict_pre_hook(loading)
            stack.callback(handle.remove)
        handle = model.register_forward_pre_hook(before_forward, prepend=True)
        stack.callback(handle.remove)
        stack.enter_context(patch.object(model, "forward", checked_forward))
        yield receipt
        require(phase == "loaded" and forwards > 0)
    receipt.row = dict(
        version=1,
        loads=1,
        parameters=len(refs),
        aliases=len(paths),
        verified=len(paths),
        numel=numel,
        forwards=forwards,
    )
