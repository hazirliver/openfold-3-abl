"""Private step-6 fingerprints for the 384-token stock replay.

Observe the projection and reduction in the input encoder and selected model
outputs. Keep detached views only until the first loss returns. No device
reads until then, and no hooks during backward. Reads at the loss boundary
invalidate timing. Keep digests private and export only comparison counts.
"""

import math
import re
from contextlib import ExitStack, contextmanager


def _shapes(atoms):
    return dict(
        linear_q_input=(1, atoms, 128),
        linear_q=(1, atoms, 384),
        encoder=(1, 384, 384),
        embedding=(1, 384, 449),
        trunk=(1, 1, 384, 384),
        rollout=(1, 1, atoms, 3),
        noise=(1, 32),
        diffusion=(1, 32, atoms, 3),
        loss=(),
    )


KEYS = tuple(_shapes(1))
_OUTPUTS = (
    "si_trunk",
    "atom_positions_predicted",
    "noise_level",
    "atom_positions_diffusion",
)


def _require(ok):
    if not ok:
        raise ValueError("Invalid first-forward boundary observation")


def validate(row):
    """Check the private receipt without importing torch or the training stack."""
    _require(type(row) is dict and row.keys() == set(KEYS))
    for fp in row.values():
        _require(
            type(fp) is dict
            and fp.keys() == {"sha256", "tensors", "nbytes"}
            and type(fp["sha256"]) is str
            and re.fullmatch("[0-9a-f]{64}", fp["sha256"])
            and type(fp["tensors"]) is int
            and fp["tensors"] == 1
            and type(fp["nbytes"]) is int
            and fp["nbytes"] > 0
        )
    atoms = row["linear_q_input"]["nbytes"] // (4 * 128)
    for key, shape in _shapes(atoms).items():
        _require(row[key]["nbytes"] == 4 * math.prod(shape))
    return row


class _Probe:
    row = None
    ready = False

    def result(self):
        _require(self.ready)
        return validate(self.row)


@contextmanager
def observe(module, state):
    """Attach during on_train_epoch_start. Read probe.result() after scope exit."""
    import torch

    probe = _Probe()
    model = module.model
    embedder = model.input_embedder
    encoder = embedder.atom_attn_enc
    held = {}
    shapes = outputs = None

    def begin(_, args):
        nonlocal shapes
        _require(
            shapes is None
            and module.global_step == 5
            and module.training
            and model.training
            and encoder.training
            and torch.is_grad_enabled()
            and len(args) == 1
            and isinstance(args[0], dict)
        )
        mask = args[0].get("atom_mask")
        tokens = args[0].get("token_mask")
        _require(
            torch.is_tensor(mask)
            and mask.ndim == 2
            and mask.shape[0] == 1
            and mask.shape[1] > 0
            and torch.is_tensor(tokens)
            and tokens.shape == (1, 384)
            and mask.device == tokens.device == module.device
        )
        shapes = _shapes(mask.shape[1])

    def keep(key, tensor):
        _require(
            shapes is not None
            and len(held) < len(KEYS)
            and key == KEYS[len(held)]
            and torch.is_tensor(tensor)
            and tensor.dtype == torch.float32
            and tensor.layout == torch.strided
            and tensor.shape == shapes[key]
            and tensor.device == module.device
            and not tensor.is_inference()
        )
        # detach() shares the version counter, without retaining the graph.
        held[key] = (tensor.detach(), tensor._version, id(tensor))

    def before_projection(_, args):
        _require(len(args) == 1)
        keep("linear_q_input", args[0])

    def projection(_, args, result):
        keep("linear_q", result)

    def reduced(_, args, result):
        _require(type(result) is tuple and len(result) == 4)
        keep("encoder", result[0])
        _require(id(result[1]) == held["linear_q_input"][2])

    def embedded(_, args, result):
        _require(type(result) is tuple and len(result) == 3)
        keep("embedding", result[0])

    def forward(_, args, result):
        nonlocal outputs
        _require(
            type(result) is tuple and len(result) == 2 and isinstance(result[1], dict)
        )
        outputs = id(result[1])
        for key, name in zip(KEYS[4:-1], _OUTPUTS, strict=True):
            keep(key, result[1].get(name))

    def loss(_, args, result):
        _require(
            module.global_step == 5
            and len(args) == 2
            and id(args[1]) == outputs
            and type(result) is tuple
            and len(result) == 2
            and isinstance(result[1], dict)
            and "loss" in result[1]
        )
        keep("loss", result[0])
        hooks.close()
        try:
            for key, name in zip(KEYS[4:-1], _OUTPUTS, strict=True):
                _require(id(args[1].get(name)) == held[key][2])
            for view, version, _ in held.values():
                _require(view._version == version)
            row = {key: state.fingerprint(v[0]) for key, v in held.items()}
            for view, version, _ in held.values():
                _require(view._version == version)
            probe.row = validate(row)
        finally:
            held.clear()

    with ExitStack() as hooks:
        hooks.callback(model.register_forward_pre_hook(begin).remove)
        hooks.callback(
            encoder.linear_q.register_forward_pre_hook(before_projection).remove
        )
        hooks.callback(encoder.linear_q.register_forward_hook(projection).remove)
        hooks.callback(encoder.register_forward_hook(reduced).remove)
        hooks.callback(embedder.register_forward_hook(embedded).remove)
        hooks.callback(model.register_forward_hook(forward).remove)
        hooks.callback(module.loss.register_forward_hook(loss).remove)
        try:
            yield probe
            _require(probe.row is not None)
        finally:
            held.clear()
    probe.ready = True
