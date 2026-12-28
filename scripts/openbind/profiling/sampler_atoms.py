"""Check whether one sampler can reuse the atom encoder's fixed outputs.

In the pinned encoder only ql depends on rl. A diagnostic replay also
computes every full reference on the same noisy input so that it can check
all three outputs before passing them downstream. Never use across samplers.
"""

import hashlib
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling.graph_depth import require

SOURCE = "198bb37be40bbd8cb2ddf3ab20843b7605f4443464c65a563d3a5746bae15d05"
STACK = "e640f0f4b0166e713d0060ed7468b8c57d527c8613853b3da94e6f56f6ea7617"
FEATURES = (
    "token_mask",
    "num_atoms_per_token",
    "atom_mask",
    "atom_to_token_index",
    "ref_pos",
    "ref_space_uid",
    "ref_charge",
    "ref_mask",
    "ref_element",
    "ref_atom_name_chars",
)


def _state(tensor):
    return tensor._version, tensor.data_ptr(), tensor.shape, tensor.stride()


class AtomReuse:
    """A one-call experiment. Pass an exact comparator to audit each hit."""

    def __init__(self, sampler, *, compare, norms=False):
        from openfold3.core.model.layers import diffusion_transformer as stack
        from openfold3.core.model.layers import sequence_local_atom_attention as atom

        self.encoder = sampler.diffusion_module.atom_attn_enc
        self.decoder = sampler.diffusion_module.atom_attn_dec
        self.norms = {}
        if norms:
            self.norms = {
                "encoder": self.encoder.atom_transformer.layer_norm_z,
                "decoder": self.decoder.atom_transformer.layer_norm_z,
            }
            require(
                self.norms["encoder"] is not self.norms["decoder"]
                and hashlib.sha256(Path(stack.__file__).read_bytes()).hexdigest()
                == STACK,
                "Expected distinct atom transformer normalizations",
            )
        self.normalized = {}
        self.norm_hits = {name: 0 for name in self.norms}
        self.norm_checks = self.norm_bytes = 0
        self.stock = self.encoder.get_atom_reps
        require(
            type(self.encoder) is atom.AtomAttentionEncoder
            and self.stock.__func__ is atom.AtomAttentionEncoder.get_atom_reps
            and hashlib.sha256(Path(atom.__file__).read_bytes()).hexdigest() == SOURCE,
            "Unexpected atom encoder",
        )
        self.compare = compare
        self.hits = self.checks = self.retained = 0
        self.used = False
        self._fixed = None
        self._settings = self._norm_settings()

    def _norm_settings(self):
        layers = [self.encoder.noisy_position_embedder.layer_norm_s]
        if self.norms:
            layers.extend(
                (
                    self.encoder.atom_transformer.layer_norm_z,
                    self.decoder.atom_transformer.layer_norm_z,
                )
            )
        return tuple((m, m.c_in, m.eps) for m in layers)

    def _inputs(self, batch, single, pair, term):
        encoder = self.encoder
        # Only the fixed projections and pair normalizations feed the cache.
        # The attention blocks run afresh on every new noisy input.
        layers = (
            encoder.ref_atom_feature_embedder,
            encoder.noisy_position_embedder,
            encoder.linear_l,
            encoder.linear_m,
            encoder.pair_mlp,
            *self.norms.values(),
        )
        return (
            *(batch[k] for k in FEATURES),
            single,
            pair,
            term,
            *(p for layer in layers for p in layer.parameters()),
            *(b for layer in layers for b in layer.buffers()),
        )

    def _guard(self):
        batch, single, pair, term = self._fixed
        current = self._inputs(batch, single, pair, term)
        require(
            self._norm_settings() == self._settings
            and len(current) == len(self._inputs_held)
            and all(x is y for x, y in zip(current, self._inputs_held, strict=True))
            and all(_state(t) == state for t, state in self._protected),
            "Changed sampler conditioning or cache",
        )

    def _run(self, batch, rl, si_trunk, zij_trunk, atom_pair_term):
        import torch

        encoder = self.encoder
        require(
            not torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled()
            and encoder.training
            and rl is not None
            and si_trunk is not None
            and atom_pair_term is not None,
            "Expected no-grad training sampler",
        )
        key = (
            rl.shape,
            rl.dtype,
            rl.device,
            rl.stride(),
            torch.is_autocast_enabled(rl.device.type),
            torch.get_autocast_dtype(rl.device.type),
            encoder.n_query,
            encoder.n_key,
        )
        fixed = batch, si_trunk, zij_trunk, atom_pair_term
        args = batch, rl, si_trunk, zij_trunk, atom_pair_term
        if self._fixed is None:
            self._fixed, self._key = fixed, key
            self._inputs_held = self._inputs(*fixed)
            self._protected = [
                (t, _state(t)) for t in self._inputs_held if t is not None
            ]
            q, self._cl, self._plm = self.stock(*args)
            self._protected.extend((t, _state(t)) for t in (self._cl, self._plm))
            self.retained = self._cl.nbytes + self._plm.nbytes
            return q, self._cl, self._plm

        require(
            key == self._key
            and all(x is y for x, y in zip(fixed, self._fixed, strict=True)),
            "Changed atom inputs",
        )
        self._guard()
        result = (
            self._cl + encoder.noisy_position_embedder.linear_r(rl),
            self._cl,
            self._plm,
        )
        if self.compare is not None:
            reference = self.stock(*args)
            for actual, expected in zip(result, reference, strict=True):
                require(self.compare(actual, expected), "Changed atom output")
                self.checks += 1
        self.hits += 1
        return result

    def _normalize(self, name, module):
        import torch

        original = module.forward

        def run(z):
            require(
                self._fixed is not None
                and z is self._plm
                and not torch.is_grad_enabled()
                and module.training
                and not torch.is_inference_mode_enabled()
                and torch.is_autocast_enabled(z.device.type) == self._key[4]
                and torch.get_autocast_dtype(z.device.type) == self._key[5],
                "Unexpected atom normalization input",
            )
            if name not in self.normalized:
                value = self.normalized[name] = original(z)
                self.norm_bytes += value.nbytes
                self._protected.append((value, _state(value)))
            else:
                self._guard()
                value = self.normalized[name]
                if self.compare is not None:
                    require(self.compare(value, original(z)), "Changed normalized pair")
                    self.norm_checks += 1
                self.norm_hits[name] += 1
            return value

        return run

    @contextmanager
    def install(self):
        require(not self.used, "Cannot share across sampler calls")
        self.used = True
        with ExitStack() as hooks:
            hooks.enter_context(patch.object(self.encoder, "get_atom_reps", self._run))
            for name, module in self.norms.items():
                hooks.enter_context(
                    patch.object(module, "forward", self._normalize(name, module))
                )
            try:
                yield self
                if self._fixed is not None:
                    self._guard()
            finally:
                self._fixed = self._inputs_held = self._protected = None
                self._cl = self._plm = None
                self.normalized.clear()
