"""Disposable timing path for validated single-sample no-grad training rollouts.

Install before phase instrumentation. Charge the data-module check to transfer,
the mask observer to embedding and all cache construction to the parent rollout.
No reference replay or device comparisons belong on this path.
"""

from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

from scripts.openbind.profiling.graph_depth import require
from scripts.openbind.profiling.sampler_atoms import AtomReuse
from scripts.openbind.profiling.sampler_mask import MaskEvidence
from scripts.openbind.profiling.sampler_schedule import ScheduleCache
from scripts.openbind.profiling.sampler_transfer import PreparedGather, TransferEvidence


class Candidate:
    def __init__(self, model, datamodule, *, reuse):
        require(type(reuse) is bool, "Choose whether to reuse atom conditioning")
        self.model = model
        self.reuse = reuse
        self.transfer = TransferEvidence(datamodule, audit=False)
        self.mask = MaskEvidence()
        self.cache = ScheduleCache(model.sample_diffusion)
        self._rollout = model._rollout
        self._sample = model.sample_diffusion.forward
        self._embed = model.input_embedder.forward
        self._pending = None
        self.rows = []

    def _run(self, **data):
        import torch

        require(
            not torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled()
            and self.model.sample_diffusion.training
            and data["no_rollout_samples"] == 1
            and len(data["noise_schedule"]) == 21,
            "Unexpected training sampler",
        )
        batch, mask = self.mask.prepare(data["batch"])
        gather = PreparedGather(self.transfer, batch)
        reuse = None
        with ExitStack() as hooks:
            hooks.enter_context(gather.install())
            if self.reuse and gather.status == "verified":
                reuse = AtomReuse(self.model.sample_diffusion, compare=None, norms=True)
                hooks.enter_context(reuse.install())
            result = self._sample(**dict(data, batch=batch))
        self.cache.decisions(data["noise_schedule"])
        self._pending = dict(
            atoms=batch["atom_mask"].shape[-1],
            mask=mask,
            transfer=gather.status,
            gather=dict(gather.counts),
            atom_hits=reuse.hits if reuse else 0,
            encoder_hits=reuse.norm_hits["encoder"] if reuse else 0,
            decoder_hits=reuse.norm_hits["decoder"] if reuse else 0,
            payload_bytes=reuse.retained + reuse.norm_bytes if reuse else 0,
        )
        return result

    @contextmanager
    def install(self):
        active = False

        @wraps(self._embed)
        def embed(*args, **kwargs):
            with self.mask.observe():
                return self._embed(*args, **kwargs)

        @wraps(self._sample)
        def sample(*args, **kwargs):
            if not active:
                return self._sample(*args, **kwargs)
            require(not args and self._pending is None, "Unexpected sampler reentry")
            return self._run(**kwargs)

        @wraps(self._rollout)
        def rollout(*args, **kwargs):
            nonlocal active
            if not self.model.training:
                return self._rollout(*args, **kwargs)
            require(not active and self._pending is None, "Reentered rollout")
            previous = self.cache.counts.copy()
            active = True
            try:
                with self.cache.install():
                    result = self._rollout(*args, **kwargs)
                require(self._pending is not None, "Missing sampler")
                schedule = dict(self.cache.counts - previous)
                require(
                    schedule in ({"builds": 1, "staged": 1}, {"hits": 1, "staged": 1}),
                    "Unexpected parent schedule behavior",
                )
                self.rows.append(dict(self._pending, schedule=schedule))
                return result
            finally:
                active = False
                self._pending = None

        require(
            self.model._rollout == self._rollout
            and self.model.input_embedder.forward == self._embed
            and self.model.sample_diffusion.forward == self._sample,
            "Expected original sampler hooks",
        )
        with (
            self.transfer.install(),
            patch.object(self.model.input_embedder, "forward", embed),
            patch.object(self.model.sample_diffusion, "forward", sample),
            patch.object(self.model, "_rollout", rollout),
        ):
            try:
                yield self
            finally:
                self.mask = MaskEvidence()
