"""Shadow a training sampler with two disposable replays outside any timing.

The original output is always the one delivered to training. Every replay
starts at the original RNG state, including the model's private generator.
No rollout tensors or RNG state go into the diagnostic receipt.
"""

import json
import math
import random
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.graph_depth import require
from scripts.openbind.profiling.sampler_atoms import AtomReuse
from scripts.openbind.profiling.sampler_gather import GatherAudit
from scripts.openbind.profiling.sampler_mask import MaskEvidence
from scripts.openbind.profiling.sampler_schedule import ScheduleCache
from scripts.openbind.profiling.sampler_transfer import TransferEvidence


def sources(plan):
    rerun.validate_stack_index(plan)
    folder = Path(__file__).resolve().parent
    for name in (
        "sampler_probe",
        "sampler_schedule",
        "sampler_mask",
        "sampler_gather",
        "sampler_atoms",
        "sampler_transfer",
    ):
        path = folder / (name + ".py")
        require(
            path.resolve(strict=True) == path
            and rerun.sha(path) == plan[name + "_sha256"],
            "Unexpected sampler probe source",
        )


def unique(items):
    data = dict(items)
    require(len(data) == len(items), "Repeated sampler field")
    return data


class Draw:
    def __init__(self, model, device):
        import numpy as np
        import torch

        self.device = device
        self.python = random.getstate()
        self.legacy = np.random.get_state()
        self.private = deepcopy(model.synced_generator.bit_generator.state)
        self.cpu = torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

    def restore(self, model):
        import numpy as np
        import torch

        random.setstate(self.python)
        np.random.set_state(self.legacy)
        model.synced_generator.bit_generator.state = deepcopy(self.private)
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state(self.cuda, self.device)

    def check(self, model):
        import torch

        other = Draw(model, self.device)
        require(
            self.python == other.python
            and self.legacy[0] == other.legacy[0]
            and self.legacy[1].tobytes() == other.legacy[1].tobytes()
            and self.legacy[2:] == other.legacy[2:]
            and self.private == other.private
            and torch.equal(self.cpu, other.cpu)
            and (self.cuda is None or torch.equal(self.cuda, other.cuda)),
            "Sampler changed RNG consumption",
        )


def versions(sampler, inputs):
    import torch

    def visit(x):
        if isinstance(x, torch.Tensor):
            yield id(x), x._version, x.data_ptr()
        elif isinstance(x, dict):
            for value in x.values():
                yield from visit(value)
        elif isinstance(x, (tuple, list)):
            for value in x:
                yield from visit(value)

    return tuple(visit((inputs, tuple(sampler.parameters()), tuple(sampler.buffers()))))


def same_layout(a, b):
    return (a.device, a.dtype, a.shape, a.stride()) == (
        b.device,
        b.dtype,
        b.shape,
        b.stride(),
    )


def exact(a, b):
    import torch

    return same_layout(a, b) and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def compare(a, b):
    import torch

    require(same_layout(a, b) and not b.requires_grad, "Sampler layout mismatch")
    scale = a.float().norm().item()
    require(math.isfinite(scale) and scale > 0, "Invalid original output")
    relative = (a.float() - b.float()).norm().item() / scale
    # Same diagnostic screen as check_denoise_graph. A repeat is measured
    # independently because CUDA scatter addition can differ between passes.
    match = exact(a, b)
    require(
        torch.isfinite(b).all().item() and (relative <= 0.01 if a.is_cuda else match),
        "Sampler output exceeds the diagnostic bound",
    )
    return dict(exact=match, relative=relative)


class SamplerProbe:
    def __init__(self, model, datamodule):
        self.model = model
        sampler = model.sample_diffusion
        self.stock = sampler.forward
        self.cache = ScheduleCache(sampler)
        self.mask = MaskEvidence()
        self.transfer = TransferEvidence(datamodule, audit=True)
        self.rows = []
        self.pending = self.current = None
        self.hooks = ExitStack()
        embed = model.input_embedder.forward

        def observed(*args, **kwargs):
            with self.mask.observe():
                return embed(*args, **kwargs)

        with ExitStack() as setup:
            setup.enter_context(self.transfer.install())
            setup.enter_context(patch.object(model.input_embedder, "forward", observed))
            setup.callback(
                sampler.register_forward_pre_hook(self.before, with_kwargs=True).remove
            )
            setup.callback(
                sampler.register_forward_hook(self.after, with_kwargs=True).remove
            )
            self.hooks = setup.pop_all()

    def before(self, sampler, args, data):
        import torch

        require(
            self.current is not None
            and self.pending is None
            and not args
            and sampler.training
            and not torch.is_grad_enabled()
            and data["no_rollout_samples"] == 1
            and len(data["noise_schedule"]) == 21,
            "Expected one no-grad training rollout",
        )
        self.pending = (
            Draw(self.model, data["si_input"].device),
            versions(sampler, data),
        )

    def after(self, sampler, args, data, output):
        start, version = self.pending
        end = Draw(self.model, start.device)
        rank, step = self.current
        si = data["si_input"]
        schedule = data["noise_schedule"]
        try:
            require(
                versions(sampler, data) == version
                and not output.requires_grad
                and output.shape == (*data["batch"]["atom_mask"].shape, 3),
                "Unexpected stock sampler state",
            )
            start.restore(self.model)
            repeat = self.stock(**data)
            end.check(self.model)
            reference = compare(output, repeat)
            require(versions(sampler, data) == version, "Stock repeat mutated inputs")
            start.restore(self.model)
            batch, mask = self.mask.prepare(data["batch"])
            transfer = self.transfer.take(batch)
            audit = GatherAudit(batch)
            previous = self.cache.counts.copy()
            cached = self.cache.create(
                no_rollout_steps=20,
                **self.model.config.architecture.noise_schedule,
                dtype=si.dtype,
                device=si.device,
            )
            require(
                exact(schedule, cached)
                and self.cache.decisions(cached)
                == tuple(bool(v > sampler.gamma_min) for v in schedule[1:]),
                "Staged schedule or decisions disagree with stock",
            )
            reuse = AtomReuse(sampler, compare=exact, norms=True)
            with self.cache.install(), audit.install(), reuse.install():
                replay = self.stock(**dict(data, noise_schedule=cached, batch=batch))
            # The staged tensor is outside the original inputs. Check even the
            # last use before the probe releases the cache.
            self.cache.decisions(cached)
            end.check(self.model)
            staged = compare(output, replay)
            require(versions(sampler, data) == version, "Candidate mutated inputs")
            self.rows.append(
                dict(
                    rank=rank,
                    step=step,
                    cuda=output.is_cuda,
                    crop=batch["token_mask"].shape[-1],
                    atoms=output.shape[-2],
                    mask=mask,
                    transfer=transfer,
                    schedule=dict(self.cache.counts - previous),
                    gather=dict(audit.counts),
                    reuse=dict(
                        atom_hits=reuse.hits,
                        atom_checks=reuse.checks,
                        encoder_hits=reuse.norm_hits["encoder"],
                        decoder_hits=reuse.norm_hits["decoder"],
                        norm_checks=reuse.norm_checks,
                        atom_bytes=reuse.retained,
                        norm_bytes=reuse.norm_bytes,
                    ),
                    stock=reference,
                    candidate=staged,
                )
            )
        finally:
            end.restore(self.model)
            self.pending = self.current = None
        end.check(self.model)
        # No return value from a PyTorch forward hook preserves the original.

    def advance(self, step, rank, out):
        require(
            self.pending is self.current is None
            and step == 201 + len(self.rows) <= 206,
            "Unexpected sampler boundary",
        )
        if step == 206:
            self.remove()
            validate(self.rows, rank)
            with (out / "sampler-checks.json").open("x") as stream:
                json.dump(self.rows, stream, allow_nan=False)
        else:
            self.current = rank, step

    def remove(self):
        self.hooks.close()
        self.mask = MaskEvidence()
        self.pending = self.current = None


def validate(rows, rank):
    require(type(rows) is list and len(rows) == 5, "Missing sampler evidence")
    for step, row in enumerate(rows, 201):
        require(
            type(row) is dict
            and row.keys()
            == {
                "rank",
                "step",
                "cuda",
                "crop",
                "atoms",
                "mask",
                "transfer",
                "schedule",
                "gather",
                "reuse",
                "stock",
                "candidate",
            }
            and all(type(row[k]) is int for k in ("rank", "step", "crop", "atoms"))
            and (row["rank"], row["step"], row["crop"]) == (rank, step, 768)
            and row["cuda"] is True
            and row["atoms"] > 0
            and row["transfer"] in ("verified", "stale", "unverified")
            and row["mask"] in ("missing", "omitted", "nonempty", "unverified"),
            "Wrong sampler scope",
        )
        schedule = row["schedule"]
        gather = row["gather"]
        require(
            type(schedule) is dict
            and schedule == {"staged": 1, "builds" if step == 201 else "hits": 1}
            and type(gather) is dict
            and gather.keys() == {"checked", "fallbacks"}
            and all(
                type(x) is int and x >= 0
                for x in (*schedule.values(), *gather.values())
            )
            and sum(gather.values()) == 20,
            "Incomplete sampler coverage",
        )
        require(
            row["transfer"] != "verified" or gather["checked"] == 20,
            "Verified transfer did not reproduce the indexed broadcast",
        )
        # FP32 reference shapes for the pinned single-sample mini-rollout.
        n = row["atoms"]
        pair_bytes = ((n + 31) // 32) * 32 * 128 * 16 * 4
        require(
            type(row["reuse"]) is dict
            and all(type(v) is int for v in row["reuse"].values())
            and row["reuse"]
            == dict(
                atom_hits=19,
                atom_checks=57,
                encoder_hits=19,
                decoder_hits=19,
                norm_checks=38,
                atom_bytes=n * 128 * 4 + pair_bytes,
                norm_bytes=2 * pair_bytes,
            ),
            "Incomplete atom reuse checks or unexpected shape",
        )
        for key in ("stock", "candidate"):
            result = row[key]
            require(
                type(result) is dict
                and result.keys() == {"exact", "relative"}
                and type(result["exact"]) is bool
                and type(result["relative"]) is float
                and 0 <= result["relative"] <= 0.01
                and (not result["exact"] or result["relative"] == 0),
                "Invalid sampler error",
            )


def verify(plan, attempt):
    sources(plan)
    paths = [attempt / f"rank-{rank}/sampler-checks.json" for rank in range(8)]
    require(
        sorted(attempt.glob("rank-*/sampler-checks.json")) == paths
        and all(path.resolve(strict=True) == path and path.is_file() for path in paths),
        "Missing or linked sampler evidence",
    )
    rows = [json.loads(path.read_bytes(), object_pairs_hook=unique) for path in paths]
    for rank, records in enumerate(rows):
        validate(records, rank)
    return rows
