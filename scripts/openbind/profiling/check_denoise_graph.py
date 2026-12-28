"""Time a fresh denoiser graph per synthetic no-grad training rollout (H3C).

Run from a stock checkout with python -m scripts.openbind.profiling.check_denoise_graph
--hopper --tokens 384 --blocks 24. CPU mode checks staged inputs and indexed
broadcast only. Neither mode modifies the checkout.
"""

import argparse
import random
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from openfold3.core.model.layers import sequence_local_atom_attention as atom
from openfold3.core.model.structure import diffusion_module as stock
from openfold3.projects.of3_all_atom.config.model_config import model_config
from scripts.openbind.profiling.check_rollout_bias import relative_error
from scripts.openbind.profiling.check_rollout_replay import (
    emit,
    load_candidate,
    sample,
    training_autocast,
)


class CheckCapture(TorchDispatchMode):
    """CPU smoke guard for common graph breaks. CUDA capture remains decisive."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if (
            torch.Tag.dynamic_output_shape in func.tags
            or func == torch.ops.aten._local_scalar_dense.default
        ):
            raise RuntimeError(f"Potential graph break inside denoiser: {func}")
        return func(*args, **(kwargs or {}))


def gather_from(batch):
    # Use the decoder's fixed-shape operation for the encoder too. The stock
    # count-based repeat_interleave obtains the result size from a CUDA tensor.
    def broadcast(*, token_mask, num_atoms_per_token, token_feat, token_dim):
        if token_dim != -2 or num_atoms_per_token is not batch["num_atoms_per_token"]:
            raise AssertionError("Unexpected broadcast site")
        return atom.broadcast_token_feat_to_atoms_by_index(
            token_mask, batch["atom_to_token_index"], batch["atom_mask"], token_feat
        )

    return broadcast


class Denoise:
    """Scoped to one sampler invocation and its immutable conditioning cache."""

    def __init__(self, module):
        self.forward = module.forward
        self.calls = 0
        self.graph = None
        self.capture_ms = None

    def __call__(self, *, xl_noisy, t, **fixed):
        if torch.is_grad_enabled() or fixed["cache"] is None:
            raise AssertionError("Expected cached no-grad sampler")
        if self.calls == 0:
            start = perf_counter()
            self.fixed = fixed
            self.xl, self.t = xl_noisy.clone(), t.clone()
            if xl_noisy.is_cuda:
                # All arms run on the same warmed non-default stream. Do not
                # flush the process allocator or run GC on every new batch.
                self.graph = torch.cuda.CUDAGraph()
                self.graph.capture_begin()
                try:
                    self.output = self.forward(xl_noisy=self.xl, t=self.t, **fixed)
                finally:
                    self.graph.capture_end()
                self.capture_ms = (perf_counter() - start) * 1000
        else:
            if fixed.keys() != self.fixed.keys() or any(
                value is not self.fixed[k] for k, value in fixed.items()
            ):
                raise AssertionError("Conditioning changed within one sampler call")
            self.xl.copy_(xl_noisy)
            self.t.copy_(t)
        self.calls += 1
        if self.graph is None:
            with CheckCapture() if self.calls == 1 else nullcontext():
                return self.forward(xl_noisy=self.xl, t=self.t, **self.fixed)
        self.graph.replay()
        return self.output.clone()


@torch.no_grad()
def compare(models, data, order, seed, timed, *, training_amp=False):
    gpu = data["si_input"].is_cuda
    wall, peak, outputs, states = {}, {}, {}, {}
    capture_ms = None
    for arm in order:
        torch.manual_seed(seed)
        model = models["token" if arm.startswith("token") else "stock"]
        dm = model.diffusion_module
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        start = perf_counter()
        with ExitStack() as stack:
            if arm in ("token_gather", "gather", "denoise"):
                stack.enter_context(
                    patch.object(
                        atom,
                        "broadcast_token_feat_to_atoms",
                        gather_from(data["batch"]),
                    )
                )
            if arm == "denoise":
                replay = Denoise(dm)
                stack.enter_context(patch.object(dm, "forward", replay))
            with training_autocast() if training_amp else nullcontext():
                outputs[arm] = model(**data)
            if gpu:
                torch.cuda.synchronize()
        if arm == "denoise":
            if replay.calls != 20 or gpu != (replay.graph is not None):
                raise AssertionError("Unexpected denoiser dispatch")
            capture_ms = replay.capture_ms
            if gpu:
                replay.graph.reset()
            del replay
        if gpu:
            wall[arm] = 1000 * (perf_counter() - start)
            peak[arm] = (torch.cuda.max_memory_allocated() - base) / 2**20
        states[arm] = (
            torch.get_rng_state(),
            torch.cuda.get_rng_state() if gpu else None,
        )
    errors = {}
    for arm in order:
        if arm != "stock":
            torch.testing.assert_close(states["stock"], states[arm], atol=0, rtol=0)
            errors[arm] = relative_error(outputs["stock"], outputs[arm])
    emit(
        seed=seed,
        atoms=data["batch"]["atom_mask"].shape[-1],
        order=order,
        timed=timed,
        relative_l2=errors,
        rng_equal=True,
        wall_ms=wall,
        capture_host_ms=capture_ms,
        extra_peak_mib=peak,
    )
    if max(errors.values()) > (0.01 if gpu else 0.0):
        raise AssertionError("Exceeded synthetic output smoke guard")
    return wall, capture_ms


def trial(config, tokens, device, *, training_amp=False):
    gpu = device == "cuda"

    def build(src):
        dm = src.DiffusionModule(config=config.diffusion_module)
        return (
            src.SampleDiffusion(**config.sample_diffusion, diffusion_module=dm)
            .to(device)
            .train()
        )

    models = {"stock": build(stock)}
    with torch.no_grad():
        for layer in models["stock"].modules():
            if isinstance(layer, torch.nn.Linear):
                layer.weight.normal_(std=layer.in_features**-0.5)
    arms = ["stock", "gather", "denoise"]
    if gpu:
        # Compare to the actual H3B implementation with its graph already hot.
        source = load_candidate()
        models["token"] = build(source)
        models["token"].load_state_dict(models["stock"].state_dict(), strict=True)
        transformer = models["token"].diffusion_module.diffusion_transformer
        arms = ["stock", "token", "token_gather", "denoise"]

    batches = [sample(config, tokens, device)]
    for _ in range(10):
        batch = sample(config, tokens, device)
        if batch["batch"]["atom_mask"].shape != batches[0]["batch"]["atom_mask"].shape:
            batches.append(batch)
            break
    if len(batches) != 2:
        raise AssertionError("Expected two distinct atom counts")
    for i, data in enumerate(batches):
        compare(
            models,
            data,
            ["stock", "repeat", *arms[1:]],
            42 + i,
            False,
            training_amp=training_amp,
        )
    if not gpu:
        return
    hot = source._token_graphs[transformer]
    rows, captures = [], []
    for i in range(8):
        # Each arm occupies each position once for each atom count.
        j = (i // 2 + 2 * (i % 2)) % 4
        order = arms[j:] + arms[:j]
        wall, capture = compare(
            models, batches[i % 2], order, 44 + i, True, training_amp=training_amp
        )
        if hot is not source._token_graphs[transformer]:
            raise AssertionError("Token graph unexpectedly recaptured")
        rows.append(wall)
        captures.append(capture)
    emit(
        median_wall_ms={a: median(r[a] for r in rows) for a in arms},
        median_capture_host_ms=median(captures),
        median_paired_savings_vs_token_ms={
            a: median(r["token"] - r[a] for r in rows)
            for a in ("token_gather", "denoise")
        },
        denoise_wins_vs_token=sum(r["denoise"] < r["token"] for r in rows),
        denoise_wins_vs_token_gather=sum(
            r["denoise"] < r["token_gather"] for r in rows
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--training-amp", action="store_true")
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--tokens", type=int)
    args = parser.parse_args()
    if args.training_amp and not args.hopper:
        parser.error("--training-amp requires --hopper")
    blocks = args.blocks if args.blocks is not None else (24 if args.hopper else 2)
    tokens = args.tokens if args.tokens is not None else (384 if args.hopper else 12)
    if not (1 <= blocks <= 24 and 8 <= tokens <= 768):
        parser.error("Use 1–24 blocks and 8–768 tokens")
    device = "cpu"
    if args.hopper:
        from openfold3.entry_points.import_utils import _configure_torch_backend

        _configure_torch_backend()
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (
            9,
            0,
        ):
            parser.error("--hopper requires SM90")
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision("high")
        device = "cuda"
    torch.set_num_threads(2)
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    config = deepcopy(model_config.architecture)
    config.diffusion_module.diffusion_transformer.no_blocks = blocks
    scope = "synthetic SampleDiffusion.forward, fresh denoiser capture per rollout"
    if args.training_amp:
        scope += ", CUDA BF16 then FP32 autocast"
    emit(
        scope=scope,
        tokens=tokens,
        blocks=blocks,
        steps=20,
        device=torch.cuda.get_device_name() if args.hopper else "cpu",
        torch=torch.__version__,
        matmul=torch.get_float32_matmul_precision(),
        simulated=not args.hopper,
    )
    with torch.cuda.stream(torch.cuda.Stream()) if args.hopper else nullcontext():
        trial(config, tokens, device, training_amp=args.training_amp)


if __name__ == "__main__":
    main()
