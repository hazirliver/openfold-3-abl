"""Check CUDA graph replay of the token transformer inside an OF3 mini-rollout.

Run python -m scripts.openbind.profiling.check_rollout_graph --hopper --tokens 384.
Without --hopper this checks the fixture, staging and output lifetime on CPU.
"""

import argparse
import json
import random
import statistics
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from openfold3.core.model.structure import diffusion_module as stock
from openfold3.core.utils.tensor_utils import tensor_tree_map
from openfold3.projects.of3_all_atom.config.model_config import model_config
from scripts.openbind.profiling.check_rollout_bias import inputs, relative_error


@dataclass
class Rollout:
    pair: torch.Tensor
    mask: torch.Tensor
    steps: list[tuple[torch.Tensor, torch.Tensor]]


def emit(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def fixture(sampler, config, tokens, device):
    """Record the real, changing token inputs from all 20 synthetic steps."""
    args = tensor_tree_map(lambda t: t.to(device), inputs(config, tokens))
    args["noise_schedule"] = stock.create_noise_schedule(
        no_rollout_steps=config.shared.diffusion.no_mini_rollout_steps,
        **config.noise_schedule,
        dtype=torch.float32,
        device=device,
    )
    steps = []
    shared = {}

    def save(module, positional, kw):
        if (
            positional
            or not kw["use_high_precision_attention"]
            or kw["pair_bias_cache"] is not None
        ):
            raise AssertionError(
                "Expected uncached token transformer in high precision"
            )
        for name in ("z", "mask"):
            if kw[name] is not shared.setdefault(name, kw[name]):
                raise AssertionError(f"Expected fixed {name} throughout sampling")
        steps.append((kw["a"].clone(), kw["s"].clone()))

    transformer = sampler.diffusion_module.diffusion_transformer
    with transformer.register_forward_pre_hook(save, with_kwargs=True):
        result = sampler(**args)
    if not torch.isfinite(result).all() or len(steps) != 20:
        raise AssertionError("Invalid mini-rollout")
    if any(
        torch.equal(first, last)
        for first, last in zip(steps[0], steps[-1], strict=True)
    ):
        raise AssertionError("Activation and conditioning must both change over time")
    if any(t.dtype != torch.float32 for t in (*shared.values(), *steps[0])):
        raise AssertionError("Expected FP32 sampling")
    return Rollout(shared["z"], shared["mask"], steps)


def body(transformer, pair, mask, a, s):
    return transformer(a=a, s=s, z=pair, mask=mask, use_high_precision_attention=True)


def eager(transformer, batch):
    return [body(transformer, batch.pair, batch.mask, a, s) for a, s in batch.steps]


class StagedBody:
    """One set of graph-owned input buffers shared by sequential rollouts."""

    def __init__(self, transformer, batch):
        self.transformer = transformer
        self.pair = batch.pair.clone()
        self.mask = batch.mask.clone()
        self.a, self.s = (t.clone() for t in batch.steps[0])
        self.graph = None

    def forward(self):
        return body(self.transformer, self.pair, self.mask, self.a, self.s)

    def capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.forward()
        stream.synchronize()
        start = perf_counter()
        self.graph = torch.cuda.CUDAGraph()
        # One forward with stable addresses. No RNG calls or host reads.
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self.forward()
        torch.cuda.synchronize()
        return (perf_counter() - start) * 1000

    def run(self, batch):
        self.pair.copy_(batch.pair)
        self.mask.copy_(batch.mask)
        outputs = []
        for a, s in batch.steps:
            self.a.copy_(a)
            self.s.copy_(s)
            if self.graph is None:
                output = self.forward()
            else:
                self.graph.replay()
                output = self.output
            # Every replay writes the same address. Preserve each result.
            outputs.append(output.clone())
        return outputs


def compare(stock_outputs, staged_outputs):
    # All checks run outside the measured region.
    a = torch.stack(stock_outputs)
    b = torch.stack(staged_outputs)
    error = relative_error(a, b)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    return error


def benchmark(transformer, batches):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    t0 = perf_counter()
    replay = StagedBody(transformer, batches[0])
    capture_ms = replay.capture()
    setup_ms = (perf_counter() - t0) * 1000
    emit(
        capture_ms=capture_ms,
        setup_including_buffers_warmup_capture_ms=setup_ms,
        retained_mib=(torch.cuda.memory_allocated() - base) / 2**20,
        reserved_delta_mib=(torch.cuda.memory_reserved() - reserved) / 2**20,
        setup_peak_extra_mib=(torch.cuda.max_memory_allocated() - base) / 2**20,
    )
    samples = []
    # Alternate both workloads and execution order independently.
    for i in range(10):
        batch_id = i % 2
        batch = batches[batch_id]
        order = ("eager", "graph") if i % 4 in (0, 3) else ("graph", "eager")
        timings = {}
        peaks = {}
        outputs = {}
        for arm in order:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = perf_counter()
            outputs[arm] = (
                eager(transformer, batch) if arm == "eager" else replay.run(batch)
            )
            torch.cuda.synchronize()
            timings[arm] = (perf_counter() - start) * 1000
            peaks[arm] = (torch.cuda.max_memory_allocated() - base) / 2**20
        error = compare(outputs["eager"], outputs["graph"])
        row = dict(
            batch=batch_id,
            order=order,
            warmup=i < 2,
            wall_ms=timings,
            extra_peak_mib=peaks,
            relative_l2=error,
            speedup=timings["eager"] / timings["graph"],
        )
        emit(**row)
        if i >= 2:
            samples.append(row)
    saving = statistics.median(
        r["wall_ms"]["eager"] - r["wall_ms"]["graph"] for r in samples
    )
    return dict(
        pairs=len(samples),
        median_wall_ms={
            arm: statistics.median(r["wall_ms"][arm] for r in samples)
            for arm in ("eager", "graph")
        },
        median_paired_speedup=statistics.median(r["speedup"] for r in samples),
        median_saved_ms=saving,
        setup_break_even_rollouts=setup_ms / saving if saving > 0 else None,
        max_relative_l2=max(r["relative_l2"] for r in samples),
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--blocks", type=int)
    args = parser.parse_args()
    tokens = args.tokens if args.tokens is not None else (384 if args.hopper else 12)
    blocks = args.blocks if args.blocks is not None else (24 if args.hopper else 2)
    if not 8 <= tokens <= 768 or not 1 <= blocks <= 24:
        parser.error("Use 8–768 tokens and 1–24 blocks")
    device = "cpu"
    if args.hopper:
        from openfold3.entry_points.import_utils import _configure_torch_backend

        _configure_torch_backend()
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (
            9,
            0,
        ):
            parser.error("--hopper requires a Hopper SM90 GPU")
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision("high")
        device = "cuda"
    torch.set_num_threads(2)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    config = deepcopy(model_config.architecture)
    config.diffusion_module.diffusion_transformer.no_blocks = blocks
    dm = stock.DiffusionModule(config=config.diffusion_module)
    # Initialize synthetic weights once. Zero-initialized output layers would
    # otherwise make the transformer an identity and hide stale inputs.
    for layer in dm.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.weight.normal_(std=layer.in_features**-0.5)
    sampler = (
        stock.SampleDiffusion(**config.sample_diffusion, diffusion_module=dm)
        .to(device)
        .train()
    )
    emit(
        scope="20 token transformer calls on synthetic rollout traces",
        device=torch.cuda.get_device_name() if args.hopper else "cpu",
        tokens=tokens,
        blocks=blocks,
        torch=torch.__version__,
        matmul=torch.get_float32_matmul_precision(),
    )
    batches = [fixture(sampler, config, tokens, device) for _ in range(2)]
    if torch.equal(batches[0].pair, batches[1].pair):
        raise AssertionError("Repeated pair tensor")
    # A second padded key on the replay checks mask updates independently.
    batches[1].mask = batches[1].mask.clone()
    batches[1].mask[..., -2] = 0
    transformer = dm.diffusion_transformer
    cpu_rng = torch.get_rng_state()
    versions = [(p.data_ptr(), p._version) for p in transformer.parameters()]
    if args.hopper:
        cuda_rng = torch.cuda.get_rng_state()
        result = benchmark(transformer, batches)
        torch.testing.assert_close(cuda_rng, torch.cuda.get_rng_state(), atol=0, rtol=0)
    else:
        replay = StagedBody(transformer, batches[0])
        for batch in (batches[0], batches[1], batches[0]):
            compare(eager(transformer, batch), replay.run(batch))
        result = dict(cpu_staging_only=True)
    torch.testing.assert_close(cpu_rng, torch.get_rng_state(), atol=0, rtol=0)
    if versions != [(p.data_ptr(), p._version) for p in transformer.parameters()]:
        raise AssertionError("Parameter storage or version changed")
    emit(**result, rng_equal=True, weights_unchanged=True)


if __name__ == "__main__":
    main()
