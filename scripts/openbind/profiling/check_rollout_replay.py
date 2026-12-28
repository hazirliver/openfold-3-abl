"""Compare stock and graphed SampleDiffusion on synthetic inputs.

Run from a stock checkout with --hopper --tokens 384 --blocks 24 for CUDA.
Add --training-amp to reproduce the trainer's BF16 context and the sampler's
inner CUDA FP32 autocast while keeping the synthetic tensor dtypes unchanged.
CPU mode checks eager fallbacks and simulates buffer reuse without CUDA.
"""

import argparse
import importlib.util
import json
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from weakref import ref

import numpy as np
import torch

from openfold3.core.model.structure import diffusion_module as stock
from openfold3.core.utils.tensor_utils import tensor_tree_map
from openfold3.projects.of3_all_atom.config.model_config import model_config
from scripts.openbind.profiling.check_rollout_bias import check, inputs, relative_error


def load_candidate():
    rel = Path("openfold3/core/model/structure/diffusion_module.py")
    here = Path(__file__).resolve()
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / rel
        target.parent.mkdir(parents=True)
        shutil.copyfile(here.parents[3] / rel, target)
        subprocess.run(
            ["git", "apply", str(here.with_name("rollout-graph.patch"))],
            cwd=directory,
            check=True,
        )
        spec = importlib.util.spec_from_file_location("rollout_graph", target)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: module}):
            spec.loader.exec_module(module)
        return module


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def cpu_staging(stack, source, module):
    """Simulate CUDA capture only. Exercise the candidate's real input copies."""
    prepare = module.prepare_cache

    def fixture(*args, **kwargs):
        cache = prepare(*args, **kwargs)
        cache.allow_graph = True
        return cache

    def fake_capture(self, key, transformer, a, s, z, mask):
        self.key = key
        self.a, self.s, self.z, self.mask = (t.clone() for t in (a, s, z, mask))
        self.output = torch.empty_like(a)

        def replay():
            self.output.copy_(
                transformer(
                    a=self.a,
                    s=self.s,
                    z=self.z,
                    mask=self.mask,
                    use_high_precision_attention=True,
                )
            )

        self.graph = SimpleNamespace(replay=replay)

    stack.enter_context(patch.object(source._TokenReplay, "__init__", fake_capture))
    stack.enter_context(patch.object(module, "prepare_cache", fixture))
    stack.enter_context(
        patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=0)
        )
    )


def sample(config, tokens, device, steps=20):
    data = tensor_tree_map(lambda t: t.to(device), inputs(config, tokens))
    data["noise_schedule"] = stock.create_noise_schedule(
        no_rollout_steps=steps,
        **config.noise_schedule,
        dtype=torch.float32,
        device=device,
    )
    return data


def check_fallbacks(models, config, device):
    data = sample(config, 12, device, steps=2)
    for training, gradients in ((False, False), (True, True), (True, False)):
        if training and not gradients and device == "cuda":
            continue
        results = []
        for module in models.values():
            torch.manual_seed(44)
            result = check(module, data, training, gradients, False)
            if device == "cuda":
                result.append(torch.cuda.get_rng_state())
            results.append(result)
        for a, b in zip(*results, strict=True):
            if a.dtype == torch.uint8 or device == "cpu":
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            elif relative_error(a, b) > 0.01:
                raise AssertionError("Unexpected fallback error")
        emit(
            eager_fallback=True, training=training, gradients=gradients, rng_equal=True
        )
    for module in models.values():
        module.train()


@contextmanager
def training_autocast():
    """Reproduce the CUDA autocast state seen by OpenFold3._rollout."""
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if (
            not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") != torch.bfloat16
        ):
            raise AssertionError("Expected the outer trainer BF16 autocast")
        with torch.amp.autocast("cuda", dtype=torch.float32):
            if (
                not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.float32
            ):
                raise AssertionError("This probe requires active inner FP32 autocast")
            yield


@torch.no_grad()
def paired(models, data, seed, order, *, timed=False, training_amp=False):
    gpu = data["si_input"].is_cuda
    outputs = {}
    states = {}
    elapsed = {}
    peaks = {}
    for arm in order:
        torch.manual_seed(seed)
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        start = perf_counter()
        with training_autocast() if training_amp else nullcontext():
            outputs[arm] = models[arm](**data)
        if gpu:
            torch.cuda.synchronize()
            elapsed[arm] = (perf_counter() - start) * 1000
            peaks[arm] = (torch.cuda.max_memory_allocated() - base) / 2**20
        states[arm] = (
            torch.get_rng_state(),
            torch.cuda.get_rng_state() if gpu else None,
        )
    torch.testing.assert_close(states["stock"], states["graph"], atol=0, rtol=0)
    error = relative_error(outputs["stock"], outputs["graph"])
    row = dict(seed=seed, timed=timed, order=order, relative_l2=error, rng_equal=True)
    if gpu:
        row.update(
            wall_ms=elapsed,
            extra_peak_mib=peaks,
            speedup=elapsed["stock"] / elapsed["graph"],
        )
    emit(**row)
    if error > (0.01 if gpu else 0.0):
        raise AssertionError("Output discrepancy exceeds synthetic smoke guard")
    return row, outputs["stock"]


def trial(source, models, config, tokens, device, *, training_amp=False):
    gpu = device == "cuda"
    compare = partial(paired, models, training_amp=training_amp)
    data = sample(config, tokens, device)
    other = sample(config, tokens, device)
    transformer = models["graph"].diffusion_module.diffusion_transformer
    order = ("stock", "graph")
    # Count dispatch without retaining inputs from all 20 forwards in a mock.
    original = source._TokenReplay.run
    calls = 0

    def counted(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    with patch.object(source._TokenReplay, "run", counted):
        _, before = compare(data, 45, order)
        if calls != 20:
            raise AssertionError(f"Expected 20 graph replays, got {calls}")
    first = ref(source._token_graphs[transformer])
    # Match in-place optimizer writes and EMA swaps by load_state_dict.
    weights = [
        model.diffusion_module.diffusion_transformer.blocks[
            0
        ].attention_pair_bias.linear_z.weight
        for model in models.values()
    ]
    saved = weights[0].detach().clone()
    with torch.no_grad():
        for weight in weights:
            weight.neg_()
    _, after = compare(data, 45, order)
    if torch.equal(before, after):
        raise AssertionError("Parameter perturbation had no effect")
    with torch.no_grad():
        weights[0].copy_(saved)
    models["graph"].load_state_dict(models["stock"].state_dict(), strict=True)
    _, restored = compare(data, 45, order)
    repeat_error = relative_error(before, restored)
    if repeat_error > (0.01 if gpu else 0.0):
        raise AssertionError("Stock repeat after restoration is unstable")
    compare(other, 46, order[::-1])
    if first() is not source._token_graphs[transformer]:
        raise AssertionError("Graph recaptured for same shape after in-place write")
    emit(replay_calls=20, in_place_reuse=True, stock_repeat_l2=repeat_error)
    if gpu:
        samples = []
        for i in range(8):
            row, _ = compare(
                data if i % 2 == 0 else other,
                47 + i,
                order if i % 4 in (0, 3) else order[::-1],
                timed=True,
            )
            samples.append(row)
        emit(
            pairs=len(samples),
            median_wall_ms={
                arm: statistics.median(r["wall_ms"][arm] for r in samples)
                for arm in order
            },
            median_paired_speedup=statistics.median(r["speedup"] for r in samples),
            median_saved_ms=statistics.median(
                r["wall_ms"]["stock"] - r["wall_ms"]["graph"] for r in samples
            ),
            max_relative_l2=max(r["relative_l2"] for r in samples),
        )

    # Keep the Parameter object but force a different address.
    with torch.no_grad():
        weights[1].set_(weights[1].clone())
    compare(data, 55, order)
    if first() is source._token_graphs[transformer]:
        raise AssertionError("Stale graph after parameter storage replacement")
    second = ref(source._token_graphs[transformer])
    compare(sample(config, 16 if tokens != 16 else 12, device), 56, order)
    if second() is source._token_graphs[transformer] or len(source._token_graphs) != 1:
        raise AssertionError("Shape change must replace the previous graph")
    emit(
        storage_change_recaptured=True,
        shape_change_recaptured=True,
        live_graphs=1,
        simulated=not gpu,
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
    source = load_candidate()
    models = {}
    for arm, src in (("stock", stock), ("graph", source)):
        dm = src.DiffusionModule(config=config.diffusion_module)
        models[arm] = src.SampleDiffusion(
            **config.sample_diffusion, diffusion_module=dm
        ).to(device)
    with torch.no_grad():
        for layer in models["stock"].modules():
            if isinstance(layer, torch.nn.Linear):
                layer.weight.normal_(std=layer.in_features**-0.5)
    models["graph"].load_state_dict(models["stock"].state_dict(), strict=True)
    if tuple(dict(models["stock"].named_parameters())) != tuple(
        dict(models["graph"].named_parameters())
    ):
        raise AssertionError("Parameter order changed")
    scope = "synthetic SampleDiffusion.forward"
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
    check_fallbacks(models, config, device)
    with ExitStack() as stack:
        if not args.hopper:
            cpu_staging(stack, source, models["graph"].diffusion_module)
        trial(source, models, config, tokens, device, training_amp=args.training_amp)
    check_fallbacks(models, config, device)


if __name__ == "__main__":
    main()
