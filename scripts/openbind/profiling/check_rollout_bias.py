"""Check H3 against a stock checkout using a temporary module and synthetic data.

Run python -m scripts.openbind.profiling.check_rollout_bias from the OF3 root.
Use --blocks 24 to check the production transformer depth. The default uses
two blocks, all 20 sampling steps, and the stock channel dimensions.
Add --hopper --tokens 384 --blocks 24 to compare the complete training
SampleDiffusion forward on a single H100, excluding trunk and heads.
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
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from openfold3.core.model.structure import diffusion_module as stock
from openfold3.core.utils.tensor_utils import tensor_tree_map
from openfold3.projects.of3_all_atom.config.model_config import model_config
from openfold3.tests.utils.data_utils import random_of3_features


def load_candidate():
    rel = Path("openfold3/core/model/structure/diffusion_module.py")
    here = Path(__file__).resolve()
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / rel
        target.parent.mkdir(parents=True)
        shutil.copyfile(here.parents[3] / rel, target)
        subprocess.run(
            ["git", "apply", str(here.with_name("rollout-bias.patch"))],
            cwd=directory,
            check=True,
        )
        spec = importlib.util.spec_from_file_location("rollout_bias", target)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: module}):
            spec.loader.exec_module(module)
        return module


def inputs(config, tokens):
    batch = random_of3_features(batch_size=1, n_token=tokens, n_msa=8, n_templ=4)
    # A padded token contributes no atoms. Keep packed atom arrays consistent
    # with the broadcast from token features in the reference encoder.
    total = batch["atom_mask"].shape[-1]
    valid = total - int(batch["num_atoms_per_token"][0, -1])
    batch["token_mask"][..., -1] = 0
    batch["num_atoms_per_token"][..., -1] = 0

    def prepare(t):
        if t.ndim >= 2 and t.shape[1] == total:
            t = t[:, :valid]
        return t.unsqueeze(1)

    return dict(
        batch=tensor_tree_map(prepare, batch),
        si_input=torch.randn(1, 1, tokens, config.shared.c_s_input),
        si_trunk=torch.randn(1, 1, tokens, config.shared.c_s),
        zij_trunk=torch.randn(
            1, 1, tokens, tokens, config.shared.c_z, requires_grad=True
        ),
        no_rollout_samples=1,
        use_conditioning=True,
        use_high_precision_attention=True,
    )


def check(module, data, training, gradients, expect_cache):
    module.train(training)
    dm = module.diffusion_module
    transformer = dm.diffusion_transformer
    project = transformer.blocks[0].attention_pair_bias.linear_z
    with (
        torch.set_grad_enabled(gradients),
        patch.object(
            transformer,
            "prepare_pair_bias_cache",
            wraps=transformer.prepare_pair_bias_cache,
        ) as cache,
        patch.object(project, "forward", wraps=project.forward) as bias,
    ):
        result = module(**data)
        steps = data["noise_schedule"].numel() - 1
        if cache.call_count != int(expect_cache) or bias.call_count != (
            1 if expect_cache else steps
        ):
            raise AssertionError(f"Bad dispatch {cache.call_count=} {bias.call_count=}")
        if not torch.isfinite(result).all() or result.abs().max() == 0:
            raise AssertionError("Invalid sample")
        out = [result.detach(), torch.get_rng_state()]
        if gradients:
            grad = torch.autograd.grad(
                result.square().mean(), (data["zij_trunk"], project.weight)
            )
            if any(not torch.isfinite(g).all() or g.abs().max() == 0 for g in grad):
                raise AssertionError("Invalid gradient")
            out.extend(grad)
        return out


def relative_error(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(b).all():
        raise ValueError("Invalid rollout output")
    norm = a.float().norm()
    if not torch.isfinite(norm) or norm == 0:
        raise ValueError("Degenerate stock rollout")
    return ((a.float() - b.float()).norm() / norm).item()


@torch.no_grad()
def bench_hopper(reference, actual, config, data):
    """Match training's FP32 rollout inside BF16 mixed precision."""
    models = {"stock": reference.train().cuda(), "cached": actual.train().cuda()}
    data = tensor_tree_map(lambda t: t.cuda(), data)
    steps = config.shared.diffusion.no_mini_rollout_steps
    data["noise_schedule"] = stock.create_noise_schedule(
        no_rollout_steps=steps,
        **config.noise_schedule,
        dtype=data["si_input"].dtype,
        device="cuda",
    )
    info = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        matmul=torch.get_float32_matmul_precision(),
        tokens=data["si_input"].shape[-2],
        atoms=data["batch"]["atom_mask"].shape[-1],
        steps=steps,
        blocks=len(reference.diffusion_module.diffusion_transformer.blocks),
        scope="synthetic no-grad SampleDiffusion.forward",
    )
    print(json.dumps(info), flush=True)
    # Verify dispatch outside the timed region. Compare to a stock repeat,
    # since the training encoder can use a CUDA scatter reduction.
    warm = []
    for arm in ("stock", "stock", "cached"):
        torch.manual_seed(42)
        with torch.autocast("cuda", enabled=False):
            output, cpu_state = check(models[arm], data, True, False, arm == "cached")
        warm.append((output, cpu_state, torch.cuda.get_rng_state()))
    for _, cpu_state, cuda_state in warm[1:]:
        torch.testing.assert_close(cpu_state, warm[0][1], atol=0, rtol=0)
        torch.testing.assert_close(cuda_state, warm[0][2], atol=0, rtol=0)
    repeat_error = relative_error(warm[0][0], warm[1][0])
    cache_error = relative_error(warm[0][0], warm[2][0])
    print(
        json.dumps(
            dict(
                stock_repeat_l2=repeat_error,
                cached_l2=cache_error,
                rng_equal=True,
                dispatch_verified=True,
            )
        ),
        flush=True,
    )
    # Synthetic smoke guard only. Numerical qualification needs real inputs.
    if max(repeat_error, cache_error) > 0.01:
        raise ValueError("Warmup relative L2 exceeded 1%")
    del warm, output
    samples = []
    # Hold CPU and device RNG fixed within each pair. Include cache creation
    # and all denoising steps in synchronized elapsed time.
    for i in range(8):
        order = ("stock", "cached") if i % 2 == 0 else ("cached", "stock")
        elapsed = {}
        peak = {}
        outputs = {}
        states = {}
        for arm in order:
            torch.manual_seed(43 + i)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            with torch.autocast("cuda", enabled=False):
                start = perf_counter()
                outputs[arm] = models[arm](**data)
                torch.cuda.synchronize()
                elapsed[arm] = (perf_counter() - start) * 1000
            peak[arm] = (torch.cuda.max_memory_allocated() - base) / 2**20
            states[arm] = (torch.get_rng_state(), torch.cuda.get_rng_state())
        for a, b in zip(states["stock"], states["cached"], strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        error = relative_error(outputs["stock"], outputs["cached"])
        row = dict(
            seed=43 + i,
            warmup=i < 2,
            order=order,
            wall_ms=elapsed,
            extra_peak_mib=peak,
            relative_l2=error,
            rng_equal=True,
            speedup=elapsed["stock"] / elapsed["cached"],
        )
        print(json.dumps(row, allow_nan=False), flush=True)
        if error > 0.01:
            raise ValueError("Rollout relative L2 exceeded 1%")
        if i >= 2:
            samples.append(row)
    result = dict(
        pairs=len(samples),
        median_wall_ms={
            arm: statistics.median(r["wall_ms"][arm] for r in samples) for arm in models
        },
        median_paired_speedup=statistics.median(r["speedup"] for r in samples),
        max_relative_l2=max(r["relative_l2"] for r in samples),
    )
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--tokens", type=int)
    args = parser.parse_args()
    if not 1 <= args.blocks <= 24:
        parser.error("--blocks must be between 1 and 24")
    if args.tokens is not None and not 8 <= args.tokens <= 768:
        parser.error("--tokens must be between 8 and 768")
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
    torch.set_num_threads(2)
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    config = deepcopy(model_config.architecture)
    config.diffusion_module.diffusion_transformer.no_blocks = args.blocks
    candidate = load_candidate()

    def build(source):
        dm = source.DiffusionModule(config=config.diffusion_module)
        return source.SampleDiffusion(**config.sample_diffusion, diffusion_module=dm)

    reference = build(stock)
    actual = build(candidate)
    # Activate every zero-initialized output projection for the comparison.
    with torch.no_grad():
        for layer in reference.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.weight.normal_(std=layer.in_features**-0.5)
    actual.load_state_dict(reference.state_dict(), strict=True)
    data = inputs(config, tokens=args.tokens or (384 if args.hopper else 12))
    if args.hopper:
        bench_hopper(reference, actual, config, data)
        return
    for training, gradients, steps in (
        (True, False, 20),
        (False, False, 2),
        (True, True, 2),
    ):
        data["noise_schedule"] = stock.create_noise_schedule(
            no_rollout_steps=steps,
            **config.noise_schedule,
            dtype=torch.float32,
            device="cpu",
        )
        state = torch.get_rng_state()
        before = check(reference, data, training, gradients, False)
        torch.set_rng_state(state)
        after = check(actual, data, training, gradients, training and not gradients)
        for a, b in zip(before, after, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        print(
            json.dumps(
                dict(
                    training=training,
                    gradients=gradients,
                    steps=steps,
                    blocks=args.blocks,
                    exact=True,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
