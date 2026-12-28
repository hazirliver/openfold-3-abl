"""Check checkpointed pairwise loss reuse in a temporary copy of diffusion.py.

Run python -m scripts.openbind.profiling.check_loss_reuse on a stock checkout.
Add --hopper --atoms 4401 or --hopper --atoms 14388 for one bounded SM90 run.
The measured scope is the smooth loss only, including setup and checkpoint
recomputation, with synthetic inputs and nonuniform upstream gradients.
Require bit equality for reuse at the production chunk size. The unmodified
chunk-one control can round differently, so record its deltas separately.
"""

import argparse
import importlib.util
import itertools
import json
import shutil
import subprocess
import tempfile
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from openfold3.core.loss import diffusion as stock


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def candidate():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "openfold3/core/loss/diffusion.py"
        target.parent.mkdir(parents=True)
        shutil.copyfile(stock.__file__, target)
        subprocess.run(
            ["git", "apply", Path(__file__).resolve().with_name("loss-reuse.patch")],
            cwd=tmp,
            check=True,
        )
        spec = importlib.util.spec_from_file_location("loss_reuse", target)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def fixture(atoms, device):
    tokens = min(atoms, 768)
    idx = torch.arange(tokens, device=device).view(1, 1, -1)
    gt = torch.randn(1, 1, atoms, 3, device=device) * 9
    # Include repeated points and exact, below and above threshold distances.
    gt[..., :8, :] = 0
    gt[..., :8, 0] = torch.tensor(
        [0, 0, 14.99, 15, 15.01, 29.99, 30, 30.01], device=device
    )
    resolved = torch.ones((1, 1, atoms), device=device)
    resolved[..., 10::17] = 0
    batch = dict(
        ground_truth=dict(atom_positions=gt, atom_resolved_mask=resolved),
        token_mask=torch.ones_like(idx, dtype=torch.float32),
        num_atoms_per_token=(atoms // tokens) + (idx < atoms % tokens).long(),
        is_dna=(idx % 4 == 0).float(),
        is_rna=(idx % 4 == 2).float(),
    )
    mask = (idx % 11 != 10).float()
    x = gt + torch.randn(1, 32, atoms, 3, device=device)
    x[..., 1, :] = x[..., 0, :]
    return x.requires_grad_(), dict(batch=batch, eps=1e-8, loss_token_mask=mask)


def same(a, b):
    if (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device):
        raise AssertionError("Unexpected output metadata")
    if not torch.isfinite(a).all() or not torch.equal(
        a.contiguous().reshape(-1).view(torch.uint8),
        b.contiguous().reshape(-1).view(torch.uint8),
    ):
        raise AssertionError("Loss or gradient bytes differ, or nonfinite result")


def rng(gpu):
    return (
        (torch.get_rng_state(), torch.cuda.get_rng_state())
        if gpu
        else (torch.get_rng_state(),)
    )


def run(source, chunk, x, kwargs):
    gpu = x.is_cuda
    seed_state = rng(gpu)
    gt = kwargs["batch"]["ground_truth"]["atom_positions"]
    inputs = (x, gt) if gt.requires_grad else (x,)
    upstream = torch.linspace(0.25, 1.25, x.shape[1], device=x.device).view(1, -1)
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    start = perf_counter()
    with (
        torch.autocast("cuda", dtype=torch.bfloat16) if gpu else nullcontext(),
        torch.autocast("cuda", dtype=torch.float32) if gpu else nullcontext(),
    ):
        result = source.run_low_mem_loss_fn(
            source.smooth_lddt_loss, x=x, kwargs=kwargs, chunk_size=chunk
        )
    if gpu:
        torch.cuda.synchronize()
    middle = perf_counter()
    grads = (
        torch.autograd.grad(result, inputs, upstream) if result.requires_grad else ()
    )
    if gpu:
        torch.cuda.synchronize()
    end = perf_counter()
    stats = {}
    if gpu:
        stats = dict(
            forward_ms=(middle - start) * 1000,
            backward_ms=(end - middle) * 1000,
            wall_ms=(end - start) * 1000,
            extra_peak_mib=(torch.cuda.max_memory_allocated() - base) / 2**20,
        )
    if not all(torch.equal(a, b) for a, b in zip(seed_state, rng(gpu), strict=True)):
        raise AssertionError("Loss or checkpointing advanced RNG")
    return (result.detach(), *grads), stats


def checks(new, device):
    for case in ("normal", "masked", "odd", "grad_gt", "eval", "chunk1", "double"):
        x, kwargs = fixture(19, device)
        if case == "masked":
            kwargs["loss_token_mask"].zero_()
        elif case == "odd":
            x = x[:, :5]
        elif case == "grad_gt":
            kwargs["batch"]["ground_truth"]["atom_positions"].requires_grad_()
        elif case == "double":
            x = x.double()
        chunk = 1 if case == "chunk1" else 2
        reuse = case in ("normal", "masked")
        with torch.set_grad_enabled(case != "eval"):
            expected, _ = run(stock, chunk, x, kwargs)
            with (
                patch.object(
                    new, "_prepare_lddt_reuse", wraps=new._prepare_lddt_reuse
                ) as prep,
                patch.object(
                    new, "_reused_lddt_chunk", wraps=new._reused_lddt_chunk
                ) as body,
            ):
                actual, _ = run(new, chunk, x, kwargs)
            if prep.call_count != int(reuse) or body.call_count != 32 * int(reuse):
                raise AssertionError(
                    f"Unexpected reuse or checkpoint dispatch for {case}"
                )
        for a, b in zip(expected, actual, strict=True):
            same(a, b)
        if case == "masked" and (actual[0].ne(1).any() or actual[1].ne(0).any()):
            raise AssertionError(
                "All-masked loss must be one with zero coordinate gradient"
            )
        if case == "normal" and not actual[1].ne(0).any():
            raise AssertionError("Degenerate test gradient")


def measure(new, atoms, device):
    gpu = device == "cuda"
    x, kwargs = fixture(atoms, device)
    arms = dict(stock2=(stock, 2), stock1=(stock, 1), reuse2=(new, 2))
    emit(
        scope="synthetic smooth_lddt_loss forward and backward",
        device=torch.cuda.get_device_name() if gpu else "cpu",
        torch=torch.__version__,
        atoms=atoms,
        samples=32,
        chunk=2,
        fallbacks=True,
    )
    permutations = list(itertools.permutations(arms))
    trials = (
        [permutations[0], permutations[-1], *permutations] if gpu else permutations[:1]
    )
    rows = []
    control = None
    for i, order in enumerate(trials):
        outputs, times = {}, {}
        for name in order:
            outputs[name], times[name] = run(*arms[name], x, kwargs)
        for a, b in zip(outputs["stock2"], outputs["reuse2"], strict=True):
            same(a, b)
        if control is None:
            control = outputs["stock1"]
        else:
            for a, b in zip(control, outputs["stock1"], strict=True):
                same(a, b)
        loss_delta, grad_delta = (
            (a - b).abs().max().item()
            for a, b in zip(outputs["stock2"], outputs["stock1"], strict=True)
        )
        parity = dict(
            exact=True,
            rng_equal=True,
            stock1_max_abs_loss=loss_delta,
            stock1_max_abs_grad=grad_delta,
        )
        if not gpu:
            emit(arms=order, **parity)
            return
        stats = {
            field: {a: times[a][field] for a in order}
            for field in ("forward_ms", "backward_ms", "wall_ms", "extra_peak_mib")
        }
        emit(order=order, warmup=i < 2, **stats, **parity)
        if i >= 2:
            rows.append(stats)
    emit(
        pairs=len(rows),
        **{
            f"median_{field}": {a: median(r[field][a] for r in rows) for a in arms}
            for field in rows[0]
        },
        median_saved_ms=median(
            r["wall_ms"]["stock2"] - r["wall_ms"]["reuse2"] for r in rows
        ),
        median_saved_mib=median(
            r["extra_peak_mib"]["stock2"] - r["extra_peak_mib"]["reuse2"] for r in rows
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--atoms", type=int)
    args = parser.parse_args()
    atoms = args.atoms if args.atoms is not None else (4401 if args.hopper else 73)
    if not 12 <= atoms <= (14388 if args.hopper else 512):
        parser.error("Use 12–512 atoms on CPU or 12–14388 with --hopper")
    device = "cpu"
    if args.hopper:
        from openfold3.entry_points.import_utils import _configure_torch_backend

        _configure_torch_backend()
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (
            9,
            0,
        ):
            parser.error("Use an SM90 GPU")
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision("high")
        device = "cuda"
    torch.set_num_threads(2)
    torch.manual_seed(42)
    new = candidate()
    checks(new, device)
    measure(new, atoms, device)


if __name__ == "__main__":
    main()
