"""Time only the effect of compiling an existing checkpointed tensor expression.

Use the same synthetic inputs, stock control, eager reuse control and RNG checks
as check_loss_reuse. The first warmup includes compilation. Time no compiler
setup in subsequent trials and reject recompilation even on the size probes.
"""

import argparse
import itertools
import sys
from statistics import median

import torch
from torch._dynamo.backends.registry import lookup_backend

from scripts.openbind.profiling import check_loss_reuse as replay


class Compiled:
    def __init__(self, expression, backend):
        self.calls = self.graphs = 0
        compile_graph = lookup_backend(backend)

        def counted(gm, example_inputs):
            self.graphs += 1
            return compile_graph(gm, example_inputs)

        self.body = torch.compile(
            expression, fullgraph=True, dynamic=True, backend=counted
        )

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.body(*args, **kwargs)


def errors(expected, actual):
    result = {}
    for name, a, b in zip(("loss", "grad"), expected, actual, strict=True):
        if (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device):
            raise AssertionError("Wrong output metadata")
        if not torch.isfinite(b).all():
            raise AssertionError("Nonfinite compiled value")
        delta = b.double() - a.double()
        result[name + "_max_abs"] = delta.abs().max().item()
        norm = a.double().norm().item()
        if norm == 0 and delta.ne(0).any():
            raise AssertionError("Nonzero value for a zero reference")
        result[name + "_l2"] = delta.norm().item() / (norm or 1.0)
    return dict(within_tolerance=max(result.values()) <= 1e-5, **result)


def triple(order, arms, call, sample):
    outputs, times = {}, {}
    before = call.calls
    for name in order:
        outputs[name], times[name] = replay.run(arms[name], 2, *sample)
    calls = call.calls - before
    if calls != 32 or call.graphs != 1:
        raise AssertionError(f"Unexpected dispatch {calls=} graphs={call.graphs}")
    for a, b in zip(outputs["stock2"], outputs["reuse2"], strict=True):
        replay.same(a, b)
    stats = {field: {k: times[k][field] for k in order} for field in times["compiled2"]}
    return dict(
        calls=calls,
        graphs=call.graphs,
        stock_exact=True,
        rng_equal=True,
        **errors(outputs["stock2"], outputs["compiled2"]),
        **stats,
    )


def measure(device, atoms, backend):
    eager = replay.candidate()
    replay.checks(eager, device)
    compiled = replay.candidate()
    # The scratch loader uses an in-memory module. Dynamo resolves its
    # globals via importlib and needs this registration during tracing.
    if compiled.__name__ in sys.modules:
        raise RuntimeError("Scratch module name already in use")
    sys.modules[compiled.__name__] = compiled
    try:
        trials(device, atoms, backend, eager, compiled)
    finally:
        sys.modules.pop(compiled.__name__)


def trials(device, atoms, backend, eager, compiled):
    call = Compiled(compiled._reused_lddt_chunk, backend)
    compiled._reused_lddt_chunk = call
    arms = dict(stock2=replay.stock, reuse2=eager, compiled2=compiled)
    gpu = device == "cuda"
    replay.emit(
        scope="synthetic dynamic chunk",
        device=torch.cuda.get_device_name() if gpu else device,
        torch=torch.__version__,
        atoms=atoms,
        samples=32,
        chunk=2,
        fallbacks=True,
        backend=backend,
    )
    sample = replay.fixture(atoms, device)
    orders = list(itertools.permutations(arms))
    rows = []
    for i, order in enumerate([orders[0], orders[-1], *orders] if gpu else orders[:1]):
        row = triple(order, arms, call, sample)
        replay.emit(order=order, warmup=i < 2, **row)
        rows.append(row)
    for n, masked in ((atoms - 37, False), (73, True)):
        sample = replay.fixture(n, device)
        if masked:
            sample[1]["loss_token_mask"].zero_()
        row = triple(arms, arms, call, sample)
        if masked and any(row[f"{tag}_max_abs"] for tag in ("loss", "grad")):
            raise AssertionError("All-masked probe differed")
        replay.emit(
            probe_atoms=n,
            masked=masked,
            **{k: v for k, v in row.items() if not isinstance(v, dict)},
        )
        rows.append(row)
    if gpu:
        measured = rows[2:-2]
        replay.emit(
            pairs=len(measured),
            **{
                "median_" + key: {a: median(r[key][a] for r in measured) for a in arms}
                for key in ("forward_ms", "backward_ms", "wall_ms", "extra_peak_mib")
            },
            **{
                f"median_vs_{a}_ms": median(
                    r["wall_ms"][a + "2"] - r["wall_ms"]["compiled2"] for r in measured
                )
                for a in ("stock", "reuse")
            },
            within_tolerance=all(r["within_tolerance"] for r in rows),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true")
    parser.add_argument("--atoms", type=int)
    args = parser.parse_args()
    if args.hopper:
        from openfold3.entry_points.import_utils import _configure_torch_backend

        _configure_torch_backend()
        if args.atoms not in (4401, 14388) or torch.cuda.get_device_capability(0) != (
            9,
            0,
        ):
            parser.error("Use SM90 and one of the two fixed sizes")
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision("high")
    elif args.atoms is not None:
        parser.error("Use the fixed CPU rehearsal")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if args.hopper:
        measure("cuda", args.atoms, "inductor")
    else:
        measure("cpu", 127, "eager")


if __name__ == "__main__":
    main()
