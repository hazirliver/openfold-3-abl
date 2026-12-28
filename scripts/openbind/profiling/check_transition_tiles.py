"""Synthetic, forward-only BF16 row-tiling screen for one H100.

Run with --hopper --tokens 768. Add --sweep for the larger strips and a repeat
of the 16,384-row case. All arms capture the same three projections,
SiLU and multiply, without masks, normalization, autograd or model imports.
The CUDA events enclose only graph replay. Setup includes capture and first
replay. Scratch counts explicit intermediate storage, excluding inputs,
outputs, graph bookkeeping and library workspace.
"""

import argparse
import json
import math
import signal
from statistics import median
from time import perf_counter

GPU = "NVIDIA H100 80GB HBM3"
TORCH = "2.10.0+cu128"
ROWS, WIDTH, HIDDEN = 768**2, 128, 512
TILES = {"tile4096": 4096, "tile8192": 8192, "tile16384": 16384}
ARMS = {"full": ROWS, **TILES}
WARMUP, PAIRS = 4, 20


def require(ok):
    if not ok:
        raise ValueError("Inconsistent transition tiling probe")


def configurations(sweep):
    require(type(sweep) is bool)
    if not sweep:
        return ARMS.copy(), TILES.copy()
    rows = (16384, 18432, 24576, 32768, 49152, 65536, 98304)
    tiles = {f"tile{r}": r for r in rows}
    return {"full": ROWS, **tiles}, tiles


def metadata():
    return dict(
        scope="synthetic bf16 transition forward",
        device=GPU,
        torch=TORCH,
        tokens=768,
        seed=42,
        shape=[ROWS, WIDTH],
        weights=[[HIDDEN, WIDTH], [HIDDEN, WIDTH], [WIDTH, HIDDEN]],
        inputs_unchanged=True,
        rng_equal=True,
    )


def schedule(tile, i):
    # Balance AB and BA separately for each of the two inputs.
    return dict(
        order=["full", tile] if i % 2 == 0 else [tile, "full"],
        input=(i // 2) % 2,
        warmup=i < WARMUP,
    )


def summary(tile, pairs, arms):
    if not arms["full"]["exact"] or not arms[tile]["exact"]:
        return None
    measured = [pair["ms"] for pair in pairs[WARMUP:]]
    delta = [m["full"] - m[tile] for m in measured]
    return dict(
        median_full_ms=median(m["full"] for m in measured),
        median_tile_ms=median(m[tile] for m in measured),
        median_paired_saved_ms=median(delta),
        wins=sum(d > 0 for d in delta),
    )


def positive(v):
    return type(v) is float and math.isfinite(v) and v > 0


def validate(row, *, sweep=False):
    """Strict stdlib-only validation. Failed parity permits raw samples only."""
    require(type(row) is dict)
    sizes, tiles = configurations(sweep)
    for key, names in (("arms", sizes), ("comparisons", tiles)):
        require(type(row.get(key)) is dict and row[key].keys() == names.keys())
    arms, comparisons = {}, {}
    for name, rows in sizes.items():
        arm = row["arms"][name]
        require(type(arm) is dict)
        for key in ("setup_ms", "capture_ms"):
            require(positive(arm.get(key)))
        require(arm["setup_ms"] >= arm["capture_ms"])
        counts, errors = arm.get("mismatches"), arm.get("max_abs")
        for values in (counts, errors):
            require(type(values) is list and len(values) == 2)
        for n, error in zip(counts, errors, strict=True):
            require(type(n) is int and 0 <= n <= ROWS * WIDTH)
            # Signed zeros differ bitwise. A nonfinite result has no finite max.
            require(
                error is None
                or positive(error)
                or (type(error) is float and error == 0)
            )
            require(n > 0 or error == 0.0)
        repeats = len(tiles) if name == "full" else 1
        arms[name] = dict(
            tile_rows=rows,
            scratch_mib=3 * rows * HIDDEN * 2 // 2**20,
            setup_ms=arm["setup_ms"],
            capture_ms=arm["capture_ms"],
            checks_per_input=1 + repeats * (WARMUP + PAIRS) // 2,
            mismatches=counts,
            max_abs=errors,
            exact=not any(counts),
        )
    for tile, comparison in row["comparisons"].items():
        require(type(comparison) is dict and type(comparison.get("pairs")) is list)
        require(len(comparison["pairs"]) == WARMUP + PAIRS)
        pairs = []
        for i, pair in enumerate(comparison["pairs"]):
            require(type(pair) is dict and type(pair.get("ms")) is dict)
            ms = pair["ms"]
            require(ms.keys() == {"full", tile} and all(map(positive, ms.values())))
            pairs.append(dict(**schedule(tile, i), ms=ms))
        comparisons[tile] = dict(pairs=pairs, summary=summary(tile, pairs, arms))
    expected = dict(**metadata(), arms=arms, comparisons=comparisons)
    # JSON also distinguishes boolean flags, integers and floating-point values.
    require(
        json.dumps(row, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True)
    )


def fixture(device, rows):
    import torch

    generator = torch.Generator(device=device).manual_seed(42)

    def draw(m, k, scale):
        x = torch.randn(m, k, device=device, generator=generator, dtype=torch.float32)
        return x.mul_(scale).bfloat16()

    samples = [draw(rows, WIDTH, 1.0) for _ in range(2)]
    weights = [draw(m, k, k**-0.5) for m, k in metadata()["weights"]]
    return samples, weights


def reference(x, weights):
    from torch.nn.functional import linear, silu

    a, b, down = weights
    return linear(silu(linear(x, a)) * linear(x, b), down)


def allocate(x, rows):
    require(rows > 0 and x.size(0) % rows == 0)
    return x.new_empty(x.shape), [x.new_empty(rows, HIDDEN) for _ in range(3)]


def forward(x, weights, out, scratch):
    import torch

    a, b, down = (w.t() for w in weights)
    projection, gate, product = scratch
    rows = projection.size(0)
    for first in range(0, x.size(0), rows):
        strip = x[first : first + rows]
        torch.mm(strip, a, out=projection)
        torch.ops.aten.silu.out(projection, out=gate)
        # The first projection is dead after SiLU in this forward-only probe.
        torch.mm(strip, b, out=projection)
        torch.mul(gate, projection, out=product)
        torch.mm(product, down, out=out[first : first + rows])


def observe(arm, index, actual, expected):
    """Keep the worst count and error per input over all checked replays."""
    import torch

    require(actual.dtype == expected.dtype == torch.bfloat16)
    require(actual.shape == expected.shape and actual.is_contiguous())
    n = torch.count_nonzero(
        actual.view(torch.int16) != expected.view(torch.int16)
    ).item()
    arm["mismatches"][index] = max(arm["mismatches"][index], n)
    arm["exact"] = not any(arm["mismatches"])
    if n and arm["max_abs"][index] is not None:
        diff = (actual.float() - expected.float()).abs().max().item()
        arm["max_abs"][index] = (
            max(diff, arm["max_abs"][index]) if math.isfinite(diff) else None
        )


def capture(stream, x, weights, rows):
    import torch

    stream.synchronize()
    start = perf_counter()
    out, scratch = allocate(x, rows)
    graph = torch.cuda.CUDAGraph()
    for _ in range(3):
        forward(x, weights, out, scratch)
    stream.synchronize()
    before = perf_counter()
    with torch.cuda.graph(graph, stream=stream):
        forward(x, weights, out, scratch)
    graph.replay()
    stream.synchronize()
    stop = perf_counter()
    arm = dict(
        tile_rows=rows,
        scratch_mib=sum(t.nbytes for t in scratch) // 2**20,
        setup_ms=(stop - start) * 1000,
        capture_ms=(stop - before) * 1000,
        mismatches=[0, 0],
        max_abs=[0.0, 0.0],
    )
    # The graph holds raw addresses. Keep all scratch buffers alive.
    return arm, (graph, out, scratch)


def measure(stream, *, sweep=False):
    import torch

    sizes, tiles = configurations(sweep)
    samples, weights = fixture("cuda", ROWS)
    originals = [w.clone() for w in weights]
    expected = [reference(sample, weights) for sample in samples]
    require(not torch.equal(*samples) and not torch.equal(*expected))
    for y in expected:
        require(torch.isfinite(y).all().item() and torch.count_nonzero(y).item() > 0)
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    x = samples[0].clone()
    arms, plans, events = {}, {}, {}
    checks = {name: [0, 0] for name in sizes}
    for name, rows in sizes.items():
        arms[name], plans[name] = capture(stream, x, weights, rows)
        events[name] = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for event in events[name]:
            event.record()

    def replay(name, index):
        graph, out, _ = plans[name]
        start, stop = events[name]
        out.fill_(float("nan"))
        x.copy_(samples[index])
        start.record()
        graph.replay()
        stop.record()

    def check(name, index):
        observe(arms[name], index, plans[name][1], expected[index])
        checks[name][index] += 1

    for name in sizes:
        for index in range(2):
            replay(name, index)
            check(name, index)
            require(torch.equal(x, samples[index]))

    comparisons = {}
    for tile in tiles:
        pairs = []
        for i in range(WARMUP + PAIRS):
            pair = schedule(tile, i)
            for name in pair["order"]:
                replay(name, pair["input"])
            stream.synchronize()
            pair["ms"] = {
                name: events[name][0].elapsed_time(events[name][1])
                for name in pair["order"]
            }
            pairs.append(pair)
            for name in pair["order"]:
                check(name, pair["input"])
            require(torch.equal(x, samples[pair["input"]]))
        comparisons[tile] = dict(pairs=pairs)

    for name, (a, b) in checks.items():
        require(a == b)
        arms[name]["checks_per_input"] = a
    for tile, case in comparisons.items():
        case["summary"] = summary(tile, case["pairs"], arms)
    for w, saved in zip(weights, originals, strict=True):
        require(torch.equal(w.view(torch.int16), saved.view(torch.int16)))
    require(torch.equal(cpu_rng, torch.get_rng_state()))
    require(torch.equal(gpu_rng, torch.cuda.get_rng_state()))
    report = dict(**metadata(), arms=arms, comparisons=comparisons)
    validate(report, sweep=sweep)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true", required=True)
    parser.add_argument("--tokens", type=int, choices=[768], default=768)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    signal.alarm(600)
    import torch

    require(torch.__version__ == TORCH and torch.cuda.get_device_name() == GPU)
    require(torch.cuda.get_device_capability() == (9, 0))
    stream = torch.cuda.Stream()
    with torch.no_grad(), torch.cuda.stream(stream):
        row = measure(stream, sweep=args.sweep)
    print(json.dumps(row, allow_nan=False), flush=True)
    signal.alarm(0)


if __name__ == "__main__":
    main()
