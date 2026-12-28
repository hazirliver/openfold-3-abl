"""H100 forward screening for a pair of dense BF16 projections and a SiLU gate.

The three-launch control already uses the exact standalone gate. Compare
against stock PyTorch separately for every checked input. The forward-only
screen does not account for backward, parameter casts or saved tensors.
"""

import argparse
import json
import math
import re
import signal
import subprocess
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

from scripts.openbind.profiling import check_transition_tiles as tiles
from scripts.openbind.profiling import projection_power as power

CONFIGS = {
    "m64n32k128": (64, 32, 128, 4, 1),
    "m64n64k128": (64, 64, 128, 4, 1),
    "m64n64k32": (64, 64, 32, 4, 3),
    "m128n64k64": (128, 64, 64, 8, 2),
}
NAMES = ("control", *CONFIGS)
ROWS, HIDDEN = tiles.ROWS, tiles.HIDDEN
WARMUP, PAIRS = 4, 20


def require(ok):
    if not ok:
        raise ValueError("Inconsistent projection and gate diagnostic")


def metadata():
    return dict(
        scope="synthetic BF16 projection and gate, forward only",
        torch=tiles.TORCH,
        device=tiles.GPU,
        shape=[ROWS, 128, HIDDEN],
        weights=2,
        dtype="bfloat16",
        seed=42,
        graph_calls=1,
        rng_equal=True,
        inputs_unchanged=True,
        reference="two linear, SiLU, product",
        control="two cuBLAS GEMMs and one BF16 gate",
    )


def schedule(name, i):
    return dict(
        order=[name, "control"] if i % 2 else ["control", name],
        sample=(i // 2) % 2,
        warmup=i < WARMUP,
    )


def compare(name, arms, pairs):
    if not (arms[name]["exact"] and arms["control"]["exact"]):
        return None
    times = [p["ms"] for p in pairs[WARMUP:]]
    savings = [p["control"] - p[name] for p in times]
    return dict(
        control_ms=median(p["control"] for p in times),
        fused_ms=median(p[name] for p in times),
        median_saved_ms=median(savings),
        wins=sum(x > 0 for x in savings),
    )


def winner(comparisons):
    # Require a positive paired saving and a majority in both orders
    # collectively. The separate sustained comparison rechecks this selection.
    eligible = {
        name: c["summary"]["median_saved_ms"]
        for name, c in comparisons.items()
        if c["summary"]
        and c["summary"]["median_saved_ms"] > 0
        and c["summary"]["wins"] > PAIRS // 2
    }
    return max(sorted(eligible), key=eligible.get, default=None)


def evidence(name, proof):
    m, n, k, warps, stages = CONFIGS[name]
    for field in ("registers", "shared_bytes"):
        require(type(proof[field]) is int and proof[field] > 0)
    require(proof["registers"] <= 255 and proof["shared_bytes"] <= 228 * 1024)
    return dict(
        tile=[m, n, k],
        warps=warps,
        stages=stages,
        ptx_wgmma=2 * k // 16,
        sass_hgmma=2 * k // 16,
        async_copy=stages > 1,
        local_ops=0,
        spills=0,
        registers=proof["registers"],
        shared_bytes=proof["shared_bytes"],
    )


def validate(row):
    """Reconstruct every paired measurement and power eligibility offline."""
    require(type(row) is dict)
    arms, comparisons = {}, {}
    for name in NAMES:
        arm = row["arms"][name]
        require(tiles.positive(arm["setup_ms"]))
        counts, errors = arm["mismatches"], arm["max_abs"]
        require(len(counts) == len(errors) == 2)
        for count, error in zip(counts, errors, strict=True):
            require(type(count) is int and 0 <= count <= ROWS * HIDDEN)
            require(type(error) is float and math.isfinite(error) and error >= 0)
            require(count or error == 0)
        arms[name] = dict(
            setup_ms=arm["setup_ms"],
            scratch_mib=1152 if name == "control" else 0,
            kernel=None if name == "control" else evidence(name, arm["kernel"]),
            checks_per_input=1
            + (WARMUP + PAIRS) // 2 * (len(CONFIGS) if name == "control" else 1),
            mismatches=counts,
            max_abs=errors,
            exact=not any(counts),
        )
    require(arms["control"]["exact"])
    for name in CONFIGS:
        pairs = []
        for i, pair in enumerate(row["comparisons"][name]["pairs"]):
            ms = pair["ms"]
            require(
                set(ms) == {"control", name} and all(map(tiles.positive, ms.values()))
            )
            pairs.append(dict(**schedule(name, i), ms=ms))
        require(len(pairs) == WARMUP + PAIRS)
        comparisons[name] = dict(pairs=pairs, summary=compare(name, arms, pairs))
    selected = winner(comparisons)
    sustained = row["sustained"]
    if selected:
        require(type(sustained) is dict)
        power.validate(sustained)
    else:
        require(sustained is None)
    rebuilt = dict(
        **metadata(),
        arms=arms,
        comparisons=comparisons,
        selected=selected,
        sustained=sustained,
        power_outputs_exact=True if selected else None,
    )
    require(
        json.dumps(row, sort_keys=True, allow_nan=False)
        == json.dumps(rebuilt, sort_keys=True, allow_nan=False)
    )
    return row


def assembly(kernel, name):
    """Count static instructions in the cubin actually selected for launch."""
    from triton.tools.disasm import path_to_cuobjdump

    ptx = kernel.asm["ptx"]
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "gate.cubin"
        file.write_bytes(kernel.asm["cubin"])
        sass = subprocess.check_output(
            [path_to_cuobjdump(), "--dump-sass", str(file)], text=True, timeout=30
        )
    proof = evidence(
        name, dict(registers=kernel.n_regs, shared_bytes=kernel.metadata.shared)
    )
    atom = f"wgmma.mma_async.sync.aligned.m64n{CONFIGS[name][1]}k16.f32.bf16.bf16"
    require(
        ptx.count(atom) == proof["ptx_wgmma"]
        and sass.count("HGMMA") == proof["sass_hgmma"]
        and ("cp.async" in ptx) == proof["async_copy"]
        and kernel.n_spills == 0
        and not re.search(r"\b(LDL|STL)\b", sass)
    )
    return proof


def measure(stream):
    import torch
    from torch.nn.functional import linear, silu

    from scripts.openbind.profiling import gate_bf16 as gate
    from scripts.openbind.profiling import projection_gate as op

    require(op.CONFIGS == CONFIGS and op.ROWS == ROWS)
    samples, weights = tiles.fixture("cuda", ROWS)
    wa, wb = weights[:2]
    originals = [w.clone() for w in (wa, wb)]
    expected = [silu(linear(s, wa)) * linear(s, wb) for s in samples]
    require(not torch.equal(*expected))
    for y in expected:
        require(torch.isfinite(y).all().item() and torch.count_nonzero(y).item() > 0)

    x = samples[0].clone()
    out = {name: torch.empty_like(expected[0]) for name in NAMES}
    a, b = (torch.empty_like(expected[0]) for _ in range(2))
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()

    def call(name):
        if name == "control":
            torch.mm(x, wa.t(), out=a)
            torch.mm(x, wb.t(), out=b)
            grid = (a.numel() // gate._BLOCK,)
            gate._forward[grid](
                a, b, out[name], a.numel(), gate._BLOCK, **gate._OPTIONS
            )
            return None
        return op.launch(x, wa, wb, out[name], name)

    arms, graphs, events = {}, {}, {}
    checks = {name: [0, 0] for name in NAMES}
    for name in NAMES:
        stream.synchronize()
        start = perf_counter()
        for _ in range(3):
            kernel = call(name)
        stream.synchronize()
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name], stream=stream):
            call(name)
        graphs[name].replay()
        stream.synchronize()
        setup = (perf_counter() - start) * 1000
        proof = assembly(kernel, name) if name != "control" else None
        arms[name] = dict(
            kernel=proof,
            scratch_mib=1152 if name == "control" else 0,
            setup_ms=setup,
            mismatches=[0, 0],
            max_abs=[0.0, 0.0],
        )
        events[name] = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for event in events[name]:
            event.record()

    def replay(names, index):
        for name in names:
            out[name].fill_(float("nan"))
            x.copy_(samples[index])
            begin, finish = events[name]
            begin.record()
            graphs[name].replay()
            finish.record()
        stream.synchronize()
        ms = {name: events[name][0].elapsed_time(events[name][1]) for name in names}
        require(torch.equal(x, samples[index]))
        for name in names:
            tiles.observe(arms[name], index, out[name], expected[index])
            checks[name][index] += 1
        return ms

    for index in range(2):
        replay(NAMES, index)
    comparisons = {}
    for name in CONFIGS:
        pairs = []
        for i in range(WARMUP + PAIRS):
            pair = schedule(name, i)
            pairs.append(dict(**pair, ms=replay(pair["order"], pair["sample"])))
        comparisons[name] = dict(pairs=pairs, summary=compare(name, arms, pairs))
    for name, (u, v) in checks.items():
        require(u == v)
        arms[name]["checks_per_input"] = u

    selected = winner(comparisons)
    sustained = None
    if selected:
        x.copy_(samples[0])
        for name in ("control", selected):
            out[name].fill_(float("nan"))
        sustained = power.measure(
            stream, lambda: call("control"), lambda: call(selected)
        )
        require(torch.equal(x, samples[0]))
        for name in ("control", selected):
            require(
                torch.equal(out[name].view(torch.int16), expected[0].view(torch.int16))
            )
    require(
        all(
            torch.equal(w.view(torch.int16), old.view(torch.int16))
            for w, old in zip((wa, wb), originals, strict=True)
        )
    )
    require(
        torch.equal(torch.get_rng_state(), cpu)
        and torch.equal(torch.cuda.get_rng_state(), gpu)
    )
    return validate(
        dict(
            **metadata(),
            arms=arms,
            comparisons=comparisons,
            selected=selected,
            sustained=sustained,
            power_outputs_exact=True if selected else None,
        )
    )


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", action="store_true", required=True)
    parser.add_argument("--tokens", type=int, choices=(768,), required=True)
    parser.parse_args()
    signal.alarm(540)
    require(
        torch.__version__ == tiles.TORCH
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == tiles.GPU
        and torch.cuda.get_device_capability() == (9, 0)
    )
    stream = torch.cuda.Stream()
    with torch.no_grad(), torch.cuda.stream(stream):
        result = measure(stream)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
