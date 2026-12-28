"""Check whether a concurrent CPU draw is preserved across TorchDynamo tracing.

Use separate interpreters to isolate TorchDynamo and process-wide generator state.
No training code or CUDA devices are used.
"""

import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from scripts.openbind.profiling.check_compile_restart import TORCH, require


def _body(x):
    return (x.square() + 1).mean(dim=-1)


def _child(overlap):
    import torch

    require(torch.__version__ == TORCH and not torch.cuda.is_available())
    entered, resume = Event(), Event()
    calls = 0

    def backend(graph, inputs):
        nonlocal calls
        calls += 1
        entered.set()
        require(resume.wait(timeout=20))
        return graph.forward

    fn = torch.compile(_body, fullgraph=True, dynamic=True, backend=backend)
    x = torch.ones(2, 32, 3)

    def seed():
        random.seed(42)
        torch.manual_seed(42)

    def draw():
        return random.random(), torch.rand(32)

    def match(left, right):
        return dict(python=left[0] == right[0], torch=torch.equal(left[1], right[1]))

    seed()
    a, b = draw(), draw()
    seed()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn, x)
        try:
            require(entered.wait(timeout=20))
            if overlap:
                first = draw()
        finally:
            resume.set()
        require(torch.equal(future.result(timeout=20), _body(x)) and calls == 1)
        if not overlap:
            first = draw()
        second = draw()
    require(all(match(first, a).values()))
    return dict(second_matches=match(second, b), repeated=match(first, second))


def measure():
    output = {}
    for flag, key in enumerate(("serial", "overlap")):
        result = subprocess.check_output(
            [
                sys.executable,
                "-B",
                "-m",
                "scripts.openbind.profiling.compile_rng_check",
                str(flag),
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            timeout=70,
        )
        row = output[key] = json.loads(result)
        for field in ("torch", "python"):
            valid = row["second_matches"][field]
            require(type(valid) is bool and (flag or valid))
            require(row["repeated"][field] is not valid)
    return dict(torch=TORCH, device="cpu", **output)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(json.dumps(measure(), indent=2))
    else:
        require(sys.argv[1:] in (["0"], ["1"]))
        print(json.dumps(_child(sys.argv[1] == "1")))
