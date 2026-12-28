"""Run a five-update, eight-rank 768 shadow graph check on the 9968 harness."""

import argparse
import inspect
import json
import math
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun, sampler_smoke, token_replay
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

HELPERS = "b83443c1a37b55c799083942820eb18b02a58e03f2e95cb2e43cab523bd9df3c"


def stage(root):
    folder = sampler_smoke.stage(root)
    path = folder / "sampler_probe.py"
    old = sampler_smoke.PINS["sampler_probe"]
    replace(
        path,
        old,
        [
            (
                "class SamplerProbe:",
                inspect.getsource(token_replay.TokenReplay) + "\n\nclass SamplerProbe:",
                1,
            ),
            (
                "        self.stock = sampler.forward",
                "        self.stock = sampler.forward\n"
                "        self.tokens = TokenReplay(sampler)",
                1,
            ),
            (
                "            repeat = self.stock(**data)",
                "            graph = self.tokens.rollout("
                """self,sampler,data,start,end,output)
            start.restore(self.model)
            repeat = self.stock(**data)""",
                1,
            ),
            (
                "                    stock=reference,",
                "                    graph=graph,\n"
                "                    stock=reference,",
                1,
            ),
            (
                '                "stock",',
                '                "graph",\n                "stock",',
                1,
            ),
        ],
    )
    runner = folder / "rerun.py"
    replace(runner, rerun.sha(runner), [(old, rerun.sha(path), 2)])
    return folder


def validate(data, job):
    rows = []
    for rank, records in enumerate(data["sampler"]):
        for entry in records:
            graph = entry.pop("graph")
            require(set(graph) == {"eager", "graph", "check"})
            for key, r in graph.items():
                require(
                    r["calls"] == (0 if key == "eager" else 20)
                    and math.isfinite(r["ms"])
                    and r["ms"] > 0
                    and type(r["exact"]) is bool
                    and 0 <= r["relative"] <= 0.01
                )
            rows.append(dict(rank=rank, step=entry["step"], **graph))
    sampler_smoke.validate(data, job)
    return dict(job=job, manifest=HELPERS, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node", nargs="?")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--submit", action="store_true")
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--emit", action="store_true")
    modes.add_argument("--validate", type=int)
    args = parser.parse_args()
    if args.validate:
        print(
            json.dumps(
                validate(json.load(sys.stdin, object_pairs_hook=unique), args.validate),
                indent=2,
                allow_nan=False,
            )
        )
        return
    with patch.object(sampler_smoke, "HELPERS", HELPERS):
        if args.emit:
            print(sampler_smoke.emit(), end="")
            return
        sampler_smoke.prior()
        with tempfile.TemporaryDirectory() as tmp:
            folder = stage(Path(tmp).resolve() / "trial")
            sampler_smoke.launch(
                folder,
                args.node,
                "submit" if args.submit else "check" if args.check else "dry",
            )


if __name__ == "__main__":
    main()
