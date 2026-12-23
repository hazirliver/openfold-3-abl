"""Export all sanitized perf frames in folded and speedscope formats."""

import json
import subprocess
import sys

from plots import ROOT

for role, d in json.loads((ROOT / "exports/details/P01.json").read_text()).items():
    name = "P01-" + role
    stacks = d["stacks"]
    symbols = sorted({item for stack, _ in stacks for item in stack})
    index = {s: i for i, s in enumerate(symbols)}
    assert sum(n for _, n in stacks) == d["samples"]
    folded = "".join(";".join(stack) + f" {n}\n" for stack, n in stacks)
    assert [
        [s.split(";"), int(n)]
        for line in folded.splitlines()
        for s, n in [line.rsplit(" ", 1)]
    ] == stacks
    (ROOT / f"visuals/{name}.folded").write_text(folded)
    profile = {
        "$schema": "https://www.speedscope.app/file-format-schema.json",
        "shared": {"frames": [{"name": s} for s in symbols]},
        "profiles": [
            {
                "type": "sampled",
                "name": name + " • aggregated CPU samples",
                "unit": "none",
                "startValue": 0,
                "endValue": d["samples"],
                "samples": [[index[s] for s in stack] for stack, _ in stacks],
                "weights": [n for _, n in stacks],
            }
        ],
    }
    (ROOT / f"visuals/{name}.speedscope.json").write_text(
        json.dumps(profile, separators=(",", ":")) + "\n"
    )
    if len(sys.argv) > 1:
        svg = subprocess.check_output(
            [
                "perl",
                sys.argv[1],
                "--hash",
                "--minwidth",
                "0",
                "--width",
                "1200",
                "--title",
                name + " CPU samples",
            ],
            input=folded,
            text=True,
        )
        (ROOT / f"figures/{name}.svg").write_text(svg)
