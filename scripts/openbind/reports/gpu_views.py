# ruff: noqa: E501
"""Validate GPU timings and package standard profiles without exposing raw traces."""

import json
import re
import subprocess
import sys
from collections import Counter
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from plots import ROOT

NAMES = {
    "S01": "cuEq 384",
    "S02": "Native 384",
    "S03": "Triton 384",
    "S04": "cuEq 640",
    "S05": "cuEq 768",
    "S06": "cuEq 384, later updates",
    "S07": "cuEq 384, rank 1",
    "T01": "PyTorch operators, cuEq 384",
}
BIN = 10_000_000


def load_gpu():
    profiles = {}
    for case in NAMES:
        p = ROOT / "exports/gpu" / (case + ".json")
        profile = json.loads(p.read_text())
        profiles[case] = profile
        if case == "T01":
            assert sum(n for _, n in profile) > 0
            continue
        reference = json.loads((p.parent.parent / p.name).read_text())["windows"]
        assert profile.keys() == reference.keys()
        for step, w in profile.items():
            original = reference[step]
            assert w["wall"] == round(original["wall_ms"] * 1e6)
            assert sum(n for _, n in w["stacks"]) == round(
                original["gpu_work_ms"] * 1e6
            )
            assert sum(b[0] for b in w["bins"]) == round(original["gpu_busy_ms"] * 1e6)
            assert len(w["bins"]) == (w["wall"] + BIN - 1) // BIN
            for k, (busy, kernel, nccl, mem, wait) in enumerate(w["bins"]):
                width = min(BIN, w["wall"] - k * BIN)
                assert 0 <= wait <= width and max(kernel, nccl, mem) <= busy <= width
                assert busy <= kernel + nccl + mem
            for k, index, api, start, dur in w["launch"]:
                assert k == start // BIN and 0 <= index < len(w["stacks"])
                assert dur > 0 and start + dur <= w["wall"] and api <= w["wall"]
    for case, profile in profiles.items():
        for stack, n in entries(case, profile):
            assert n > 0 and all(re.fullmatch(r"[a-zA-Z0-9_ .:$*]+", s) for s in stack)
    return profiles


def entries(case, profile):
    if case == "T01":
        yield from profile
    else:
        for w in profile.values():
            yield from w["stacks"]


def aggregate(case, d):
    totals = Counter()
    for frames, n in entries(case, d):
        totals[tuple(frames)] += n
    return totals


def speedscope(case, totals):
    labels = sorted({f for path in totals for f in path})
    idx = {s: i for i, s in enumerate(labels)}
    return json.dumps(
        {
            "$schema": "https://www.speedscope.app/file-format-schema.json",
            "shared": {"frames": [{"name": s} for s in labels]},
            "profiles": [
                {
                    "type": "sampled",
                    "name": NAMES[case] + " / summed device time",
                    "unit": "nanoseconds",
                    "startValue": 0,
                    "endValue": sum(totals.values()),
                    "samples": [[idx[s] for s in path] for path in totals],
                    "weights": list(totals.values()),
                }
            ],
        },
        separators=(",", ":"),
    )


def standard(renderer):
    profiles = load_gpu()
    with ZipFile(ROOT / "visuals" / "GPU-flamegraphs.zip", "w") as z:
        for case, d in profiles.items():
            totals = aggregate(case, d)
            folded = "".join(";".join(path) + f" {n}\n" for path, n in totals.items())
            svg = subprocess.check_output(
                [
                    "perl",
                    renderer,
                    "--hash",
                    "--minwidth",
                    "0",
                    "--width",
                    "1600",
                    "--countname",
                    "ns",
                    "--title",
                    case + " / " + NAMES[case] + " / summed GPU work",
                ],
                input=folded,
                text=True,
            )
            ElementTree.fromstring(svg)
            for suffix, value in [
                ("svg", svg),
                ("folded", folded),
                ("speedscope.json", speedscope(case, totals)),
            ]:
                z.writestr(ZipInfo(case + "." + suffix), value, ZIP_DEFLATED)
        guide = "https://github.com/hazirliver/openfold-3-abl/blob/profiling/h100-20261223/docs/research/profiling/h100-20261223/gpu.md"
        text = (
            "Open an SVG locally for zoom and search. Width represents nanoseconds of summed device work. Use left-heavy view for Speedscope.\n\n"
            + guide
            + "\n\n"
        )
        text += "\n".join(f"{k}  {v}" for k, v in NAMES.items())
        z.writestr(ZipInfo("README.txt"), text, ZIP_DEFLATED)


def verify_gpu(profiles):
    with ZipFile(ROOT / "visuals" / "GPU-flamegraphs.zip") as z:
        for case, d in profiles.items():
            totals = aggregate(case, d)
            assert z.read(case + ".speedscope.json").decode() == speedscope(
                case, totals
            )
            lines = z.read(case + ".folded").decode().splitlines()
            assert {
                tuple(s.split(";")): int(n)
                for line in lines
                for s, n in [line.rsplit(" ", 1)]
            } == totals
            ElementTree.fromstring(z.read(case + ".svg"))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        standard(sys.argv[1])
    verify_gpu(load_gpu())
