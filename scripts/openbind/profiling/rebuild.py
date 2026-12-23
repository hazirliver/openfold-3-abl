# ruff: noqa: E501
"""Offline campaign build and consistency checks."""

import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[3] / "docs/research/profiling/h100-20261223"

HERE = Path(__file__).resolve().parent


def run(name, *args):
    folder = HERE if name == "nsys_panel" else HERE.parent / "reports"
    subprocess.run([sys.executable, str(folder / (name + ".py")), *args], check=True)


def verify():
    for path in ROOT.rglob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if link.startswith("https://"):
                continue
            target = path.parent / link.split("#")[0]
            assert target.exists(), (path, link)
    for path in ROOT.rglob("*.svg"):
        assert ElementTree.parse(path).getroot().tag.endswith("svg")
    for path in ROOT.rglob("*"):
        if path.is_file() and path.parent != ROOT / "visuals":
            assert path.suffix in {".md", ".json", ".jsonl", ".svg", ".csv"}, path
            assert not re.search(
                r"/home/|/tmp/|/mnt/|worker-\d+|GPU-[a-f0-9]+-|(?:\d{1,3}\.){3}\d{1,3}\b",
                path.read_text(),
            ), path
    for i in range(1, 8):
        d = json.loads((ROOT / f"exports/S{i:02}.json").read_text())
        assert not d["warnings"]
        for w in d["windows"].values():
            assert (
                abs(w["gpu_busy_ms"] + w["no_recorded_activity_ms"] - w["wall_ms"])
                < 1e-4
            )
    with (ROOT / "exports/counters.csv").open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 269 and len({x["case"] for x in rows}) == 8
    assert len(list((ROOT / "exports/panel").glob("*.json"))) == 67
    archive = json.loads((ROOT / "exports/archive.json").read_text())
    assert archive["mismatches"] == 0 and archive["bytes"] > 0
    print("Verified links, XML, exports, GPU totals, counters and archive receipt.")


if __name__ == "__main__":
    for name in (
        "panel",
        "input_report",
        "replay_report",
        "host_reports",
        "memory_report",
        "ncu_report",
        "utilization",
        "cases",
        "context_report",
    ):
        run(name)
    run("nsys_panel", str(ROOT))
    run("second_reader", "--check")
    run("check_headlines", "--check")
    run("synthesis")
    run("catalogue")
    run("stacks")
    for folder in ("reports", "results"):
        for path in (ROOT / folder).glob("*.md"):
            title, body = path.read_text().split("\n", 1)
            intro = "> [Illustrated guide](../README.md) · One update trains on eight examples. Crop size limits molecular tokens per GPU. Updates 236 and 237 are the 16th and 17th timed updates after warm-up."
            if intro not in body:
                path.write_text(title + "\n\n" + intro + "\n" + body)
    run("offline")
    verify()
