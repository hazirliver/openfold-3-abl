# ruff: noqa: E501
"""Combine completed suites under ROOT/{1x8,2x4,2x8}-CROP."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.openbind.profiling import suite

LAYOUTS = ("1x8", "2x4", "2x8")


def fixed_inputs(summary):
    return (
        summary["input_hashes"],
        summary["provenance"]["source"],
        summary["provenance"]["data"],
        summary["provenance"]["runtime"],
    )


def build(root):
    lines = [
        "# OpenFold3 · H100 scaling",
        "",
        "Each cell uses its own native reference. Training speed covers updates 221–400. Fixed batch splits eight ranks across two hosts. Weak scaling doubles ranks and global batch, using an independently trained parent. Efficiency is the ratio of single-node to two-node seconds per update. Different hosts and samples can affect these ratios.",
        "",
        "Selection score differences use round 1 EMA checkpoints and matched evaluation seeds. Four validation targets can flag regressions but cannot establish equivalent accuracy. One timing round per configuration is exploratory.",
        "",
    ]
    rows = []
    for path in sorted(root.glob("1x8-*/comparison.json")):
        crop = int(path.parent.name.split("-")[1])
        if not (root / f"2x4-{crop}").exists():
            continue
        lines += [f"## {crop} tokens", ""]
        runs = []
        inputs = []
        for layout in LAYOUTS:
            directory = root / f"{layout}-{crop}"
            item = json.loads((directory / "comparison.json").read_text())
            plan = item["plan"]
            if layout == "1x8":
                ref = plan
                arms = list(item["timings"])
            if (
                not item["quality"]
                or plan["crop"] != crop
                or layout != f"{plan.get('nodes', 1)}x{plan.get('per_node', 8)}"
            ):
                raise ValueError(
                    f"Missing quality or wrong configuration in {directory}"
                )
            for key in (
                "reference",
                "manifests",
                "candidate_backend",
                "turbo_runtime",
                "seeds",
                "pairs",
                "expandable",
            ):
                if key == "manifests":
                    if any(
                        plan[key][k] != ref[key][k]
                        for k in ("candidate/core", "baseline/core")
                    ):
                        raise ValueError("Different model snapshots")
                elif plan.get(key) != ref.get(key):
                    raise ValueError(f"Unmatched {key}")
            if set(arms) != set(item["timings"]):
                raise ValueError("Different arms")
            native = directory / "native-summary.json"
            summary = json.loads(native.read_text())
            world = 16 if layout == "2x8" else 8
            if not (
                summary["complete"]
                and summary["finite"]
                and summary["world_size"] == summary["distinct_devices"] == world
                and summary["seconds_per_update"]
                == item["timings"]["native"][0]["seconds"]
            ):
                raise ValueError(f"Unmatched native summary in {directory}")
            inputs.append(fixed_inputs(summary))
            runs.append(item)
        if len(inputs) != 3 or inputs[0] != inputs[1] or inputs[0][2:] != inputs[2][2:]:
            raise ValueError("Mismatched fixed-batch replay, dataset or runtime")
        repeat = not ref["changes"] and ref["candidate_backend"] == "native"
        if repeat:
            lines += [
                "Candidate repeats native with identical source and dispatch.",
                "",
            ]
        lines += [
            "| Arm | 1×8 speed | 2×4 speed | 2×8 speed | Fixed batch vs 1×8 | 16 vs 8 crops/s | Efficiency |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        sections = []
        for arm in arms:
            times = [median(v["seconds"] for v in r["timings"][arm]) for r in runs]
            speeds = [median(v["speed"] for v in r["timings"][arm]) for r in runs]
            fixed = times[0] / times[1]
            eff = times[0] / times[2]
            label = (
                "Native repeat" if repeat and arm == "candidate" else suite.LABELS[arm]
            )
            lines.append(
                f"| {label} | {speeds[0]:.3f}× | {speeds[1]:.3f}× | {speeds[2]:.3f}× | {fixed - 1:+.1%} | {2 * eff:.3f}× | {eff:.1%} |"
            )
            for i, run in enumerate(runs):
                score = run["quality"]["selection"]
                t = run["timings"][arm]
                rows.append(
                    dict(
                        crop=crop,
                        layout=LAYOUTS[i],
                        arm=arm,
                        seed=run["plan"].get("train_seed", 42),
                        seconds=times[i],
                        crops_s=(8, 8, 16)[i] / times[i],
                        tokens_s=median(v["tokens"] for v in t),
                        speed=speeds[i],
                        peak_gib=max(v["peak"] for v in t),
                        selection=score[arm],
                        delta=score[arm] - score["native"],
                        efficiency=times[0] / times[i],
                    )
                )
        lines += [
            "",
            "| EMA selection Δ vs native | 1×8 | 2×4 | 2×8 |",
            "|---|---:|---:|---:|",
        ]
        for arm in arms:
            values = [r["quality"]["selection"] for r in runs]
            lines.append(
                "| "
                + suite.LABELS[arm]
                + " | "
                + " | ".join(f"{s[arm] - s['native']:+.5f}" for s in values)
                + " |"
            )
        for layout in LAYOUTS:
            sections.append(
                (
                    layout + " H100 · training crops per second",
                    {
                        v["arm"]: v["crops_s"]
                        for v in rows
                        if v["layout"] == layout and v["crop"] == crop
                    },
                )
            )
        suite.bars(
            root / f"scaling-{crop}.svg",
            f"Throughput   /   {crop} tokens",
            sections,
            arms,
        )
        lines += ["", f"![Throughput](scaling-{crop}.svg)", ""]
    if not rows:
        raise ValueError("No complete matrix")
    with (root / "scaling.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    suite.html_report(root, lines, "scaling.html")
    (root / "scaling.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
