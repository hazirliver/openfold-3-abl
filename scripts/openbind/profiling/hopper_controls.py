"""Estimate run-to-run spread among verified depth-8 cuEq controls at 384."""

import argparse
import sys
from itertools import combinations
from pathlib import Path
from statistics import fmean, median

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.openbind.profiling import collect, extend_seeds, hopper_compare, suite
from scripts.openbind.profiling.compare_runs import require


def scores(root, report, arm):
    plan, data = report["plan"], report["timings"]
    extra = root.with_name(root.name + "-seeds.json")
    if extra.exists():
        receipt = collect.read(extra)
        payload = {k: receipt[k] for k in ("source", "job", "scores")}
        require(extend_seeds.analyze(root, payload) == receipt, "Bad seed extension")
        return [r["selection"][arm] for r in receipt["per_seed"]]
    require(plan["seeds"] in ([0], list(range(5))), "Unexpected seed panel")
    return [
        suite.quality(root, dict(plan, seeds=[i]), data)["selection"][arm]
        for i in plan["seeds"]
    ]


def control(root):
    report = hopper_compare.load(root)
    plan = report["plan"]
    require(
        (plan["nodes"], plan["per_node"], plan["crop"], plan["train_seed"])
        == (1, 8, 384, 42)
        and plan["pairs"] == 1
        and plan["turbo_runtime"] == 8399
        and plan["matched_screen"]
        and not plan.get("shared_readinto"),
        "Expected a single 384-token matched screen with the original reader",
    )
    side, arm = "baseline", "cueq"
    if plan["experiment"] == "prefetch-8":
        require(plan["candidate_backend"] == "cueq", "Wrong depth-8 reference")
        side, arm = "candidate", "candidate"
    row = report["timings"][arm][0]
    require(row["prefetch"] == 8, "Wrong prefetch depth")
    key = arm + "-1"
    jobs = (root / "submission/ids").read_text().splitlines()
    (job,) = [int(j) for s, k, j in map(str.split, jobs) if (s, k) == (side, key)]
    run = collect.read(root / side / "runs" / f"compare-cueq-384-{job}/summary.json")
    provenance = dict(run["provenance"])
    placement = provenance.pop("placement")
    require(
        all(provenance[k] for k in ("source", "data", "runtime")), "Missing provenance"
    )
    curve = report["curves"][key]
    panel = collect.read(root / "quality" / arm / "0/scores.json")
    signature = (
        plan["manifests"][side + "/core"],
        provenance,
        [
            run[k]
            for k in (
                "input_hashes",
                "requested_backends",
                "turbo_backend",
                "diffusion_samples",
                "precision",
                "matmul_precision",
                "device",
                "torch_version",
            )
        ],
        row["dispatch"],
        curve["valid_tokens"],
        curve["lr"],
        panel["dataset"],
        panel["weights"],
        panel["torch"],
        {k: sorted(v) for k, v in panel["targets"].items()},
    )
    return dict(
        signature=signature,
        placement=placement,
        name=root.name,
        job=job,
        seconds=row["seconds"],
        total=row["total"],
        loss=curve["loss"],
        p95=sorted(curve["max_rank_s"][20:])[170],
        scores=scores(root, report, arm),
    )


def render(rows):
    require(len({r["job"] for r in rows}) == len(rows) >= 2, "Need distinct controls")
    require(
        all(r["signature"] == rows[0]["signature"] for r in rows), "Unmatched controls"
    )
    places = {}
    print("# Repeated cuEq controls at depth 8\n")
    print(
        "One node, eight GPUs, 384 tokens, training seed 42. The comparison checks "
        "the core source digest, parent, runtime, input and recycle hashes, dispatch, "
        "precision, tokens per update, learning rates and evaluator. Launcher and "
        "helper revisions can differ. Letters identify distinct placement digests.\n"
    )
    print(
        "| Source | Job | Placement | s/update | P95 s | All 200 s | "
        "Selection seed 0 | Seeds 0–4 mean |"
    )
    print("|---|---:|:---:|---:|---:|---:|---:|---:|")
    for r in sorted(rows, key=lambda r: r["job"]):
        place = places.setdefault(r["placement"], chr(65 + len(places)))
        panel = r["scores"]
        avg = f"{fmean(panel):.6f}" if len(panel) == 5 else "—"
        name = r["name"]
        print(
            f"| [{name}]({name}/comparison.md) | {r['job']} | {place} | "
            f"{r['seconds']:.4f} | {r['p95']:.3f} | {r['total']:.2f} | "
            f"{panel[0]:.6f} | {avg} |"
        )
    print(
        "\nTiming uses updates 221–400. P95 uses the slowest rank. The original "
        "depth-8 trial contributes its depth-8 candidate. The other screens "
        "contribute the unmodified cuEq control.\n"
    )
    pairs = list(combinations(rows, 2))
    for label, subset in [
        ("All placements", pairs),
        (
            "Same placement",
            [(a, b) for a, b in pairs if a["placement"] == b["placement"]],
        ),
    ]:
        if not subset:
            continue
        gaps = [
            100
            * (max(a["seconds"], b["seconds"]) / min(a["seconds"], b["seconds"]) - 1)
            for a, b in subset
        ]
        losses = [
            [abs(i - j) for i, j in zip(a["loss"], b["loss"], strict=True)]
            for a, b in subset
        ]
        unit = "pair" if len(subset) == 1 else "pairs"
        print(
            f"- {label} ({len(subset)} {unit}). Faster/slower throughput gap "
            f"{median(gaps):.2f}% median, {max(gaps):.2f}% largest. "
            f"Across all 200 updates, pairwise mean absolute loss gap "
            f"{median(map(fmean, losses)):.6f} median. Largest single gap "
            f"{max(map(max, losses)):.6f}."
        )
    for label, n, needed in (
        ("Seed 0", 1, 1),
        ("Seed 0 on extended panel", 1, 5),
        ("Seeds 0–4 averaged", 5, 5),
    ):
        values = [fmean(r["scores"][:n]) for r in rows if len(r["scores"]) >= needed]
        if len(values) >= 2:
            print(
                f"- {label} ({len(values)} endpoints). Weighted selection spans "
                f"{max(values) - min(values):.6f} on the same four targets."
            )
    print(
        "\nThese descriptive gaps share runs. They cannot establish a significance "
        "threshold or quality equivalence. Confirm small gains with repeated "
        "alternating pairs on the same placement. Keep the faster reader in a "
        "separate control group."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    render([control(root) for root in parser.parse_args().directories])
