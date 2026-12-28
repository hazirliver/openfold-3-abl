"""Print a paired Markdown comparison for one or more collected H100 suites."""

import argparse
import io
import math
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from statistics import fmean, median

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.openbind.profiling import collect, hopper_report, suite, training
from scripts.openbind.profiling.compare_runs import require


def contributions(quality, reference, candidate, expected):
    """Allocate each metric's weight equally across its eligible targets."""
    require(reference.keys() == candidate.keys() == suite.PANEL, "Unmatched targets")
    weights = quality["weights"]
    total = sum(weights.values())
    require(math.isfinite(total) and total > 0, "Invalid selection weights")
    result = dict.fromkeys(sorted(suite.PANEL), 0.0)
    for key, weight in weights.items():
        eligible = quality["metrics"][key]["targets"]
        require(
            eligible
            and len(set(eligible)) == len(eligible)
            and all(
                {t for t, row in arm.items() if key in row} == set(eligible)
                for arm in (reference, candidate)
            ),
            "Unmatched metric eligibility",
        )
        for target in eligible:
            diff = candidate[target][key] - reference[target][key]
            result[target] += weight * diff / (len(eligible) * total)
    require(
        math.isclose(sum(result.values()), expected, rel_tol=0, abs_tol=1e-12),
        "Contributions do not reproduce paired selection",
    )
    return result


def load(root):
    # collect.verify regenerates CSVs and charts. Keep the original evidence
    # read-only and skip the large profiler binaries outside its receipt checks.
    with tempfile.TemporaryDirectory() as tmp:
        copy = shutil.copytree(
            root, Path(tmp) / "suite", ignore=shutil.ignore_patterns("raw")
        )
        report = collect.read(copy / "comparison.json")
        with redirect_stdout(io.StringIO()):
            collect.verify(copy)
        report["curves"] = training.load(copy, report)
        plan = report["plan"]
        if report.get("quality") and len(plan["seeds"]) > 1:
            report["by_seed"] = {
                seed: suite.quality(copy, dict(plan, seeds=[seed]), report["timings"])[
                    "selection"
                ]
                for seed in plan["seeds"]
            }
            backend = plan["candidate_backend"]
            report["contributions"] = {
                seed: contributions(
                    report["quality"],
                    collect.read(
                        copy / "quality" / backend / str(seed) / "scores.json"
                    )["targets"],
                    collect.read(
                        copy / "quality" / "candidate" / str(seed) / "scores.json"
                    )["targets"],
                    row["candidate"] - row[backend],
                )
                for seed, row in report["by_seed"].items()
            }
        if report["plan"].get("observe"):
            report["distribution"] = {}
            for key, run in report["observations"]["runs"].items():
                records = [
                    collect.read(copy / "observations" / key / f"gpu-{rank:05d}.json")
                    for rank in range(len(run["gpus"]))
                ]
                result = hopper_report.distribution(
                    [
                        sample
                        for record in records
                        for sample in hopper_report.timed_samples(record)
                    ]
                )
                if "power" in result:
                    result["windows"] = hopper_report.counter_windows(
                        records, plan["per_node"]
                    )
                report["distribution"][key] = result
        return report


def sensors(report, key, world):
    if not report["plan"].get("observe"):
        return "— | — | —"
    # collect.verify already integrates the per-rank samples using
    # observations.training and checks the recorded aggregate against them.
    run = report["observations"]["runs"][key]
    require(len(run["gpus"]) == world, "Missing GPU measurements")
    gauge = run["timed"]
    active = fmean(g["seconds"] * g["gpu"] / 100 for g in run["gpus"])
    return f"{gauge['watts']:.1f} | {gauge['gpu']:.1f}% | {active:.1f}"


def contrasts(candidate, reference):
    """Divide within each round before summarizing over rounds."""
    return [
        (
            ref["seconds"] / new["seconds"],
            ref["total"] / new["total"],
            ref["seconds"] - new["seconds"],
            ref["total"] - new["total"],
            new["peak"] - ref["peak"],
        )
        for new, ref in zip(candidate, reference, strict=True)
    ]


def details(report, labels):
    """Compare like dispatch paths. Suite deltas use the native reference."""
    plan = report["plan"]
    backend = plan["candidate_backend"]
    reference = labels[backend]
    arms = [backend, "candidate"]
    if plan.get("also_cueq"):
        arms.insert(1, "cueq")
    keys = [(arm, i, f"{arm}-{i}") for i in range(1, plan["pairs"] + 1) for arm in arms]
    lines = []
    if curves := report.get("curves"):
        lines += [
            "",
            "### Timing tails and training agreement",
            "",
            "| Arm | Round | P50 s | P95 s | Mean loss | Mean absolute gap | "
            "Max gap | Mean gradient norm |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm, i, key in keys:
            ref, run = curves[f"{backend}-{i}"], curves[key]
            require(
                run["valid_tokens"] == ref["valid_tokens"] and run["lr"] == ref["lr"],
                "Unmatched tokens or learning rates by update",
            )
            gaps = [abs(a - b) for a, b in zip(run["loss"], ref["loss"], strict=True)]
            timed = sorted(run["max_rank_s"][20:])
            require(
                len(timed) == 180 and len(gaps) == 200, "Incomplete training window"
            )
            lines.append(
                f"| {labels[arm]} | {i} | {timed[89]:.3f} | {timed[170]:.3f} | "
                f"{fmean(run['loss']):.6f} | {fmean(gaps):.6f} | {max(gaps):.6f} | "
                f"{fmean(run['grad_norm']):.6f} |"
            )
        lines += [
            "",
            f"Nearest-rank percentiles use the slowest rank on updates 221–400. "
            f"Loss gaps compare the same update against {reference} across all 200. "
            "Gradient norms are measured before clipping.",
        ]
    if distribution := report.get("distribution"):
        lines += [
            "",
            "### Board readings during timed updates",
            "",
            "| Arm | Round | P95 W | Peak W | 100% active / samples | "
            "Below 200 W at 100% | ≥500 W at 100% |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for arm, i, key in keys:
            d = distribution[key]
            lines.append(
                f"| {labels[arm]} | {i} | {d['p95']:.1f} | {d['peak']:.1f} | "
                f"{d['full']:,} / {d['samples']:,} | "
                f"{hopper_report.share(d['low'], d['full'])} | "
                f"{hopper_report.share(d['high'], d['full'])} |"
            )
        lines += [
            "",
            "The last two columns use only readings at 100% reported GPU activity. "
            "Samples are pooled across ranks and can miss short peaks.",
        ]
        if any("power" in distribution[k] for _, _, k in keys):
            lines += [
                "",
                "| Arm | Round | Enforced W | Mean / limit | P95 / limit | "
                "≥90% power | 100% active and ≥90% power |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for arm, i, key in keys:
                d = distribution[key]
                if p := d.get("power"):
                    limits = f"{p['min_limit']:g}"
                    if p["min_limit"] != p["max_limit"]:
                        limits += f"–{p['max_limit']:g}"
                    lines.append(
                        f"| {labels[arm]} | {i} | {limits} | "
                        f"{p['mean_fraction']:.1%} | {p['p95_fraction']:.1%} | "
                        f"{p['near_limit'] / d['samples']:.1%} | "
                        f"{p['full_near_limit'] / d['samples']:.1%} |"
                    )
            lines += [
                "",
                "Each reading uses its own enforced power limit. Both final "
                "columns divide by all timed readings, including idle samples. "
                "The average of the readings can differ from time-weighted watts.",
            ]
        if any(distribution[k].get("windows") for _, _, k in keys):
            lines += [
                "",
                "| Arm | Round | Counter W/GPU | Per-rank hit range | "
                "Median interval (s) | Intervals ≥90% | Rank-updates ≥90% | "
                "Peak rank-update |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for arm, i, key in keys:
                if w := distribution[key].get("windows"):
                    lines.append(
                        f"| {labels[arm]} | {i} | {w['mean_w']:.1f} | "
                        f"{w['min_hit']:.1%}–{w['max_hit']:.1%} | "
                        f"{w['median_spacing']:.3f} | "
                        f"{w['intervals_near']:,} / {w['intervals']:,} | "
                        f"{w['updates_near']:,} / {w['updates']:,} | "
                        f"{w['max_update']:.1%} |"
                    )
            lines += [
                "",
                "A hit is a reading with 100% activity and ≥90% power. "
                "The range shows hit rates across ranks. Counter watts use "
                "the change in cumulative energy divided by elapsed time. "
                "Interval and rank-update counts use power alone, relative to "
                "the enforced limit. Rank updates interpolate counter readings "
                "at callback boundaries. Samples on different GPUs can coincide.",
            ]
    if quality := report.get("quality"):
        n = len(plan["seeds"])
        lines += [
            "",
            f"### Round 1 validation · {n} evaluation seed{'s' if n != 1 else ''}",
            "",
            f"| Metric | Eligible targets | {reference} | Candidate | Change |",
            "|---|---:|---:|---:|---:|",
        ]
        scores = quality["selection"]
        rows = [("Weighted selection", "—", scores[backend], scores["candidate"])]
        for k, metric in quality["metrics"].items():
            a = metric["arms"]
            rows.append(
                (k, len(metric["targets"]), a[backend]["mean"], a["candidate"]["mean"])
            )
        for name, targets, ref, new in rows:
            lines.append(
                f"| {name} | {targets} | {ref:.6f} | {new:.6f} | {new - ref:+.6f} |"
            )
        lines += [
            "",
            f"Changes subtract {reference} from the candidate. Lower RMSD is better. "
            "Four targets screen for regressions. They cannot establish equivalence.",
        ]
        if seeds := report.get("by_seed"):
            require(
                list(seeds) == plan["seeds"]
                and len(seeds) == n
                and all(set(row) == set(scores) for row in seeds.values())
                and all(
                    math.isclose(
                        fmean(row[arm] for row in seeds.values()),
                        score,
                        rel_tol=0,
                        abs_tol=1e-12,
                    )
                    for arm, score in scores.items()
                ),
                "Evaluation seed scores disagree with the verified average",
            )
            columns = [labels[a] for a in arms] + [
                f"Change vs {labels[a]}" for a in arms[:-1]
            ]
            lines += [
                "",
                "Weighted selection by evaluation seed. Each arm reuses its first "
                "training checkpoint across the same four targets.",
                "",
                "| Seed | " + " | ".join(columns) + " |",
                "|---|" + "---:|" * len(columns),
            ]
            for seed, row in [*seeds.items(), ("Mean", scores)]:
                cells = [f"{row[a]:.6f}" for a in arms] + [
                    f"{row['candidate'] - row[a]:+.6f}" for a in arms[:-1]
                ]
                lines.append(f"| {seed} | " + " | ".join(cells) + " |")
            if changes := report.get("contributions"):
                targets = sorted(suite.PANEL)
                lines.extend(
                    [
                        "",
                        f"Contributions to selection change vs {labels[backend]}. "
                        "Each metric splits its weight among eligible targets. "
                        "Rows sum to the paired change before rounding.",
                        "",
                        "| Seed | " + " | ".join(targets) + " |",
                        "|---|" + "---:|" * len(targets),
                    ]
                )
                means = {t: fmean(r[t] for r in changes.values()) for t in targets}
                for seed, row in [*changes.items(), ("Mean", means)]:
                    cells = [f"{row[t]:+.6f}" for t in targets]
                    lines.append(f"| {seed} | " + " | ".join(cells) + " |")
    return lines


def render(report):
    plan, data = report["plan"], report["timings"]
    backend = plan["candidate_backend"]
    arms = plan.get("arms", suite.ARMS)
    rounds = plan["pairs"]
    require(
        backend != "candidate"
        and {"native", backend, "candidate"} <= set(data)
        and set(data) == set(arms)
        and rounds > 0
        and all(len(rows) == rounds for rows in data.values()),
        "Need native, the stock candidate backend and candidate in every round",
    )
    nodes, per = plan["nodes"], plan["per_node"]
    labels = suite.arm_labels(plan)
    unit = "round" if rounds == 1 else "rounds"
    lines = [
        f"## {labels['candidate']} · {labels[backend]} dispatch · "
        f"{nodes}×{per} H100 · {plan['crop']} tokens · {rounds} matched {unit}",
        "",
    ]
    if "train_seed" in plan:
        lines += [f"Training seed {plan['train_seed']}.", ""]
    depth = suite.expected_prefetch(plan, "candidate")
    if depth:
        scope = (
            "All arms use" if plan.get("shared_prefetch") else "Only the candidate uses"
        )
        lines += [f"{scope} ordered prefetch depth {depth}.", ""]
    if plan.get("shared_readinto"):
        lines += ["All arms use the same bounded archive reader.", ""]
    lines += [
        "| Arm | Round | s/update | Valid tokens/s | First 20 s | All 200 s | "
        "Peak GiB | Mean W/GPU | GPU active | Active s/GPU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        for i, row in enumerate(data[arm], 1):
            require(
                all(
                    math.isfinite(row[k]) and row[k] > 0
                    for k in ("seconds", "tokens", "warmup", "total", "peak")
                )
                and row["total"] > row["warmup"],
                "Invalid timing or memory measurement",
            )
            ref = data["native"][i - 1]
            require(
                math.isclose(
                    row["tokens"] * row["seconds"], ref["tokens"] * ref["seconds"]
                ),
                "Unmatched valid token count",
            )
            lines.append(
                f"| {labels[arm]} | {i} | {row['seconds']:.4f} | {row['tokens']:.1f} | "
                f"{row['warmup']:.1f} | {row['total']:.1f} | {row['peak']:.2f} | "
                f"{sensors(report, f'{arm}-{i}', nodes * per)} |"
            )
    lines += [
        "",
        "| Candidate vs | Round | Timed speedup | All 200 speedup | "
        "s saved/update | s saved over 200 | Peak Δ GiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    controls = [backend, "native"]
    if plan.get("also_cueq"):
        require("cueq" in data and backend == "turbo", "Missing cuEq control")
        controls.insert(1, "cueq")
    for arm in dict.fromkeys(controls):
        pairs = contrasts(data["candidate"], data[arm])
        rows = list(enumerate(pairs, 1))
        if rounds > 1:
            rows.append(("Median", tuple(map(median, zip(*pairs, strict=True)))))
        for i, (speed, total, saved, whole, peak) in rows:
            lines.append(
                f"| {labels[arm]} | {i} | {speed:.4f}× | {total:.4f}× | "
                f"{saved:+.4f} | {whole:+.1f} | {peak:+.3f} |"
            )
    lines += [
        "",
        "Timed updates 221–400 include input waits. The full 200 include the first "
        "20 warmup updates. Ratios above 1 favor the candidate. Peak allocation "
        "is the maximum over ranks. A positive peak change means more memory.",
    ]
    if plan.get("observe"):
        lines.append(
            "Timed watts and activity average time-weighted rank readings. Active "
            "seconds estimate kernel activity per GPU, including collective waits."
        )
    else:
        lines.append("GPU telemetry was unavailable for this suite.")
    if rounds == 1:
        lines.append("One matched round is exploratory.")
    lines.extend(details(report, labels))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", type=Path, nargs="+")
    print("\n".join(render(load(path)) for path in parser.parse_args().suites), end="")
