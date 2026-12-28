"""Produce bounded, path-free receipts from the private December 28 exports.

Run with the folder of validated local readbacks. Each subcommand writes one
JSON document to stdout. The Slurm elapsed times must come from separate
completed-job accounting for the same two job IDs.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median

from scripts.openbind.profiling import combined_report, delivery_report, timeline_report
from scripts.openbind.profiling.hopper_checks import unique
from scripts.openbind.profiling.timeline_sql import require


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def recycle_summary(ranks):
    """Use mean rank intervals within a cohort. Cohort totals are descriptive."""
    require(
        len(ranks) == 8 and all(len(r) == 200 for r in ranks), "Incomplete rank data"
    )
    groups = {}
    for draws in zip(*(r[20:] for r in ranks), strict=True):
        recycles = draws[0]["recycles"]
        require(
            all(v["recycles"] == recycles for v in draws), "Divergent recycle schedule"
        )
        groups.setdefault(recycles, []).append(draws)
    result = {}
    for count, group in sorted(groups.items()):
        draws = [r for row in group for r in row]
        seconds = sum(d["seconds"] for d in draws)
        result[str(count)] = dict(
            updates=len(group),
            mean_rank_ms=seconds * 1000 / len(draws),
            gpu_pct=sum(d["gpu"] * d["seconds"] for d in draws) / seconds,
            watts=sum(d["watts"] * d["seconds"] for d in draws) / seconds,
            tokens_per_j=sum(d["tokens"] for d in draws)
            / sum(d["joules"] for d in draws),
        )
    return result


def delivery(data, cpu):
    require(data["jobs"] == [10322, 10323] and cpu["job"] == 10331, "Wrong replay")
    require(
        cpu["manifest"]
        == "3dfde2a7720ef73e6ea83094ad37fceb41ee0d355ccacca2287d501de7d54443",
        "Wrong CPU harness",
    )
    outputs = {}
    for key in ("baseline", "candidate"):
        rows = data[key]["rows"]
        summary = delivery_report.summarize(rows)
        require(
            json.loads(json.dumps(summary)) == data[key]["summary"],
            "Stale delivery summary",
        )
        ordinary = [r for rank in rows for r in rank[20:] if r["lead_ns"] >= 0]
        summary.update(
            ready=delivery_report.describe(ordinary),
            ready_draws=len(ordinary),
            queue_empty=sum(v["queue"] == 0 for rank in rows for v in rank[20:]),
            targeted_lead_s=[
                [i, k, rows[i][k - 201]["lead_ns"] / 1e9]
                for i, seq in ((2, (260, 261, 264)), (3, (373, 377, 385, 386)))
                for k in seq
            ],
        )
        outputs[key] = summary
    results = []
    for i, r in zip((2, 3), cpu["ranks"], strict=True):
        require(r["rank"] == i, "Wrong sampler rank")
        for n, x in enumerate(r["records"], 1):
            require(
                n == x["workers"]
                and x["depth"] == 12
                and x["draws"] == len(x["ready_ns"]) == 200,
                "Missing CPU preparation",
            )
            results.append(
                dict(
                    rank=i,
                    workers=n,
                    draws=200,
                    elapsed_s=x["elapsed_ns"] / 1e9,
                    sum_service_s=sum(x["service_ns"]) / 1e9,
                    sum_peak_rss_gib=sum(x["max_rss_kib"]) / 2**20,
                    min_shm_free_gib=x["min_shm_bytes"] / 2**30,
                )
            )
    return dict(
        timing=data["pair"],
        delivery=outputs,
        cpu=dict(job=cpu["job"], manifest=cpu["manifest"], results=results),
    )


def training(data, accounting):
    pair = data["pair"]
    result = combined_report.analyze(data["arms"], pair)
    require(json.loads(json.dumps(result)) == data["summary"], "Stale timing summary")
    require(
        set(accounting) == {arm["job"] for arm in data["arms"]},
        "Wrong allocation ledger",
    )
    for k, arm in zip(combined_report.ROLES, data["arms"], strict=True):
        row = result[k]
        require(
            math.isclose(row["seconds"], pair[k]["timed_seconds"], abs_tol=1e-6),
            "Summary clock drift",
        )
        hw = arm["hardware"]
        elapsed = accounting[arm["job"]]
        require(
            elapsed > row["seconds"] and hw["samples"]["total"] > 0,
            "Incomplete allocation",
        )
        all_tokens = sum(t["tokens"] for rank in arm["ranks"] for t in rank)
        row.update(
            job=arm["job"],
            allocation_s=elapsed,
            allocation_tokens_s=all_tokens / elapsed,
            timed_tokens_per_j=pair[k]["timed_valid_tokens"] / hw["timed"]["joules"],
            telemetry=hw["timed"],
            boards=[
                {k: b[k] for k in ("watts", "gpu", "sm_mhz", "limited", "peak_temp")}
                for b in hw["boards"]
            ],
            by_recycles=recycle_summary(arm["ranks"]),
            samples=hw["samples"],
            mean_loss=pair[k]["loss"]["mean"],
            mean_preclip=pair[k]["preclip"]["mean"],
        )
        if "startup" in arm:
            row["startup"] = arm["startup"]
    a, b = (result[k] for k in combined_report.ROLES)
    result.update(
        allocation_gain_pct=100
        * (b["allocation_tokens_s"] / a["allocation_tokens_s"] - 1),
        energy_efficiency_gain_pct=100
        * (b["timed_tokens_per_j"] / a["timed_tokens_per_j"] - 1),
    )
    return dict(
        seed=data["seed"],
        instrumented=data["instrumented"],
        plan_sha256=data["plan_sha256"],
        comparison=pair["comparison"],
        result=result,
    )


def crossover(data, clean):
    """Net the per-update change against the earlier identical role, by treatment."""
    require(
        data["instrumented"]
        and not clean["instrumented"]
        and data["seed"] == clean["seed"] == 42,
        "Invalid crossover reference",
    )
    rows = {}
    for role, a, b in zip(
        combined_report.ROLES, data["arms"], clean["arms"], strict=True
    ):
        series = []
        for j in range(20, 200):
            timings = [r["rows"][j] for r in a["sampler"]]
            trial = timings[0]["graph"]
            require(
                all(
                    r["step"] == 201 + j and r["graph"] == trial and r["calls"] == 20
                    for r in timings
                ),
                "Inconsistent sampler decision",
            )
            delta = []
            for x, y in zip(a["ranks"], b["ranks"], strict=True):
                p, q = x[j], y[j]
                require(
                    (p["step"], p["tokens"], p["recycles"])
                    == (q["step"], q["tokens"], q["recycles"]),
                    "Different treatment draws",
                )
                delta.append(1000 * (p["seconds"] - q["seconds"]))
            series.append(
                (
                    trial,
                    fmean(t["ms"] for t in timings),
                    fmean(delta),
                    fmean(t["seconds"] for t in [r[j] for r in a["ranks"]]) * 1000,
                )
            )
        rows[role] = series
    result = {}
    for k, values in rows.items():
        groups = [[v for v in values if v[0] == flag] for flag in (False, True)]
        require(all(len(g) == 90 for g in groups), "Unbalanced treatments")
        result[k] = {
            name: [fmean(r[i] for r in group) for group in groups]
            for i, name in enumerate(
                ("sampler_ms", "matched_change_ms", "update_ms"), 1
            )
        }
    # For each identical step the two roles received opposite treatments.
    # Differencing against their own clean references removes the kernel main
    # effect and a large part of the recycle / example cost.
    saved = []
    for a, b in zip(*rows.values(), strict=True):
        require(a[0] != b[0], "Treatments not complementary")
        saved.append((b[2] - a[2]) if a[0] else (a[2] - b[2]))
    result.update(
        mean_saved_ms=fmean(saved),
        median_saved_ms=median(saved),
        favorable_steps=sum(x > 0 for x in saved),
        block_saved_ms=[fmean(saved[i : i + 20]) for i in range(0, 180, 20)],
    )
    return result


def integrated(trial, clean, accounting, *, gate_control=None):
    """Compare one trial with its verified seed-42 controls."""
    from scripts.openbind.profiling import combined_768, latency_stage, latency_trial

    plan = latency_stage.PLAN
    controls = [
        (role, arm, clean["pair"][role])
        for role, arm in zip(combined_report.ROLES, clean["arms"], strict=True)
    ]
    gate = {}
    if gate_control is not None:
        from scripts.openbind.profiling import live_gate, live_gate_stage

        require(
            gate_control["plan_sha256"] == plan
            and gate_control["measurements"]["job"]
            == gate_control["arm"]["job"]
            == 10397,
            "Unexpected prior integrated control",
        )
        plan = live_gate_stage.PLAN
        controls.append(
            ("integrated", gate_control["arm"], gate_control["measurements"])
        )
        passes = []
        for screen, draws in zip(trial["screens"], trial["arm"]["ranks"], strict=True):
            live_gate.validate(screen["gates"], [d["recycles"] for d in draws])
            passes.extend(screen["gates"])
        gate["gate"] = dict(
            forwards=sum(r["passes"] for r in passes) * live_gate.BLOCKS,
            backwards=sum(r["backwards"] for r in passes),
            forward_checks=sum(r["forward_checks"] for r in passes),
            backward_checks=sum(r["backward_checks"] for r in passes),
        )
    require(
        trial["plan_sha256"] == plan
        and clean["plan_sha256"] == combined_768.PLAN
        and not clean["instrumented"]
        and clean["seed"] == 42
        and len(trial["screens"]) == 8,
        "Unexpected trials",
    )
    for rank, row in enumerate(trial["screens"]):
        latency_trial.validate(row, rank)
    results = {}
    for role, control, measurement in controls:
        comparison = trial["comparisons"][role]
        require(
            comparison["matched_samples"] == 1600
            and comparison["matched_replay_ranks"] == 8
            and comparison["lr_updates"] == 200,
            "Unmatched prior control",
        )
        arms = [control, trial["arm"]]
        pair = dict(
            original=measurement,
            tiles=trial["measurements"],
            comparison=comparison,
        )
        summary = combined_report.analyze(arms, pair)
        require(
            math.isclose(
                summary["throughput_gain_pct"],
                comparison["throughput_pct"],
                abs_tol=1e-6,
            ),
            "Inconsistent integrated rate",
        )
        evidence = dict(
            arms=arms,
            pair=pair,
            seed=42,
            instrumented=True,
            summary=summary,
            plan_sha256=trial["plan_sha256"],
        )
        receipts = training(evidence, {a["job"]: accounting[a["job"]] for a in arms})
        stats = receipts["result"]
        stats["control"] = stats.pop("original")
        stats["trial"] = stats.pop("tiles")
        results[role] = dict(comparison=comparison, **stats)
    return dict(
        plan_sha256=trial["plan_sha256"],
        seed=42,
        graphs=sum(x["graphs"] for x in trial["screens"]),
        checked_calls=sum(x["checked_calls"] for x in trial["screens"]),
        reduction_comparisons=sum(
            r["compared"] for x in trial["screens"] for r in x["updates"]
        ),
        sparse_comparisons=sum(
            r["compared"] and r["active"] < 4147
            for x in trial["screens"]
            for r in x["updates"]
        ),
        relative_to=results,
        **gate,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "key",
        choices=(
            "pair384",
            "pair768",
            "pair43",
            "pairClock",
            "pairSwitch",
            "integrated",
            "live_gate",
        ),
    )
    parser.add_argument("--elapsed", type=int, nargs="+", metavar="JOB_OR_SECONDS")
    args = parser.parse_args()
    data = read(args.folder / (args.key + ".json"))
    if args.key == "pair384":
        result = delivery(data, read(args.folder / "cpu-result.json"))
    elif args.key in ("integrated", "live_gate"):
        extra = args.key == "live_gate"
        if not args.elapsed or len(args.elapsed) != (8 if extra else 6):
            parser.error("Pass --elapsed JOB SECONDS for all allocations")
        accounting = dict(zip(args.elapsed[::2], args.elapsed[1::2], strict=True))
        result = integrated(
            data,
            read(args.folder / "pair768.json"),
            accounting,
            gate_control=read(args.folder / "integrated.json") if extra else None,
        )
    else:
        if not args.elapsed or len(args.elapsed) != 4:
            parser.error("Pass --elapsed JOB SECONDS JOB SECONDS")
        a, x, b, y = args.elapsed
        result = training(data, {a: x, b: y})
        if args.key == "pairClock":
            for k, arm in zip(combined_report.ROLES, data["arms"], strict=True):
                path = args.folder / f"all-{k}.jsonl"
                traces = [
                    json.loads(line, object_pairs_hook=unique)
                    for line in path.read_bytes().splitlines()
                ]
                result[k] = dict(
                    timeline=timeline_report.clock_summary(arm),
                    gaps_at_least_100ms=timeline_report.large_gaps(traces, arm),
                    traces=timeline_report.panel(
                        traces, arm, read(args.folder / f"owners-{k}.json")
                    ),
                )
        if args.key == "pairSwitch":
            result["crossover"] = crossover(data, read(args.folder / "pair768.json"))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
