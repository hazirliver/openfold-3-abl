"""Check trace, timing, hardware and replay summaries without a GPU or Slurm."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import (
    campaign_summary,
    combined_report,
    gc_cadence,
    sampler_switch,
    wave_report,
)
from scripts.openbind.profiling import joint_counter_report as counters
from scripts.openbind.profiling import retention_768 as retain
from scripts.openbind.profiling import timeline_report as trace
from scripts.openbind.profiling.test_combined_report import clock

RECEIPTS = (
    Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261228"
)


class Summary(unittest.TestCase):
    def test_pooled_clean_training(self):
        # Reconstruct equal work independently of the per-run percentages.
        rows = []
        for seed in (42, 43):
            trial = campaign_summary.read(RECEIPTS / f"seed{seed}.json")
            quality = campaign_summary.read(RECEIPTS / f"quality{seed}.json")
            self.assertFalse(trial["instrumented"])
            self.assertEqual((trial["seed"], quality["train_seed"]), (seed, seed))
            self.assertEqual(trial["comparison"]["matched_samples"], 1600)
            self.assertEqual(quality["checkpoint_step"], 400)
            result = trial["result"]
            rows.append(result)
            self.assertEqual(len(result["block_saved_ms"]), 12)
            self.assertGreater(min(result["block_saved_ms"]), 0)
            for key in ("original", "tiles"):
                arm = result[key]
                self.assertEqual(arm["job"], quality["pairs"][0][key + "_job"])
                self.assertEqual(arm["samples"]["watts_700"], 0)
                self.assertEqual(arm["ready"], 1440)
        self.assertEqual(sum(len(r["clip_mismatches"]) for r in rows), 13)
        for cost, rate, tokens, gain in (
            ("seconds", "tokens_s", 1631544, 2.89),
            ("allocation_s", "allocation_tokens_s", 1815072, 1.69),
            ("joules", "timed_tokens_per_j", 1631544, 3.76),
        ):
            totals = []
            work = []
            for role in ("original", "tiles"):
                arms = [r[role] for r in rows]
                times = [
                    a["telemetry"][cost] if cost == "joules" else a[cost] for a in arms
                ]
                totals.append(sum(times))
                work.append(
                    [round(t * a[rate]) for a, t in zip(arms, times, strict=True)]
                )
                self.assertEqual(sum(work[-1]), tokens)
            self.assertEqual(work[0], work[1])
            self.assertAlmostEqual(100 * (totals[0] / totals[1] - 1), gain, places=2)

    def test_integrated_controls(self):
        clean = campaign_summary.read(RECEIPTS / "seed42.json")["result"]
        trial = campaign_summary.read(RECEIPTS / "integrated.json")
        self.assertEqual(trial["graphs"], 199 * 20 * 8)
        self.assertEqual(trial["checked_calls"], 5 * 20 * 8)
        self.assertEqual(trial["reduction_comparisons"], 20 * 8)
        self.assertGreater(trial["sparse_comparisons"], 0)
        for key, result in trial["relative_to"].items():
            self.assertEqual(result["trial"]["job"], 10397)
            self.assertEqual(result["control"]["job"], clean[key]["job"])
            self.assertEqual(result["faster_blocks"], 12)
            self.assertEqual(len(result["clip_mismatches"]), 6)
            for field in ("seconds", "allocation_s", "tokens_s", "peak_gib"):
                self.assertAlmostEqual(result["control"][field], clean[key][field])

    def test_final_gate_and_operator_checks(self):
        clean = campaign_summary.read(RECEIPTS / "seed42.json")["result"]
        previous = campaign_summary.read(RECEIPTS / "integrated.json")
        trial = campaign_summary.read(RECEIPTS / "live.json")
        self.assertEqual(
            trial["gate"],
            dict(
                forwards=8 * 48 * 687,
                backwards=8 * 48 * 200,
                forward_checks=8 * 48 * 3,
                backward_checks=8 * 48,
            ),
        )
        self.assertEqual(trial["checked_calls"], 800)
        self.assertEqual(trial["reduction_comparisons"], 160)
        comparisons = trial["relative_to"]
        current = comparisons["original"]["trial"]
        self.assertEqual(current["job"], 10615)
        self.assertEqual(current["samples"]["watts_700"], 0)
        self.assertEqual(current["ready"], 1440)
        controls = {
            "original": clean["original"],
            "tiles": clean["tiles"],
            "integrated": previous["relative_to"]["tiles"]["trial"],
        }
        for role, control in controls.items():
            pair = comparisons[role]
            self.assertEqual(pair["control"]["job"], control["job"])
            self.assertEqual(pair["trial"], current)
            self.assertEqual(pair["faster_blocks"], 12)
            self.assertEqual(pair["comparison"]["matched_replay_ranks"], 8)
            for rate, gain in (
                ("tokens_s", "throughput_gain_pct"),
                ("allocation_tokens_s", "allocation_gain_pct"),
                ("timed_tokens_per_j", "energy_efficiency_gain_pct"),
            ):
                self.assertAlmostEqual(
                    pair[gain], 100 * (current[rate] / control[rate] - 1)
                )

    def test_single_checkpoint_panels(self):
        from statistics import fmean

        original = campaign_summary.read(RECEIPTS / "quality42.json")["pairs"][0]
        for label, training, job, crosses_zero in (
            ("integrated", 10397, 10540, False),
            ("live_gate", 10615, 10889, True),
        ):
            panel = campaign_summary.read(RECEIPTS / f"quality-{label}.json")
            self.assertEqual(
                (panel["training_job"], panel["quality_job"]), (training, job)
            )
            self.assertEqual([r["seed"] for r in panel["per_seed"]], list(range(5)))
            for key in ("selection", "rmsd"):
                self.assertAlmostEqual(
                    panel[key], fmean(r[key] for r in panel["per_seed"])
                )
            deltas = [
                a["selection"] - b["original"]
                for a, b in zip(panel["per_seed"], original["per_seed"], strict=True)
            ]
            self.assertEqual(sum(d > 0 for d in deltas), 2)
            means = [fmean(deltas[:i] + deltas[i + 1 :]) for i in range(5)]
            self.assertEqual(min(means) < 0 < max(means), crosses_zero)

    def test_complete_trace_receipts(self):
        clock = campaign_summary.read(RECEIPTS / "clock.json")
        runs = [clock[role] for role in combined_report.ROLES]
        from scripts.openbind.profiling import allrank_stage, integrated_profile

        for name, recipe in (
            ("shapes", allrank_stage),
            ("profile", integrated_profile),
        ):
            record = campaign_summary.read(RECEIPTS / f"{name}.json")
            self.assertEqual(record["plan_sha256"], recipe.PLAN)
            self.assertEqual(record["timeline_sha256"], recipe.TIMELINE)
            self.assertEqual(record["timeline"]["steps"], 172)
            self.assertEqual(record["over_95"], 32)
            self.assertTrue(
                all(r["direct_pct"] >= 95 for r in record["per_rank_update"])
            )
            self.assertEqual(
                record["traces"]["checkpoints"]["modules"]["pairformer_stack"][
                    "replayed"
                ],
                1536,
            )
            runs.append(record)
        self.assertEqual(
            [run["timeline"]["job"] for run in runs], [10325, 10324, 10412, 10716]
        )
        self.assertEqual(sum(len(r["traces"]["step_ms"]) for r in runs), 126)
        self.assertEqual(sum(len(r["gaps_at_least_100ms"]) for r in runs), 284)
        self.assertEqual(
            sum(r["traces"]["entire"]["activities"]["kernel"] for r in runs), 14004062
        )
        for run in runs:
            self.assertEqual(run["traces"]["entire"]["ambiguous_correlations"], 0)
            for gap in run["gaps_at_least_100ms"]:
                self.assertFalse(gap["crosses_ema"])
                self.assertAlmostEqual(
                    gap["ms"],
                    gap["before_sync_ms"] + gap["in_sync_ms"] + gap["after_return_ms"],
                )
                self.assertLessEqual(gap["isolated_advance_ms"], gap["before_sync_ms"])
                self.assertLessEqual(gap["next_advance_ms"], gap["after_return_ms"])

    def test_drop_capture_and_reselect_last_after_gc(self):
        ranks = [combined_report.clocks(clock(i), i) for i in range(8)]
        arm = dict(job=1, timelines=ranks, arrivals=combined_report.alignment(ranks))
        for x in ranks[-1]["rows"]:
            x["full_gc_before_sync_ms"] = 10
        result = trace.clock_summary(arm)
        self.assertEqual(result["steps"], 164)
        self.assertEqual(result["last_arrivals"], {7: 164})
        self.assertAlmostEqual(result["gc_model"]["ms"]["mean"], 0.1)
        x = trace.gap_context(arm, 3, 233, 0.2, 1.2)
        self.assertAlmostEqual(x["host_ms"]["ema"], 0.3)
        self.assertAlmostEqual(x["host_ms"]["loss"], 0.2)
        ranks[-1]["rows"][50]["arrival_relative_ms"] = -0.1
        with self.assertRaises(ValueError):
            trace.clock_summary(arm)

    def test_ambiguous_launch_and_non_nccl_denominator(self):
        row = dict(
            step_ns=[{}],
            wall_ns=dict(no_activity=2),
            kernel_phase_ns={"untagged": 5, "run": 7},
            untagged_host_phase_ns={"backward": 3, "unmarked": 2},
            duration_ns={"kernel": 12},
            calls={"kernel": 4},
            compute_coverage_ns={
                "launch_thread": 2,
                "host_enclosure": 3,
                "unmarked": 2,
            },
            unmarked_compute_ns={"cast": 2},
            nccl_kernel_ns={"nccl": 5},
            ambiguous_correlations=1,
            extra_ops_ns={},
            engine_only_ns={},
            gap_ns={"api_entered_in_gap": 2},
            launch_gaps=[],
        )
        result = trace.partition_summary([row])
        self.assertAlmostEqual(result["compute_launch_or_node_pct"], 200 / 7)
        self.assertAlmostEqual(result["compute_with_host_pct"], 500 / 7)
        with self.assertRaises(ValueError):
            trace.partition_summary([dict(row, unmarked_compute_ns={})])
        with self.assertRaises(ValueError):
            trace.panel([dict(row, first=232, last=232, rank=0)])

    def test_crossover_nets_kernel_and_board_costs(self):
        clean = dict(instrumented=False, seed=42, arms=[])
        for fixed in (3, 5):
            rows = [
                dict(step=i, recycles=i % 3, tokens=740, seconds=fixed + i % 3)
                for i in range(201, 401)
            ]
            clean["arms"].append(dict(ranks=[deepcopy(rows) for _ in range(8)]))
        switched = deepcopy(clean)
        switched["instrumented"] = True
        for delta, role, arm in zip(
            (0.1, 0.2), combined_report.ROLES, switched["arms"], strict=True
        ):
            tape = sampler_switch.schedule(role)
            rows = [
                dict(step=i, graph=g, calls=20, ms=100 - 15 * g)
                for i, g in enumerate(tape, 201)
            ]
            arm["sampler"] = [dict(rows=deepcopy(rows)) for _ in range(8)]
            for r in arm["ranks"]:
                for entry, g in zip(r, tape, strict=True):
                    entry["seconds"] += delta - 0.015 * g
        summary = campaign_summary.crossover(switched, clean)
        self.assertAlmostEqual(summary["mean_saved_ms"], 15)
        for v in summary["block_saved_ms"]:
            self.assertAlmostEqual(v, 15)
        switched["arms"][0]["sampler"][4]["rows"][27]["calls"] = 19
        with self.assertRaises(ValueError):
            campaign_summary.crossover(switched, clean)

    def test_distinguish_launch_means_and_sums(self):
        rows = []
        for arm in (False, True):
            for i, k in enumerate(counters.STAGES):
                d = dict.fromkeys(counters.KEYS, 1)
                d.update(occupancy_pct=i)
                leaf = k == "sr_leaf_kernel"
                geom = [12, 4, 768, 128, 1, 1]
                if leaf:
                    geom = [12, 4, 24 if i == 9 else 56, 256, 1, 1]
                rows.append(
                    dict(
                        kernel=k + ("_stats" if arm and leaf else ""),
                        geometry=geom,
                        passes=5,
                        metrics=d,
                    )
                )
        result = counters.summarize(rows)["joint"]["sr_leaf_kernel"]
        self.assertEqual(result["dram_bytes"], 4)
        self.assertEqual(result["occupancy_pct"], 6)
        self.assertEqual(result["registers"], 1)
        rows[-1]["geometry"][0] = 13
        with self.assertRaises(ValueError):
            counters.summarize(rows)

    def test_reproduce_wave_dispatch(self):
        for key in ("wave", "wide", "direct"):
            row = json.loads((RECEIPTS / f"{key}.json").read_bytes())
            job = row.pop("job")
            expected = row.pop("manifest")
            self.assertEqual(wave_report.validate(row, job)["manifest"], expected)
            row["orders"][0].reverse()
            with self.assertRaises(ValueError):
                wave_report.validate(row, job)

    def test_check_cadence_reader_and_wrong_role(self):
        for role, pin in gc_cadence.PINS.items():
            script = gc_cadence.emit(role)
            self.assertIn(pin, script)
            self.assertIn("cadence.json", script)

    def test_suffix_preserves_prefix(self):
        calls = []

        def run(blocks, args, blocks_per_ckpt, use_reentrant):
            calls.append((blocks_per_ckpt, len(blocks)))
            for b in blocks:
                args = b(args)
            return args

        blocks = [lambda x: x + 1] * 48
        for n in (0, 1, 3):
            calls.clear()
            self.assertEqual(retain.run_blocks(run, n, None, blocks, 3, 1, False), 51)
            self.assertEqual(calls, [(1, 48 - n)] + ([(None, n)] if n else []))
        with self.assertRaises(ValueError):
            retain.run_blocks(run, 1, None, blocks, 3, 1, True)
