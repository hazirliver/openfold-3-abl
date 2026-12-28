"""Synthetic checks for the completed 16-rank timing reader."""

import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind import profiling
from scripts.openbind.profiling import (
    compare_runs,
    rerun,
    zip16_compare,
    zip16_proof,
    zip_compare,
)
from scripts.openbind.profiling.test_graph_depth import fixture, replaced, write
from scripts.openbind.profiling.test_observations import sample
from scripts.openbind.profiling.test_zip16_proof import example

JOBS = (90001, 90002)
PLAN = dict(nodes=2, per_node=8, train_seed=42, parent_job=8433, audit_job=8431)


def workers(folder, side, proof):
    results = zip_compare.check_stream(
        folder / "zip-stream", side, zip_compare.counts(proof["stream"]), proof16=proof
    )
    return results, zip_compare.rss(folder, side, world=16)


def arm(root, side, job, seconds):
    """Use the real rank metrics reader, clock integration and worker counters."""
    base = root / side
    (base / "runs").mkdir(parents=True, exist_ok=True)
    attempt, run = fixture(base, "clean-1", str(job), 12, world=16)
    (attempt / "node").write_text("private,second")
    (attempt / "zip-rss").mkdir()
    (attempt / "zip-stream").mkdir()
    audit = json.loads((attempt / "audit.json").read_bytes())
    write(attempt / "audit.json", audit | dict(audit="audit-8431"))
    stage = root.parents[1]
    parent = stage / "runs/parent-native-384-8433/checkpoints/last.ckpt"
    config = run / "runner.yaml"
    config.write_text(
        config.read_text() + "  batch_size: 1\n  epoch_len: 3200\n"
        f"  restart_checkpoint_path: {parent}\n  devices: 8\n  num_nodes: 2\n"
    )
    hooks = [
        f"scripts/openbind/{k}.py"
        for k in ("metrics", "dispatch", "pilot_rank", "replay", "turbo")
    ]
    (run / "inputs.sha256").write_text(
        f"{rerun.sha(config)}  {config}\n{'a' * 64}  {parent}\n"
        f"{rerun.sha(stage / 'pilot.sha256')}  {stage}/pilot.sha256\n"
        + "".join(f"{rerun.sha(base / 'src' / name)}  {name}\n" for name in hooks)
    )
    obs = root / "observations" / f"{side}-clean-1"
    obs.mkdir(parents=True)
    for rank in range(16):
        path = run / f"metrics/rank-{rank:05d}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows[1:-2]:
            row.update(seconds=seconds, peak_reserved_bytes=256)
            if rank == 15 and side == "candidate" and row["step"] == 235:
                (draw,) = row["microbatches"]
                draw["components"]["loss"] = row["loss"] = 2.0
                draw["grad_norm"] = row["grad_norm"] = 17.0
        rows[-2]["timed_seconds"] = seconds * 180
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        write(
            obs / f"gpu-{rank:05d}.json",
            dict(
                job=str(job),
                rank=rank,
                node=rank // 8,
                local=rank % 8,
                device=f"{rank:064x}",
                bounds=[[200 + i, seconds * i + 2] for i in range(201)],
                samples=[
                    dict(sample(t), limit_w=700, watts=650, mj=650000 * t, gpu=100)
                    for t in range(1, seconds * 200 + 6, 4)
                ],
            ),
        )
        write(
            attempt / "zip-rss" / f"{side}-{rank}.json",
            dict(rank=rank, count=200, peak_kib=1024 + rank),
        )
        for count in (20, 44, 200):
            n = count * (rank + 2) if side == "candidate" else 0
            write(
                attempt / "zip-stream" / f"{side}-{rank}-{count}.json",
                dict(
                    rank=rank,
                    count=count,
                    elapsed_ns=count * 10**9,
                    cpu_ns=count * 900000000,
                    native_members=n,
                    native_input_bytes=n * 100,
                    native_output_bytes=n * 2000,
                    native_ns=n * 123,
                    fallback_ns=0,
                    fallback_members=0,
                    fallback_input_bytes=0,
                    fallback_output_bytes=0,
                ),
            )
    write(run / "summary.json", compare_runs.load_run(run)[0])
    return attempt, run, obs


class Zip16CompareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        (stage / "env").mkdir()
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-native-384-8433"
        parent.mkdir(parents=True)
        for folder in (stage / "env", parent):
            (folder / "runtime-8399.sha256").write_text("d" * 64)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        root = cls.root = stage / "profiling/repeat-private1"
        (root / "submission").mkdir(parents=True)
        (root / "submission/ids").write_text(
            "baseline clean-1 90001\ncandidate clean-1 90002\n"
        )
        write(root / "plan.json", PLAN)
        for side in ("baseline", "candidate"):
            hooks = root / side / "src/scripts/openbind"
            hooks.mkdir(parents=True)
            for name in ("metrics", "dispatch", "pilot_rank", "replay", "turbo"):
                (hooks / f"{name}.py").write_text("synthetic")
        cls.control = arm(root, "baseline", JOBS[0], 5)
        cls.decoder = arm(root, "candidate", JOBS[1], 4)
        proof = example()
        zip16_proof.validate(proof)
        # Staging and its private digest pins are tested independently.
        scaffold = SimpleNamespace(
            validate_plan=lambda plan: zip16_compare.require(
                plan == PLAN, "Wrong metadata"
            ),
            stage=lambda root, plan: proof,
            workers=workers,
        )
        cls.enterClassContext(
            patch.object(profiling, "zip16_stage", scaffold, create=True)
        )

    def test_two_nodes_and_matched_tails(self):
        data = zip16_compare.extract(self.root, *JOBS)
        self.assertNotIn("decoder_first", data)
        self.assertEqual(data["matched_samples"], 3200)
        self.assertEqual(data["comparison"]["throughput_pct"], 25)
        self.assertEqual(data["comparison"]["worst_update"]["largest_rank"], 15)
        self.assertEqual(data["comparison"]["max_loss_delta"], 1 / 16)
        self.assertAlmostEqual(data["comparison"]["mean_capped_norm_delta"], 9 / 3200)
        self.assertEqual(data["candidate"]["preclip"]["above_threshold"], 1)
        self.assertEqual(data["candidate"]["archive_elapsed_s"], 180 * 16)
        self.assertEqual(data["baseline"]["stream"]["201_400"]["native_members"], 0)
        for side in ("baseline", "candidate"):
            row = data[side]
            self.assertEqual(row["worker_peak_kib"], 1039)
            self.assertEqual(len(row["node_telemetry"]), 2)
            self.assertEqual(row["timed_valid_tokens"], 301 * 16 * 180)
            p = row["power"]
            self.assertEqual(p["intervals"], p["samples"] - 16)
            self.assertEqual(p["full_and_90pct"], p["samples"])
            self.assertEqual(p["intervals_90pct"], p["intervals"])
        for value in ("private", "example", "sha256", "parent-native", str(self.root)):
            self.assertNotIn(value, json.dumps(data, allow_nan=False))

    def test_role_order_is_independent_of_argument_order(self):
        with self.assertRaisesRegex(ValueError, "Unexpected paired jobs"):
            zip16_compare.extract(self.root, *reversed(JOBS))
        ledger = self.root / "submission/ids"
        entries = ledger.read_text()
        reversed_entries = "".join(reversed(entries.splitlines(keepends=True)))
        with replaced(ledger, entries, reversed_entries):
            with self.assertRaisesRegex(ValueError, "Unexpected paired jobs"):
                zip16_compare.extract(self.root, *JOBS)
            # Reordering the lines alone does not reverse the assigned job IDs.
            with (
                patch.object(profiling.zip16_stage, "validate_plan", lambda plan: None),
                replaced(self.root / "plan.json", "{", '{"decoder_first": true, '),
                self.assertRaisesRegex(ValueError, "Unexpected paired jobs"),
            ):
                zip16_compare.extract(self.root, *JOBS)

    def test_rank_swap_with_unchanged_pooled_bytes(self):
        stream = self.decoder[0] / "zip-stream"
        with (
            replaced(
                stream / "candidate-14-200.json",
                '"native_members": 3200',
                '"native_members": 3201',
            ),
            replaced(
                stream / "candidate-15-200.json",
                '"native_members": 3400',
                '"native_members": 3399',
            ),
            self.assertRaisesRegex(ValueError, "rank volumes"),
        ):
            zip16_compare.extract(self.root, *JOBS)

    def test_placement_and_telemetry(self):
        attempt, _, obs = self.control
        last = obs / "gpu-00015.json"
        for path, old, new in (
            (attempt / "node", "private,second", "private,private"),
            (attempt / "node", "private,second", "second,private"),
            (last, '"local": 7', '"local": 0'),
            (last, '"node": 1', '"node": 0'),
            (last, '"limit_w": 700', '"limit_w": 680'),
            (last, "000f", "000e"),
            (last, "[201, 7]", "[201, 8]"),
        ):
            with (
                self.subTest(change=old),
                replaced(path, old, new),
                self.assertRaises(ValueError),
            ):
                zip16_compare.extract(self.root, *JOBS)

    def test_schedule_mismatch_with_consistent_cpu_hashes(self):
        _, run, _ = self.decoder
        summary = run / "summary.json"
        original = summary.read_bytes()
        try:
            with replaced(
                run / "metrics/rank-00015.jsonl", '"recycles": 1', '"recycles": 3'
            ):
                write(summary, compare_runs.load_run(run)[0])
                with self.assertRaisesRegex(ValueError, "Unmatched devices"):
                    zip16_compare.extract(self.root, *JOBS)
        finally:
            summary.write_bytes(original)

    def test_reject_wrong_scope_and_checkpoint(self):
        attempt, run, _ = self.control
        for path, old, new in (
            (attempt / "audit.json", "audit-8431", "audit-8047"),
            (attempt / "audit.json", '"samples": 3200', '"samples": 1600'),
            (
                attempt / "job.log",
                "rank=15 workers=1 depth=12",
                "rank=15 workers=1 depth=8",
            ),
            (run / "verified.json", '"global_step": 400', '"global_step": 399'),
            (run / "runner.yaml", "epoch_len: 3200", "epoch_len: 1600"),
            (attempt / "zip-rss/baseline-15.json", '"rank": 15', '"rank": 1'),
            (self.root / "submission/ids", "90002", "90001"),
        ):
            with (
                self.subTest(change=old),
                replaced(path, old, new),
                self.assertRaises(ValueError),
            ):
                zip16_compare.extract(self.root, *JOBS)

    def test_cli(self):
        out = io.StringIO()
        with (
            patch.object(Path, "cwd", return_value=self.root),
            patch.object(sys, "argv", ["-", *map(str, JOBS)]),
            patch.object(sys, "stdout", out),
        ):
            runpy.run_path(zip16_compare.__file__, run_name="__main__")
        self.assertEqual(
            json.loads(out.getvalue())["comparison"]["seconds_saved_per_update"], 1
        )


if __name__ == "__main__":
    unittest.main()
