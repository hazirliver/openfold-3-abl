"""Offline checks for the portable depth-8 export, including the stdin command."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import hopper_markers as markers
from scripts.openbind.profiling.hopper_queue import simulate
from scripts.openbind.summarize import load_run

ROOT = Path(__file__).resolve().parents[3]


def write(path, data):
    path.write_text(json.dumps(data))


def events(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def fixture(root):
    attempt = root / "cueq-384-markers.private"
    attempt.mkdir()
    run = root / "runs/compare-cueq-384-99999"
    (run / "metrics").mkdir(parents=True)
    (attempt / "run").write_text(str(run))
    (attempt / "id").write_text("99999")
    (attempt / "config").write_text("cueq 384 markers 232 238 400 0\n")
    (attempt / "verified").touch()
    (attempt / "job.log").write_text(
        "private host\n"
        + "".join(
            f"{r}: OF3_PREFETCH rank={r} workers=1 depth=8 persistent=False\n"
            for r in markers.RANKS
        )
    )
    (run / "runner.yaml").write_text("pl_trainer_args:\n  devices: 8\n  num_nodes: 1\n")
    write(run / "dispatch.json", dict(_cueq_triangle_attn=8, _cueq_triangle_mult=8))
    write(
        run / "verified.json",
        dict(
            global_step=400,
            next_epoch=2,
            online_delta=dict(trunk_max_abs=1),
            ema_delta=dict(trunk_max_abs=2),
        ),
    )
    for r in markers.RANKS:
        directory = attempt / f"rank-{r}"
        directory.mkdir()
        trainer = []
        worker = []
        metrics = [
            dict(
                event="start",
                step=200,
                rank=r,
                epoch=1,
                world_size=8,
                torch_version="2.10",
                precision="bf16-mixed",
                matmul_precision="high",
                device_assignment=f"private-{r}",
                device="private H100",
                diffusion_samples=32,
                turbo_backend=None,
                requested_backends=dict(use_cueq_triangle_kernels=True),
            )
        ]
        for step in range(201, 401):
            sample = dict(
                pdb_id=["private"],
                preferred_chain_or_interface=["private"],
                tokens=384,
                valid_tokens=252,
                recycles=0,
                crop_sha256="a" * 64,
                grad_norm=1.5,
                components=dict(loss=0.5),
            )
            metrics.append(
                dict(
                    event="update",
                    step=step,
                    epoch=1,
                    local_step=step - 200,
                    rank=r,
                    seconds=1,
                    finite=True,
                    lr=1e-5,
                    loss=0.5,
                    grad_norm=1.5,
                    peak_allocated_bytes=1000,
                    peak_reserved_bytes=1200,
                    microbatches=[sample],
                )
            )
            if step < 220:
                continue
            zero = (step - 1) * 10**9
            trainer.append(dict(phase="boundary", rank=r, step=step, time=zero + 10**9))
            if step == 220:
                continue

            def span(name, start, end, step=step, r=r, zero=zero):
                return dict(
                    phase=name,
                    rank=r,
                    step=step,
                    start=zero + start * 10**6,
                    end=zero + end * 10**6,
                    cpu=(end - start) * 10**6,
                )

            # Wait differs by rank. The last rank also enters the first reduce last.
            t = 0
            for label in markers.PHASES:
                size = 50
                if label == "wait":
                    size += r
                if label == "run_trunk":
                    trainer.append(span("template", t, t + 1))
                if label == "_sync_and_average_grads":
                    trainer.extend(span("reduce", t + i, t + i + 1) for i in (1, 4, 10))
                trainer.append(span(label, t, t + size))
                t += size
            worker.extend(
                [
                    span("create_all_features", -170, 35),
                    span("create_structure_features", -170, -115),
                    span("create_msa_features", -115, 15),
                    span("create_template_features", 15, 35),
                    span("collate", 36, 60),
                    dict(
                        phase="sample", step=step, rank=r, counts={"private": "private"}
                    ),
                ]
            )
        metrics.extend(
            [
                dict(
                    event="epoch_end",
                    step=400,
                    rank=r,
                    epoch=1,
                    timed_updates=180,
                    timed_seconds=180,
                ),
                dict(event="end", step=400, rank=r),
            ]
        )
        events(run / f"metrics/rank-{r:05d}.jsonl", metrics)
        events(directory / "trainer.jsonl", trainer)
        events(directory / "loader.jsonl", worker)
    (attempt / "rank-0/telemetry.csv").write_text(
        "header\n"
        + "".join(
            f"private,{i},1800 MHz,2000 MHz,63,665 W,700 W,20000 MiB,96 %\n"
            for i in markers.RANKS
        )
        + "partial"
    )
    summary = load_run(run)[0]
    write(run / "summary.json", summary)
    hashes = summary["input_hashes"].copy()
    hashes["valid_tokens"] = hashlib.sha256(
        json.dumps([[252] * 8] * 200).encode()
    ).hexdigest()
    write(
        attempt / "audit.json",
        dict(
            epochs=[{}, dict(epoch=1, samples=1600, input_hashes=hashes)],
            matches=[dict(epoch=1, matched_samples=1600, run=run.name)],
        ),
    )
    return attempt, run


class ExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.attempt, cls.run_dir = fixture(cls.root)

    def cli(self):
        return subprocess.run(
            [sys.executable, "-B", "-", self.attempt],
            input=Path(markers.__file__).read_text(),
            cwd=self.root,
            text=True,
            capture_output=True,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
        )

    def test_export(self):
        command = self.cli()
        self.assertEqual(command.returncode, 0, command.stderr)
        for text in ("private", str(self.root), "99999", "pdb_id", "crop_sha256"):
            self.assertNotIn(text, command.stdout)
        result = json.loads(command.stdout)
        summary = result["summary"]
        self.assertEqual(summary["depth"], 8)
        self.assertEqual(summary["timed_seconds"], 180)
        self.assertEqual(summary["all_updates_seconds"], 200)
        self.assertEqual(summary["arrival_spread_ms"]["mean"], 7)
        self.assertEqual(summary["last_arrival_longest_wait"], 180)
        self.assertEqual(summary["last_arrival_waited_for_collate"], 180)
        self.assertEqual(summary["telemetry_full_run"]["samples"], 8)
        self.assertEqual(summary["telemetry_full_run"]["skipped"], 1)
        phases = summary["phase_ms"]
        self.assertEqual(phases["all"]["elapsed"]["count"], 1440)
        self.assertEqual(phases["last_arrival"]["wait"]["mean"], 57)
        self.assertEqual(phases["last_arrival"]["wait_until_collated"]["mean"], 10)
        self.assertEqual(phases["last_arrival"]["wait_after_collated"]["mean"], 47)
        self.assertEqual(phases["last_arrival"]["average_outside_reduce"]["mean"], 47)
        self.assertEqual(phases["slowest_callback"]["wait"]["mean"], 50)
        self.assertEqual(simulate(result["timeline"], 8, reference_depth=8), 0)

    def test_fails_closed(self):
        for path, old, new in (
            (
                self.attempt / "job.log",
                "rank=6 workers=1 depth=8",
                "rank=6 workers=1 depth=4",
            ),
            (
                self.attempt / "audit.json",
                '"matched_samples": 1600',
                '"matched_samples": 1599',
            ),
            (
                self.run_dir / "metrics/rank-00005.jsonl",
                '"grad_norm": 1.5',
                '"grad_norm": NaN',
            ),
            (
                self.attempt / "rank-6/trainer.jsonl",
                '"phase": "reduce"',
                '"phase": "private"',
            ),
            (
                self.attempt / "rank-3/loader.jsonl",
                '"phase": "collate"',
                '"phase": "private"',
            ),
            (self.attempt / "rank-0/telemetry.csv", "private,7,", "private,6,"),
            (self.run_dir / "runner.yaml", "num_nodes: 1", "num_nodes: 2"),
        ):
            with self.subTest(field=old):
                original = path.read_text()
                self.assertIn(old, original)
                path.write_text(original.replace(old, new, 1))
                try:
                    result = self.cli()
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, "")
                    self.assertNotIn(str(self.root), result.stderr)
                    self.assertNotIn("private", result.stderr)
                finally:
                    path.write_text(original)

    def test_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            for rank in markers.RANKS:
                folder = attempt / f"rank-{rank}"
                folder.mkdir()
                sample = dict(
                    elapsed_ns=9_000_000,
                    queue_ns=8_000_000,
                    thread_ns=3_000_000,
                    poll_ns=1_000_000,
                    recv_ns=1_000_000,
                    unpickle_ns=5_000_000,
                    detach_ns=4_000_000,
                    detach_max_ns=1_000_000,
                    refill_ns=10_000,
                    queue_calls=1,
                    poll_calls=1,
                    unpickle_calls=1,
                    recv_calls=1,
                    detach_calls=40,
                    refill_calls=1,
                    wire_bytes=120,
                )
                rows = [dict(step=u, rank=rank, **sample) for u in range(201, 401)]
                write(folder / "handoff.json", rows)
            timeline = markers.extract(self.attempt, 221, 400)
            result = markers.handoff(attempt, timeline)
            self.assertEqual(result["all"]["detach_ms"]["count"], 1440)
            self.assertEqual(result["potential_ms"]["mean"], 4)
            self.assertEqual(result["last_arrival"]["detach_calls"]["mean"], 40)
            for change in (
                {"rank": 1},
                {"step": 202},
                {"extra": "private"},
                {"queue_ns": 2_000_000},
                {"detach_calls": 0},
                {"detach_ns": 7_000_000},
            ):
                write(folder / "handoff.json", [dict(rows[0], **change), *rows[1:]])
                with self.assertRaises(markers.Invalid):
                    markers.handoff(attempt, timeline)

    def test_published_control(self):
        base = ROOT / "docs/research/profiling/h100-20261223/exports/panel"
        t = {int(k): v for k, v in markers.read(base / "M01-timeline.json").items()}
        cycles = markers.read(base / "M01.json")["recycles"]
        samples = {u: [dict(recycles=cycles[u - 221])] * 8 for u in t}
        callback = {u: [r["elapsed"] for r in entry["ranks"]] for u, entry in t.items()}
        summary = markers.analyze(t, callback, samples)
        self.assertEqual(summary["last_arrival_longest_wait"], 117)
        self.assertEqual(summary["last_arrival_waited_for_collate"], 91)
        self.assertAlmostEqual(summary["arrival_spread_ms"]["mean"], 2657.1015)


if __name__ == "__main__":
    unittest.main()
