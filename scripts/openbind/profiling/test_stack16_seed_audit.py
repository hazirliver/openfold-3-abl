"""Offline 2×8 audit reader tests with synthetic traces and protocol-2 metadata."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind import summarize
from scripts.openbind.profiling import stack16_seed_audit as reader
from scripts.openbind.profiling import stack16_seed_stage as builder
from scripts.openbind.profiling import stack_seed_audit as seed
from scripts.openbind.profiling import test_stack_seed_audit as fixture
from scripts.openbind.profiling.test_stack_seed_audit import lines, metadata, replaced

JOB = 9750
CLI = [sys.executable, "-BS", "-m", reader.__name__]


def draw(job, rank, i):
    record = fixture.row(8502, rank, i)
    index = i * 16 + rank + (0 if job in reader.BRIDGE else 3200)
    size = 384 if job in (8431, 8502) else 768
    record.update(
        datapoint_index=index,
        pdb_id=[f"private-{index}"],
        tokens=size,
        valid_tokens=size - 1,
        crop_sha256=seed._hash([job, index]),
    )
    if job == JOB:
        record["height"] = 9000 + 400 * rank + i
    return record


def audits(stage):
    refs = {}
    for job in (8431, 8432, 8502, JOB):
        folder = stage / f"audit-{job}"
        folder.mkdir()
        for rank in range(16):
            lines(
                folder / f"rank-{rank:05d}.jsonl",
                [draw(job, rank, i) for i in range(400)],
            )
        with patch.object(seed.audit, "RANKS", 16):
            refs[job] = seed._hash(seed.audit.load_audit(folder, 2)[1], canonical=True)
    return refs


def stage_inputs(stage):
    (stage / "pilot").mkdir()
    (stage / "env").mkdir()
    (stage / "env/runtime-8399.sha256").write_text(
        f"{seed.RUNTIME}  runtime-8399.tar\n"
    )
    weights = stage / seed.MODEL
    weights.write_bytes(b"weights")
    (stage / "weights.sha256").write_text(f"{seed._digest(weights)}  {weights.name}\n")
    subset = stage / "pilot/train_pdb_subset.yaml"
    subset.write_text("private subset")
    manifest = stage / "pilot.sha256"
    manifest.write_text(f"{seed._digest(subset)}  pilot/{subset.name}\n")
    (stage / "pilot.verified").write_text(f"{seed._digest(manifest)}  pilot.sha256\n")
    return seed._digest(weights), seed._digest(manifest)


def runs(stage):
    """Repurpose the existing pilot's event schema at 16 ranks over two epochs."""
    template = fixture.parent(stage)
    settings = (template / "runner.yaml").read_text()
    events = [
        json.loads(s)
        for s in (template / "metrics/rank-00000.jsonl").read_text().splitlines()
    ]
    parent = stage / reader.PARENT
    pins = []
    for epoch, run in enumerate((parent, stage / reader.REFERENCE)):
        (run / "metrics").mkdir(parents=True)
        source = parent / "checkpoints/last.ckpt" if epoch else stage / seed.MODEL
        config = run / "runner.yaml"
        config.write_text(
            settings.replace(str(template), str(run))
            .replace("num_nodes: 1", "num_nodes: 2")
            .replace("epoch_len: 1600", "epoch_len: 3200")
            .replace("max_epochs: 1", f"max_epochs: {epoch + 1}")
            .replace(
                "manual_checkpoint_loading: true",
                "manual_checkpoint_loading: " + ("false" if epoch else "true"),
            )
            .replace(str(stage / seed.MODEL), str(source.resolve()))
        )
        pilot = stage / "pilot.sha256"
        (run / "inputs.sha256").write_text(
            f"{seed._digest(config)}  {config}\n{seed._digest(pilot)}  {pilot}\n"
            f"{seed._digest(source.resolve())}  {source if epoch else source.name}\n"
        )
        runtime = "runtime-8399.sha256"
        (run / runtime).write_bytes((stage / "env" / runtime).read_bytes())
        calls = seed._load(template / "dispatch.json")
        fixture.write(
            run / "dispatch.json",
            calls if epoch else {k: v for k, v in calls.items() if "cueq" not in k},
        )
        if not epoch:
            (parent / "checkpoints").mkdir()
            (parent / "checkpoints/last.ckpt").symlink_to("epoch.ckpt")
            replay = parent / "replay/epoch-00001"
            replay.mkdir(parents=True)
        for rank in range(16):
            events[0].update(
                world_size=16, step=epoch * 200, device_assignment=f"{rank:064x}"
            )
            events[0]["requested_backends"]["use_cueq_triangle_kernels"] = bool(epoch)
            for row in events:
                row.update(rank=rank, epoch=epoch)
            for i, row in enumerate(events[1:-2], start=epoch * 200):
                row.update(step=i + 1, lr=min(i, 100) / 100 * 0.0003)
                sample = draw(8502, rank, i)
                row["microbatches"][0].update(
                    {k: sample[k] for k in seed.audit.FIELDS},
                    recycles=int(seed.SCHEDULE[i]),
                )
            for row in events[-2:]:
                row["step"] = (epoch + 1) * 200
            lines(run / f"metrics/rank-{rank:05d}.jsonl", events)
            if not epoch:
                metadata(
                    replay / f"rank-{rank:05d}.pt",
                    identity=dict(
                        format=1,
                        rank=rank,
                        world_size=16,
                        epoch=1,
                        step=200,
                        data_seed=43,
                        workers=1,
                        batch_size=1,
                        epoch_len=3200,
                        device="cuda",
                    ),
                    recycles=fixture.STATE,
                )
        summary = seed.load_run(run)[0]
        if not epoch:
            del summary["warmup_seconds"]
        fixture.write(run / "summary.json", summary)
        receipt = seed._load(template / "verified.json")
        receipt.update(global_step=(epoch + 1) * 200, next_epoch=epoch + 1)
        fixture.write(run / "verified.json", receipt)
        if not epoch:
            fixture.checkpoint(run)
        pins.append(
            (
                seed._load(run / "verified.json")["sha256"],
                *(
                    seed._hash(seed._load(run / f"{name}.json"), canonical=True)
                    for name in ("summary", "verified", "dispatch")
                ),
            )
        )
    return tuple(pins)


class AuditReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        root = cls.campaign = stage / "profiling/cpu"
        root.mkdir(parents=True)
        assert builder.stage(root) == reader.MANIFEST
        (root / "768.id").write_text(f"{JOB}\n")
        weights, pilot = stage_inputs(stage)
        refs = cls.refs = audits(stage)
        pins = runs(stage)
        state = seed._hash(fixture.STATE, canonical=True)
        # Replace only the trust anchors in a copy of the actual stdin script.
        program = subprocess.check_output([*CLI, "--emit"], text=True)
        mapping = {
            seed.WEIGHTS: weights,
            seed.PILOT: pilot,
            seed.RECYCLE_STATE: state,
            seed.REFERENCES[8502]: refs[8502],
            **{v: refs[k] for k, v in reader.BRIDGE.items()},
            **{
                old: new
                for a, b in zip(reader.PINS, pins, strict=True)
                for old, new in zip(a, b, strict=True)
            },
        }
        for anchor, value in mapping.items():
            assert program.count(anchor) == 1
            program = program.replace(anchor, value)
        cls.program = program
        cls.fixed = reader._fixed(JOB)
        cls.enterClassContext(
            patch.multiple(
                seed,
                WEIGHTS=weights,
                PILOT=pilot,
                RECYCLE_STATE=state,
                REFERENCES={8502: refs[8502]},
            )
        )
        cls.enterClassContext(
            patch.multiple(
                reader, PINS=pins, BRIDGE={k: refs[k] for k in reader.BRIDGE}
            )
        )
        tools = root / "src/scripts/openbind"
        cls.enterClassContext(
            patch.object(seed.audit, "__file__", str(tools / "check_audit.py"))
        )
        cls.enterClassContext(
            patch.object(summarize, "__file__", str(tools / "summarize.py"))
        )
        cls.report = reader.extract(stage, JOB)

    def test_emitted_reader_runs_in_frozen_stage(self):
        process = subprocess.run(
            [sys.executable, "-BS", "-", str(JOB)],
            input=self.program,
            text=True,
            cwd=self.stage,
            env=dict(os.environ, PYTHONPATH=str(self.campaign / "src")),
            capture_output=True,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout), self.report)
        self.assertNotIn("private", process.stdout)
        self.assertNotIn(str(self.stage), process.stdout)
        report = self.report
        self.assertEqual(report["matched_across_crops"], 6400)
        self.assertEqual(report["matched_seed_bridge"], 3200)
        self.assertEqual(report["changed_vs_42"], [3200, 3200])
        self.assertEqual(report["audit768_sha256"], self.refs[JOB])
        heights = [
            [draw(JOB, r, i)["height"] for i in range(200, 400)] for r in range(16)
        ]
        self.assertEqual(report["heights_sha256"], seed._hash(heights))
        self.assertEqual(
            report["prefix_heights_sha256"], seed._hash([r[:5] for r in heights])
        )
        self.assertEqual(report["timed_valid_tokens"], 2880 * 767)
        self.assertEqual(report["distinct_heights"], 3200)
        self.assertEqual(
            report["recycles_sha256"],
            "80ef6833d5571dea7a5cf41b5de92f2c2889a4fd01d216a1697efc950ccc96b2",
        )

    def test_unchanged_private_inputs(self):
        run, ref = self.stage / reader.PARENT, self.stage / reader.REFERENCE
        target = self.stage / f"audit-{JOB}/rank-00000.jsonl"
        for path, before, after in (
            (self.campaign / "768.id", str(JOB), str(JOB + 1)),
            (self.campaign / "audit.sbatch", "crop=768", "crop=384"),
            (target, '"height": 9000', '"height": true'),
            (target, '"height": 9000', '"height": 0'),
            (target, '"height": 9000', '"height": 9000, "height": 9000'),
            (target, "private-3200", "different"),
            (target, '"datapoint_index": 3200', '"datapoint_index": 20000'),
            (run / "runner.yaml", "data_seed: 43", "data_seed: 42"),
            (ref / "metrics/rank-00015.jsonl", '"recycles": 3', '"recycles": 1'),
            (ref / "metrics/rank-00014.jsonl", '"lr": 0.0003', '"lr": 0.0'),
            (ref / "verified.json", '"global_step": 400', '"global_step": 401'),
        ):
            with (
                self.subTest(path=path, corrupt=after),
                replaced(path, before, after),
                patch.object(seed.audit, "RANKS", 8),
            ):
                with self.assertRaises(ValueError):
                    reader.extract(self.stage, JOB)
                self.assertEqual(seed.audit.RANKS, 8)
                self.assertEqual(seed.REFERENCES, {8502: self.refs[8502]})

    def test_bridge_even_when_cross_crop_indices_match(self):
        # Epoch summaries omit indices. A consistent change across both old
        # crops must still fail the seed bridge.
        with (
            replaced(
                self.stage / "audit-8431/rank-00000.jsonl",
                '"datapoint_index": 3200',
                '"datapoint_index": 50000',
            ),
            replaced(
                self.stage / "audit-8432/rank-00000.jsonl",
                '"datapoint_index": 3200',
                '"datapoint_index": 50000',
            ),
            self.assertRaisesRegex(ValueError, "Seed bridge"),
        ):
            reader.extract(self.stage, JOB)

    def test_sidecar_and_checkpoint(self):
        run = self.stage / reader.PARENT
        for path in (
            run / "checkpoints/epoch.ckpt",
            run / "replay/epoch-00001/rank-00015.pt",
        ):
            original = path.read_bytes()
            try:
                path.write_bytes(original + b"changed")
                with self.assertRaises(ValueError):
                    reader._replay(run)
            finally:
                path.write_bytes(original)
        with (
            patch.object(seed, "RECYCLE_STATE", "0" * 64),
            self.assertRaisesRegex(ValueError, "RNG"),
        ):
            reader._replay(run)

    def test_report_validation(self):
        sample = dict(self.report, **self.fixed)
        del sample["receipt_sha256"]
        sample["receipt_sha256"] = seed._hash(sample, canonical=True)
        pretty = subprocess.check_output(
            [*CLI, "--validate", str(JOB)], input=json.dumps(sample), text=True
        )
        self.assertEqual(json.loads(pretty), sample)
        for fields in (
            dict(ranks=16.0),
            dict(seed=42),
            dict(minimum_height=0),
            dict(valid_tokens=320),
            dict(changed_vs_42=[1, 0]),
            dict(path="private"),
            dict(heights_sha256="x"),
        ):
            report = dict(self.report, **fields)
            del report["receipt_sha256"]
            report["receipt_sha256"] = seed._hash(report, canonical=True)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                reader.validate(report, JOB)
        with self.assertRaises(ValueError):
            reader.validate(dict(self.report, heights_sha256="0" * 64), JOB)
        with self.assertRaises(ValueError):
            reader.validate(self.report, JOB + 1)
        bad = subprocess.run(
            [*CLI, "--validate", str(JOB)],
            input='{"private":1,"private":2}',
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertNotIn("private", bad.stderr + bad.stdout)


if __name__ == "__main__":
    unittest.main()
