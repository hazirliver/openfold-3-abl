"""Exercise the seed-43 smoke reader in a disposable CPU-only pilot fixture."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun, stack16
from scripts.openbind.profiling import stack16_seed_reader as adapter
from scripts.openbind.profiling import stack16_seed_smoke as smoke
from scripts.openbind.profiling import stack_seed_audit as seed
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack16 import (
    campaign_fixture,
    lines,
    stage_fixture,
)
from scripts.openbind.summarize import load_run

JOB = 9751
TOOLS = Path("scripts/openbind/profiling")


def rewrite(path, mapping):
    text = path.read_text()
    for old, new in mapping.items():
        assert old in text
        text = text.replace(old, new)
    path.write_text(text)


def install(root):
    """Apply the same launch and reader edits as the disposable GPU checkout."""
    plan = json.loads((root / "plan.json").read_bytes())
    plan.update(train_seed=43, parent_job=8529, audit_job=9673)
    changes = smoke._changes()
    smoke.replace(
        root / "run_pair.sh", smoke.ORIGINAL["run_pair.sh"], changes.pop("run_pair.sh")
    )
    plan["launcher_sha256"] = rerun.sha(root / "run_pair.sh")
    for side in ("candidate", "baseline"):
        src = root / side / "src"
        tools = src / TOOLS
        adapter.adapt(tools / "stack16.py")
        for name, rules in changes.items():
            smoke.replace(tools / name, smoke.ORIGINAL[name], rules)
        manifest = root / side / "preflight/helpers"
        names = [s.split("  ", 1)[1] for s in manifest.read_text().splitlines()]
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in names})
        plan["manifests"][f"{side}/helpers"] = rerun.sha(manifest)
    write(root / "plan.json", plan)


def pilot(stage, folder, run):
    """Use seed 43 and give each rank and update a distinct height."""
    parent = stage / "runs/parent-native-384-8529"
    ref = stage / adapter.REFERENCE
    ref.parent.mkdir(parents=True)
    (stage / rerun.GRAPH_REFERENCE).rename(ref)
    (stage / stack16.PARENT).rename(parent)
    (stage / "audit-8431").rename(stage / "audit-8502")
    (stage / "audit-8432").rename(stage / "audit-9673")
    rewrite(parent / "verified.json", {"a" * 64: adapter.PARENT})
    rewrite(parent / "runner.yaml", {"seed: 42": "seed: 43"})
    rewrite(ref / "verified.json", {rerun.GRAPH_REFERENCE_SHA256: adapter.CHECKPOINT})
    for directory in (run, ref):
        config = directory / "runner.yaml"
        old = rerun.sha(config)
        config.write_text(
            config.read_text().replace("seed: 42", "seed: 43").replace("8433", "8529")
        )
        rewrite(
            directory / "inputs.sha256",
            {old: rerun.sha(config), "a" * 64: adapter.PARENT, "8433": "8529"},
        )
    calls = run / "dispatch.json"
    write(calls, smoke.PROJECTED)
    layout = folder / "rank-0/pair-layout.json"
    pair = json.loads(layout.read_bytes())
    for record in pair["records"]:
        if record["family"] != "confidence":
            record["count"] = 5 * pair["blocks"][record["family"]]
    write(layout, pair)
    for rank in range(16):
        name = f"rank-{rank:05d}.jsonl"
        audit = stage / "audit-9673" / name
        rows = [json.loads(s) for s in audit.read_text().splitlines()]
        for i, row in enumerate(rows):
            row["height"] = rank * 1000 + 3 * (i + 1)
        lines(audit, rows)
        chunk = run / f"chunk-{rank:05d}.json"
        chunks = json.loads(chunk.read_bytes())
        for row in chunks:
            row["height"] += rank * 1000
        write(chunk, chunks)
        for path in (ref / "metrics" / name, run / f"metrics/{name}.partial"):
            events = [json.loads(s) for s in path.read_text().splitlines()]
            for row in events:
                if row["event"] == "update":
                    row["lr"] = 0.0003
                    row["microbatches"][0]["recycles"] = int(
                        seed.SCHEDULE[row["step"] - 1]
                    )
            lines(path, events)
    write(ref / "summary.json", load_run(ref)[0])
    return parent, ref


class SeedReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        stage_fixture(stage)
        cls.root, cls.folder, cls.prefix = campaign_fixture(stage, JOB)
        install(cls.root)
        cls.parent, cls.ref = pilot(stage, cls.folder, cls.prefix)
        cls.reader = cls.root / "candidate/src" / TOOLS / "stack16.py"

    def read(self):
        return subprocess.run(
            [sys.executable, "-BS", "-", str(JOB)],
            input=self.reader.read_text(),
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            capture_output=True,
            text=True,
        )

    def test_dispatch_preflight(self):
        calls = self.prefix / "dispatch.json"
        for changed in (
            smoke.evidence._ARCHIVE,
            smoke.PROJECTED | {"_attention": 913},
            smoke.PROJECTED | {rerun.PREP_CALL: True},
            smoke.PROJECTED | {rerun.CLIP_CALL: 1},
        ):
            with self.subTest(changed=changed):
                original = calls.read_bytes()
                try:
                    write(calls, changed)
                    self.assertNotEqual(self.read().returncode, 0)
                finally:
                    calls.write_bytes(original)

    def test_wrong_placement_or_missing_cpu_proof(self):
        for nodes in (
            ["worker-1", "worker-1"],
            ["worker-0", "worker-11"],
            ["worker-2"],
            ["worker-9", "worker-0"],
        ):
            with self.subTest(nodes=nodes), patch.object(subprocess, "run") as invoke:
                with self.assertRaises((FileNotFoundError, ValueError)):
                    smoke.launch(self.root, nodes, "submit", self.root / "missing.json")
                invoke.assert_not_called()

    def test_snapshot_and_smoke(self):
        self.assertEqual(rerun.sha(Path(stack16.__file__)), adapter.SOURCE)
        self.assertEqual(rerun.sha(self.reader), adapter.READER)
        for old in ("8431", "8432", "8433", "9007"):
            self.assertNotIn(old, self.reader.read_text())
        result = self.read()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        for k, v in dict(
            job=JOB,
            train_seed=43,
            parent_job=8529,
            audit_job=9673,
            schedule_job=9130,
            matched_prefix_heights=80,
            cross_crop_identities=6400,
            matched_samples=80,
            minimum_height=603,
            maximum_height=15615,
            distinct_heights=80,
            compiled_calls=2560,
            chunk_checks=80,
            backward_checks=12480,
        ).items():
            self.assertEqual(data[k], v, k)
        for field in (
            str(self.stage),
            "example",
            "private",
            "seconds_per_update",
            "speedup",
        ):
            self.assertNotIn(field, result.stdout)

    def test_source_and_destination_pins(self):
        source = Path(stack16.__file__)
        with (
            patch.object(Path, "write_bytes", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            adapter.adapt(source)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack16.py"
            path.symlink_to(source)
            with self.assertRaises(ValueError):
                adapter.adapt(path)
            path.unlink()
            shutil.copyfile(source, path)
            with (
                patch.object(adapter, "READER", "0" * 64),
                self.assertRaises(ValueError),
            ):
                adapter.adapt(path)
            self.assertEqual(rerun.sha(path), adapter.SOURCE)
            with replaced(path, "8431", "8502"), self.assertRaises(ValueError):
                adapter.adapt(path)
            self.assertEqual(adapter.adapt(path), adapter.READER)
            with self.assertRaises(ValueError):
                adapter.adapt(path)
            self.assertEqual(rerun.sha(path), adapter.READER)

    def test_reject_height_schedule_and_smoke_drift(self):
        target = self.stage / "audit-9673/rank-00015.jsonl"
        trace = self.prefix / "metrics/rank-00015.jsonl.partial"
        for path, old, new in (
            (target, '"height": 15615', '"height": 15614'),
            (target, '"height": 15615', '"height": 15615.0'),
            (target, '"datapoint_index": 6399', '"datapoint_index": 6400'),
            (self.prefix / "chunk-00015.json", '"height": 15615', '"height": 15616'),
            (self.parent / "runner.yaml", "seed: 43", "seed: 42"),
            (self.ref / "verified.json", adapter.CHECKPOINT, "f" * 64),
            (self.ref / "metrics/rank-00015.jsonl", '"recycles": 3', '"recycles": 1'),
            (trace, '"lr": 0.0003', '"lr": 0.03'),
            (trace, '"valid_tokens": 600', '"valid_tokens": 599'),
            (trace, '"recycles": 3', '"recycles": 1'),
            (
                self.prefix / "dispatch.json",
                '"turbo_trimul": 600',
                '"turbo_trimul": 360',
            ),
            (
                self.folder / "rank-15/update-checks.json",
                '"calls": 156',
                '"calls": 155',
            ),
        ):
            with self.subTest(path=path, old=old), replaced(path, old, new):
                result = self.read()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(str(self.stage), result.stderr)


if __name__ == "__main__":
    unittest.main()
