"""Clean delivery on both sides, collection counts and both job orders."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import paired_blocks, rerun, zip_receive
from scripts.openbind.profiling import zip_gc_clean_rank as clean
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_gc_activity import campaign


def sample(rank, scheduled):
    rows = []
    n = 4
    for step in clean.POINTS:
        count = clean.count(step, scheduled)
        n += count + int(not scheduled and step % 24 == 4)
        rows.append([step, n, *([0] * count)])
    return dict(rank=rank, scheduled=scheduled, thresholds=[2000, 10, 10], counts=rows)


class CountsTest(unittest.TestCase):
    def test_timing_order(self):
        for scheduled in (False, True):
            self.check_order(scheduled)

    def check_order(self, scheduled):
        events = []

        class Metrics:
            step = 200

            def on_train_batch_end(self, trainer, *args):
                self.step += 1
                events.append(("end", self.step))

        metrics = SimpleNamespace(UpdateMetrics=Metrics)
        trainer = SimpleNamespace(global_step=200)

        def run(path, rank, key, directory, helper, pilot, queue):
            self.assertEqual(key, "candidate-receive")
            m = helper.UpdateMetrics()
            for i in range(200):
                trainer.global_step += 1
                m.on_train_batch_end(trainer, None, None, None, i)

        def collect(gen):
            self.assertEqual(gen, 2)
            events.append(("drain", trainer.global_step))
            return 0

        def stats():
            return [{}, {}, {"collections": sum(k == "drain" for k, _ in events)}]

        fake = SimpleNamespace(
            collect=collect,
            get_stats=stats,
            isenabled=lambda: True,
            get_threshold=lambda: clean.THRESHOLDS,
            garbage=[],
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(clean, "gc", fake),
            patch.object(clean.receive_rank, "run", run),
        ):
            root = Path(tmp)
            clean.measure(None, 1, root, scheduled, metrics, None)
            self.assertIs(metrics.UpdateMetrics, Metrics)
            data = json.loads((root / "gc-counts.json").read_bytes())
            counts = clean.validate(data, 1, scheduled)
            self.assertEqual(counts["total"], 16 if scheduled else 2)
            self.assertEqual(counts["total"], counts["explicit"])
            self.assertEqual(events[-3:], [("drain", 400)] * 2 + [("end", 400)])
            steps = [i for k, i in events if k == "drain"]
            self.assertEqual(
                steps, [*range(220, 401, 12), 400] if scheduled else [220, 400, 400]
            )
            for step in set(steps):
                self.assertLess(
                    events.index(("drain", step)), events.index(("end", step))
                )

    def test_invalid_counts(self):
        for field, value in (
            ("rank", True),
            ("scheduled", 1),
            ("thresholds", [700, 10, 10]),
        ):
            with self.assertRaises(ValueError):
                clean.validate(sample(1, True) | {field: value}, 1, True)
        for value in ([232, 0, 1], [232, 5], [231, 6, 1], [232, 6, -1]):
            data = sample(1, True)
            data["counts"][1] = value
            with self.assertRaises(ValueError):
                clean.validate(data, 1, True)


class CleanTest(unittest.TestCase):
    reverse = True

    @classmethod
    def setUpClass(cls):
        original = rerun.prepare

        def prepare(*args, **kwargs):
            return original(
                *args,
                **(
                    kwargs
                    | dict(
                        zip_gc_observe=False,
                        zip_gc_clean=True,
                        receiver_first=cls.reverse,
                    )
                ),
            )

        with patch.object(rerun, "prepare", prepare):
            campaign(cls)
        (cls.root / "submission/ids").write_text(
            "candidate clean-2 95002\ncandidate clean-1 95001\n"
            if cls.reverse
            else "candidate clean-1 95001\ncandidate clean-2 95002\n"
        )
        for rank in range(8):
            dest = f"rank-{rank}/receiver.json"
            shutil.copyfile(cls.receive[0] / dest, cls.sync[0] / dest)
            for scheduled, (attempt, _, _) in ((True, cls.receive), (False, cls.sync)):
                write(attempt / f"rank-{rank}/gc-counts.json", sample(rank, scheduled))

    def execute(self, reader=zip_receive):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-", "95001", "95002"],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=Path(reader.__file__).read_text(),
            capture_output=True,
            text=True,
        )

    def test_read(self):
        result = self.execute()
        self.assertEqual(result.returncode, 0, result.stderr)
        q = json.loads(result.stdout)
        self.assertEqual(q["control"]["gen2"]["explicit"], 16)
        self.assertEqual(q["scheduled"]["gen2"]["total"], 128)
        result = self.execute(paired_blocks)
        self.assertEqual(result.returncode, 0, result.stderr)
        blocks = json.loads(result.stdout)
        self.assertEqual(paired_blocks.verify(blocks, q), blocks)

    def test_enforce(self):
        for path, before, after in (
            (
                self.receive[0] / "rank-7/gc-counts.json",
                '"scheduled": true',
                '"scheduled": false',
            ),
            (
                self.root
                / "candidate/src/scripts/openbind/profiling/zip_gc_clean_rank.py",
                "import gc",
                "import gc  ",
            ),
            (self.root / "submission/ids", "clean-2", "clean-1"),
        ):
            with replaced(path, before, after):
                result = self.execute()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
                self.assertNotIn("private", result.stderr)

    def test_dry(self):
        cli = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "S01",
            "--pairs",
            "1",
            "--zip-wide-12",
            "--zip-receiver-pair",
            "--zip-gc-clean",
            "--node",
            "worker-6",
        ]
        for extra in (
            ["--node", "worker-11"],
            ["--zip-gc-schedule"],
            ["--zip-gc-observe"],
            ["--receiver-first", "--zip-gc-schedule"],
            ["--receiver-first", "--zip-gc-observe"],
        ):
            self.assertEqual(
                subprocess.run(cli + extra, capture_output=True).returncode, 2
            )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = rerun.prepare(
                root,
                "S01",
                rerun.BASE,
                1,
                zip_wide_12=True,
                zip_receiver_pair=True,
                receiver_first=self.reverse,
                zip_gc_clean=True,
                turbo_runtime=8399,
            )
            plan.update(nodes=1, per_node=8, train_seed=42)
            write(root / "plan.json", plan)
            subprocess.run(
                ["bash", "run_pair.sh", "dry"],
                cwd=root,
                capture_output=True,
                check=True,
            )
            commands = (root / "submission/commands").read_text().splitlines()
            self.assertEqual(len(commands), 2)
            self.assertIn("--dependency=afterok:100", commands[1])
            for command, key in zip(
                commands,
                zip_receive.KEYS[::-1] if self.reverse else zip_receive.KEYS,
                strict=True,
            ):
                path = Path((root / "candidate/plan" / key).read_text().strip())
                self.assertIn(str(path), command)
                self.assertIn("-t 00:45:00", command)
                self.assertIn(
                    "exec python scripts/openbind/profiling/zip_gc_clean_rank.py",
                    (path / "job").read_text(),
                )


class ControlFirstTest(CleanTest):
    reverse = False


if __name__ == "__main__":
    unittest.main()
