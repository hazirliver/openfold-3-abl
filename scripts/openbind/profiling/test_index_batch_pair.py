"""Run both staged index readers, preflight and worker against synthetic data."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_batch_pair as trial
from scripts.openbind.profiling import paired_blocks, rerun
from scripts.openbind.profiling.snapshot_edits import replace

FIXTURE = "eda0d424f0f123bd7ebee89a0c1f46ed2ccfe95309f2b6705f3617b72312f62a"


def fixture(folder):
    """Keep the original fixture's control campaign and eight-rank replay."""
    old = "group-index-768-smoke.json"
    new = "group-index-batch-768-live.json"
    p = Path("docs/research/profiling/hopper-20261225") / new
    dest = folder.parents[2] / p
    dest.parent.mkdir(parents=True)
    shutil.copyfile(rerun.ROOT / p, dest)
    name = "test_stack_index_pair.py"
    shutil.copyfile(rerun.HERE / name, folder / name)
    # The private harness imports the frozen tests from the checkout.
    imports = "from scripts.openbind.profiling import compare_runs, rerun"
    init = "                self.hooks = []"
    counter = (
        init
        + """
                self.stack = self_case.enterContext(ExitStack())
                self.record = self.hooks.append"""
    )
    check = "                    self.assertEqual(counts.hooks, counts.expected)"
    validate = (
        """                    if counts.expected:
                        self.assertIs(source._checked_index_batch(True), True)
                        with self.assertRaises(ValueError):
                            source._checked_index_batch(False)
                        counts.stack.close()
                        self.assertIs(source._checked_index_batch(False), False)
"""
        + check
    )
    prepare = (
        "            source = SimpleNamespace(**({name: object()} if indexed else {}))"
    )
    changes = [
        (imports, "from contextlib import ExitStack\n" + imports, 1),
        ("9452", "9721", 7),
        ("9500", "9900", 3),
        ("9501", "9901", 3),
        (old, new, 1),
        ("{rerun.INDEX_CALL: 8}", "{rerun.INDEX_CALL: 8, pair.BATCH_CALL: 4}", 1),
        ("        class Counts:", "        self_case = self\n        class Counts:", 1),
        (init, counter, 1),
        (
            prepare,
            prepare + "\n            if indexed:\n"
            "                source._checked_index_batch = lambda x: x",
            1,
        ),
        (
            "[rerun.INDEX_CALL] if indexed",
            "[rerun.INDEX_CALL, pair.BATCH_CALL] if indexed",
            1,
        ),
        (check, validate, 1),
        (
            "(rerun.INDEX_CALL, 8.0),",
            "(rerun.INDEX_CALL, 8.0), (pair.BATCH_CALL, 3), (pair.BATCH_CALL, 4.0),",
            1,
        ),
        (
            'self.assertEqual(result[role]["first_index_calls"], 8 * i)',
            'self.assertEqual(result[role]["first_index_calls"], 8 * i)\n'
            '            self.assertEqual(result[role]["first_batch_checks"], 4 * i)',
            1,
        ),
    ]
    replace(folder / name, FIXTURE, changes)


class PrivatePair(unittest.TestCase):
    def test_independent_schedule(self):
        from scripts.openbind.profiling import hopper_scorecard as card

        # Use only in-memory copies of the first pair to test the report format.
        data = card.read(card.ROOT / "group-index-batch-768-pair.json")
        blocks = card.read(card.ROOT / "group-index-batch-768-pair-blocks.json")
        jobs = (9910, 9911)
        data.update(
            train_seed=43,
            parent_job=9662,
            audit384_job=9634,
            audit_job=9635,
            dispatch_reference=9310,
            reference_job=jobs[0],
        )
        blocks.update(jobs=list(jobs), train_seed=43, parent_job=9662)
        for i, k in enumerate(("control", "indexed")):
            data[k].update(
                job=jobs[i],
                first_index_calls=24 * i,
                first_batch_checks=12 * i,
                first_index_groups=12,
                first_index_completed=1,
                first_index_splits=24,
                timed_valid_tokens=820614,
                valid_tokens_per_second=820614 / data[k]["timed_seconds"],
            )
        paired_blocks.verify(blocks, data)
        trial.validate(data, jobs, seed43=True)
        with self.assertRaises(ValueError):
            trial.validate(data, jobs)
        for section, values in (
            (data, dict(reference_job=9310)),
            (data, dict(smoke_job=9712)),
            (data, dict(audit_job=9634)),
            (data["control"], dict(first_index_calls=8)),
            (data["control"], dict(first_index_completed=True)),
            (data["control"], dict(first_index_splits=0)),
            (data["indexed"], dict(first_index_calls=8, first_batch_checks=4)),
            (data["indexed"], dict(first_index_groups=12.0)),
            (data["indexed"], dict(first_index_completed=2)),
            (data["indexed"], dict(first_index_splits=22)),
            (data["indexed"], dict(first_batch_checks=0)),
            (data["indexed"], dict(first_clip_calls=1)),
            (data["indexed"], dict(timed_valid_tokens=810930)),
        ):
            with self.subTest(values=values), patch.dict(section, values):
                with self.assertRaises(ValueError):
                    trial.validate(data, jobs, seed43=True)
                with self.assertRaises(ValueError):
                    paired_blocks.verify(blocks, data)

    def test_export(self):
        # Adapt a copy of the historical metadata to exercise all the new guards.
        path = (
            rerun.ROOT
            / "docs/research/profiling/hopper-20261225/group-index-768-pair.json"
        )
        data = json.loads(path.read_bytes())
        jobs = (9900, 9901)
        data.update(smoke_job=9721)
        for i, k in enumerate(("control", "indexed")):
            data[k].update(job=jobs[i], first_batch_checks=4 * i)
        self.assertEqual(trial.validate(data, jobs), data)
        for section, values in (
            (data, dict(smoke_job=9452)),
            (data, dict(reference_job=9721)),
            (data["control"], dict(first_batch_checks=1)),
            (data["indexed"], dict(first_index_calls=0)),
            (data["indexed"], dict(first_batch_checks=4.0)),
            (data["comparison"], dict(compiled_calls_per_run=0)),
            (data["comparison"], dict(matched_replay_ranks=7)),
            (data["indexed"]["receiver"]["timed"], dict(deliveries=1439)),
        ):
            with (
                self.subTest(values=values),
                patch.dict(section, values),
                self.assertRaises(ValueError),
            ):
                trial.validate(data, jobs)
        for other in (jobs[::-1], (9723, 9901), (9900, 9901.0)):
            with self.assertRaises(ValueError):
                trial.validate(data, other)

    def test_disposable_rehearsal(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = trial.stage(Path(tmp).resolve() / "rehearsal")
            trial.launch(folder, "worker-6")
            fixture(folder)
            code = """
import sys
import scripts.openbind.profiling as package
package.__path__.append(sys.argv.pop())
import unittest
module = 'scripts.openbind.profiling.test_stack_index_pair'
unittest.main(module=None, argv=['test', module])
"""
            p = subprocess.run(
                [sys.executable, "-BS", "-c", code, str(rerun.HERE)],
                cwd=folder.parents[2],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("Ran 7 tests", p.stderr)
