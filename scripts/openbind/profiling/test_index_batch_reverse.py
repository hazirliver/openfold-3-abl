"""Exercise the trial-first indexing queue with a private seed-42 fixture."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_batch_reverse as reverse
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_index_batch_pair as original
from scripts.openbind.profiling.snapshot_edits import replace

JOBS = (9901, 9900)
FIXTURE = "69e7c02b965b48abab3116a9fb50a554af5a0d066de1e5995a0fc6f9589a7b82"


def fixture(folder):
    original.fixture(folder)
    replace(
        folder / "test_stack_index_pair.py",
        FIXTURE,
        [
            ("JOBS = (9900, 9901)", "JOBS = (9901, 9900)", 1),
            (
                r"baseline candidate-control 9900\ncandidate candidate-index 9901\n",
                r"candidate candidate-index 9900\nbaseline candidate-control 9901\n",
                1,
            ),
            (
                """'"job": "9901"', '"job": "9900"'""",
                """'"job": "9900"', '"job": "9901"'""",
                1,
            ),
        ],
    )


# Import the disposable reader and fixture first. Only missing test helpers
# are resolved in the checkout, as in the original pair rehearsal.
STAGED = """
import sys
import unittest
from pathlib import Path
import scripts.openbind.profiling as package
package.__path__.append(sys.argv.pop())
from scripts.openbind.profiling import test_stack_index_pair as fixture

pair, jobs = fixture.pair, fixture.JOBS
tools = Path.cwd() / "scripts/openbind/profiling"
for module in (fixture, pair, fixture.worker):
    assert Path(module.__file__).resolve().parent == tools

class Reversed(fixture.StackIndexPairTest):
    def test_pending_order(self):
        control, indexed = self.control[0], self.indexed[0]
        # The first postcheck must succeed while both verified flags are absent.
        for folder in (control, indexed):
            flag = folder / "verified"
            flag.unlink()
            self.addCleanup(flag.touch)
        pair.postcheck(self.indexed[1], indexed, pair.KEYS[1])
        with self.assertRaises(ValueError):
            pair.postcheck(self.control[1], control, pair.KEYS[0])
        with self.assertRaises(ValueError):
            pair.extract(self.root, *jobs)
        with fixture.replaced(
            self.indexed[1] / "dispatch.json", '"_checked_index_batch": 4',
            '"_checked_index_batch": 3'
        ), self.assertRaises(ValueError):
            pair.postcheck(self.indexed[1], indexed, pair.KEYS[1])
        (indexed / "verified").touch()
        pair.postcheck(self.control[1], control, pair.KEYS[0])

    def test_ledger_and_logical_order(self):
        commands = (self.root / "submission/commands").read_text().splitlines()
        self.assertEqual(len(commands), 2)
        self.assertNotIn("--dependency", commands[0])
        self.assertIn("--dependency=afterok:100", commands[1])
        self.assertIn("--kill-on-invalid-dep=yes", commands[1])
        result = pair.extract(self.root, *jobs)
        self.assertEqual((result["control"]["job"], result["indexed"]["job"]), jobs)
        ledger = self.root / "submission/ids"
        correct = ledger.read_text()
        with fixture.replaced(
            ledger, correct, "".join(correct.splitlines(keepends=True)[::-1])
        ), self.assertRaises(ValueError):
            pair.extract(self.root, *jobs)

unittest.main(argv=["test", "Reversed"], verbosity=2)
"""


class Reverse(unittest.TestCase):
    def test_disposable_pair(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = reverse.stage(Path(temp).resolve() / "rehearsal")
            cmd, dry = reverse.launch(folder, "worker-6")
            self.assertNotIn("--submit", cmd)
            self.assertNotIn("--check", cmd)
            plan, _ = json.JSONDecoder().raw_decode(dry)
            self.assertEqual(plan["train_seed"], 42)
            self.assertEqual(
                plan["jobs"],
                [
                    ["candidate", "candidate-index", "off"],
                    ["baseline", "candidate-control", "off"],
                ],
            )
            self.assertLess(
                dry.index("candidate candidate-index 100"),
                dry.index("baseline candidate-control 101"),
            )
            fixture(folder)
            result = subprocess.run(
                [sys.executable, "-BS", "-c", STAGED, str(rerun.HERE)],
                cwd=folder.parents[2],
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Ran 9 tests", result.stderr)

    def test_exports(self):
        data = card.read(card.ROOT / "group-index-batch-768-pair.json")
        control, indexed = data["control"], data["indexed"]
        control["job"], indexed["job"] = JOBS
        self.assertEqual(reverse.validate(data, JOBS), data)
        with self.assertRaises(ValueError):
            original.trial.validate(data, JOBS)
        for wrong in (JOBS[::-1], (9900, 9900), (9901, 9872), (9901.0, 9900)):
            with (
                self.subTest(jobs=wrong),
                patch.dict(control, job=wrong[0]),
                patch.dict(indexed, job=wrong[1]),
                self.assertRaises(ValueError),
            ):
                reverse.validate(data, wrong)
        for section, values in (
            (data, dict(reference_job=JOBS[0])),
            (data, dict(smoke_job=9452)),
            (data, dict(train_seed=43)),
            (control, dict(job=JOBS[1])),
            (control, dict(first_index_calls=False)),
            (control, dict(first_batch_checks=1)),
            (indexed, dict(job=JOBS[0])),
            (indexed, dict(first_index_calls=24, first_batch_checks=12)),
            (indexed, dict(first_batch_checks=4.0)),
            (indexed, dict(timed_valid_tokens=820614)),
            (indexed["checkpoint"], dict(step=399)),
            (indexed["receiver"]["timed"], dict(deliveries=1439)),
            (data["comparison"], dict(compiled_calls_per_run=51199)),
            (data["comparison"], dict(matched_replay_ranks=7)),
        ):
            with (
                self.subTest(change=values),
                patch.dict(section, values),
                self.assertRaises(ValueError),
            ):
                reverse.validate(data, JOBS)
