"""Rehearse the isolated pair and check synthetic full-continuation receipts."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import (
    compare_runs,
    paired_blocks,
    rerun,
    stack_seed_audit,
    test_zip16_proof,
    test_zip_receive,
    zip_compare,
    zip_freeze_rank,
)
from scripts.openbind.profiling import zip_seed_freeze as pair
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_freeze_rank import example


def cpu():
    data = test_zip16_proof.example()
    data.update(
        pair.INPUTS,
        job=9676,
        ranks=8,
        audited_batches_per_arm=1600,
        matched_batches=1600,
        manifest_sha256=pair.parity.MANIFEST,
    )
    for side in zip_compare.SIDES:
        arm = data[side]
        arm["elapsed_s_by_rank"] = arm["elapsed_s_by_rank"][:8]
        arm["worker_cpu_s_by_rank"] = arm["worker_cpu_s_by_rank"][:8]
        for window in data["stream"].values():
            row = window[side]
            for key in ("cpu", "elapsed"):
                times = row[key + "_s_by_rank"][:8]
                row[key + "_s_by_rank"] = times
                row["total"][key + "_ns"] = sum(round(t * 1e9) for t in times)
            # The existing eight-rank GPU fixture distributes totals evenly.
            rank = row["volume_by_rank"][0]
            row["volume_by_rank"] = [rank] * 8
            row["total"].update({k: 8 * v for k, v in rank.items()})
            row["total"]["native_ns"] = row["total"]["native_members"] * 100
    return data


class FreezeStage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root = cls.stage / "profiling/private"
        cls.root.mkdir(parents=True)
        data = cpu()
        cls.proof = cls.stage / pair.PROOF
        cls.proof.parent.mkdir(parents=True)
        write(cls.proof, data)
        cls.enterClassContext(patch.object(pair, "ROOT", cls.stage))
        cls.enterClassContext(patch.object(pair, "CPU_SHA", rerun.sha(cls.proof)))
        seed = pair.pilot()
        parent = cls.stage / "runs/parent-cueq-384-9662"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256=seed["checkpoint_sha256"]),
        )
        (cls.stage / "env").mkdir()
        (cls.stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (cls.stage / "pilot.sha256").write_text("private")
        # Generate a synthetic aggregate for the private fixture's crop hashes.
        # Leave the verified parent checkpoint and all 200 recycles unchanged.
        mock = cls.stage / "fixture"
        mock.mkdir()
        _, _ = test_zip_receive.fixture(mock, "clean-1", "95000", 12)
        report = pair.freeze.graph.read(mock / "cueq-384-off.job95000/audit.json")
        seed["audit384_sha256"] = stack_seed_audit._hash(
            report["epochs"], canonical=True
        )
        with patch.object(pair, "pilot", return_value=seed):
            cls.plan = pair.build(cls.root)
        cls.tools = cls.root / "candidate/src" / pair.TOOLS
        cls.dry = cls.stage / "rehearsal"
        shutil.copytree(cls.root, cls.dry)
        (cls.root / "submission").mkdir()
        (cls.root / "submission/ids").write_text(
            "candidate clean-1 95001\ncandidate clean-2 95002\n"
        )
        cls.attempts = []
        totals = zip_compare.counts(data["stream"])
        with patch.object(zip_compare, "proof", return_value=totals):
            for i in (1, 2):
                attempt, run, _ = test_zip_receive.arm(
                    cls.root, f"clean-{i}", 95000 + i, 6 - i
                )
                cls.attempts.append(attempt)
                cls.update_arm(attempt, run, i == 2, seed["checkpoint_sha256"])
        for rank in range(8):
            path = f"rank-{rank}/receiver.json"
            shutil.copyfile(cls.attempts[1] / path, cls.attempts[0] / path)

    @staticmethod
    def update_arm(attempt, run, trial, checkpoint):
        read = pair.freeze.graph.read
        write(
            attempt / "audit.json",
            read(attempt / "audit.json") | dict(audit="audit-9634"),
        )
        calls = read(run / "dispatch.json")
        calls.update(_cueq_triangle_attn=616, _cueq_triangle_mult=536)
        write(run / "dispatch.json", calls)
        config = run / "runner.yaml"
        digest = rerun.sha(config)
        config.write_text(
            config.read_text()
            .replace("seed: 42", "seed: 43")
            .replace("384-8051", "384-9662")
        )
        inputs = run / "inputs.sha256"
        inputs.write_text(
            inputs.read_text()
            .replace(digest, rerun.sha(config))
            .replace("384-8051", "384-9662")
            .replace("a" * 64, checkpoint)
        )
        for rank in range(8):
            folder = attempt / f"rank-{rank}"
            record = example(rank, trial)
            write(folder / "freeze-counts.json", record)
            write(
                folder / "gc-counts.json", zip_freeze_rank.validate(record, rank, trial)
            )
            path = run / f"metrics/rank-{rank:05d}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows[1:-2]:
                row["microbatches"][0]["recycles"] = int(
                    stack_seed_audit.SCHEDULE[row["step"] - 1]
                )
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        write(run / "summary.json", compare_runs.load_run(run)[0])

    def reader(self, source=None):
        return subprocess.run(
            [sys.executable, "-BS", "-", "95001", "95002"],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=(source or self.tools / "zip_receive.py").read_text(),
            capture_output=True,
            text=True,
        )

    def test_rehearsal(self):
        result = subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=self.dry, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        ledger = self.dry / "submission"
        self.assertEqual(
            (ledger / "ids").read_text().splitlines(),
            ["candidate clean-1 100", "candidate clean-2 101"],
        )
        queue = (ledger / "queue").read_text().splitlines()
        self.assertEqual(
            queue,
            [
                f"candidate clean-{k} off cueq 384 0 232 238 400 1 8 0 43 1 0"
                for k in (1, 2)
            ],
        )
        first, second = (ledger / "commands").read_text().splitlines()
        for cmd in (first, second):
            self.assertIn("-t 00:45:00", cmd)
            self.assertIn("-N1 -n8 --ntasks-per-node=8", cmd)
        self.assertNotIn("--dependency", first)
        self.assertIn("--dependency=afterok:100", second)
        self.assertEqual(
            self.plan["gc_counts_sha256"], pair.freeze.PINS[pair.freeze.ENTRY]
        )
        self.assertEqual(
            self.plan["freeze_rank_sha256"], pair.freeze.PINS[pair.freeze.HELPER]
        )
        self.assertEqual(zip_compare.WIDE_JOB, 9330)

    def test_proof_required(self):
        with patch.object(pair, "CPU_SHA", None), self.assertRaises(ValueError):
            pair.proof()
        with replaced(self.proof, '"job": 9676', '"job": 9330'):
            with self.assertRaises(ValueError):
                pair.proof()
            with (
                patch.object(pair, "CPU_SHA", rerun.sha(self.proof)),
                self.assertRaises(ValueError),
            ):
                pair.proof()
        with self.assertRaises(ValueError):
            pair.build(self.root)

    def test_read(self):
        result = self.reader()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(
            (
                report["cpu_job"],
                report["audit_job"],
                report["parent_job"],
                report["train_seed"],
            ),
            (9676, 9634, 9662, 43),
        )
        self.assertEqual(report["comparison"]["matched_samples"], 1600)
        for key in ("control", "scheduled"):
            self.assertEqual(report[key]["gen2"]["explicit"], 128)
            self.assertEqual(report[key]["receiver"]["timed"]["deliveries"], 1440)
        blocks = self.reader(Path(paired_blocks.__file__))
        self.assertEqual(blocks.returncode, 0, blocks.stderr)
        paired_blocks.verify(json.loads(blocks.stdout), report)

    def test_postcheck_rejects(self):
        attempt = self.attempts[1]
        run = Path((attempt / "run").read_text().strip())
        for path, before, after in (
            (self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'),
            (attempt / "audit.json", "audit-9634", "audit-8047"),
            (attempt / "audit.json", '"epochs": [{}', '"epochs": [{"extra": 1}'),
            (
                attempt / "rank-3/freeze-counts.json",
                '"freeze": true',
                '"freeze": false',
            ),
            (
                run / "dispatch.json",
                '"_cueq_triangle_attn": 616',
                '"_cueq_triangle_attn": 376',
            ),
            (
                self.tools / "queue_thread.py",
                "sampler.seed == 43",
                "sampler.seed == 42",
            ),
        ):
            with self.subTest(path=path), replaced(path, before, after):
                result = self.reader()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
        # Pooled traffic still matches. Rank-local counts must disagree.
        a = attempt / "zip-stream/candidate-0-44.json"
        b = attempt / "zip-stream/candidate-1-44.json"
        key = '"native_members": '
        with replaced(a, key + "88", key + "87"), replaced(b, key + "88", key + "89"):
            result = subprocess.run(
                [
                    sys.executable,
                    "-BS",
                    "-c",
                    "import sys\nfrom pathlib import Path\n"
                    "from scripts.openbind.profiling import zip_receive as r\n"
                    "r.check_attempt(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])",
                    run,
                    attempt,
                    "clean-2",
                ],
                cwd=self.root,
                env=dict(os.environ, PYTHONPATH="candidate/src"),
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"ZIP rank volumes differ", result.stderr)
