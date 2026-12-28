"""Keep passive collection observations separate from clean receiver runs."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun, zip_receive
from scripts.openbind.profiling.test_graph_depth import replaced, write


def receipt(rank):
    steps = [
        dict(step=i + 201, sync_in=4 * i + 2, sync_out=4 * i + 3, end=4 * i + 4)
        for i in range(200)
    ]
    return dict(
        rank=rank,
        enabled=True,
        changed=False,
        thresholds=[700, 10, 10],
        start=1,
        steps=steps,
        gc=dict(
            rank=rank,
            first=201,
            last=400,
            start=0,
            end=800,
            capacity=65536,
            count=0,
            events=[],
            boundaries=[s["end"] for s in steps],
        ),
    )


class TestGCRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.plan = rerun.prepare(
            cls.root,
            "S01",
            rerun.BASE,
            1,
            turbo_runtime=8399,
            zip_wide_12=True,
            zip_receiver_pair=True,
            zip_gc_observe=True,
        )
        cls.plan.update(nodes=1, per_node=8, train_seed=42)
        write(cls.root / "plan.json", cls.plan)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"],
            cwd=cls.root,
            capture_output=True,
            check=True,
        )

    def test_diagnostic_only(self):
        args = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "S01",
            "--pairs",
            "1",
            "--zip-wide-12",
            "--zip-gc-observe",
            "--node",
            "worker-9",
        ]
        for extra in (
            [],
            ["--zip-index-pair"],
            ["--zip-receiver-pair", "--receiver-first"],
        ):
            self.assertEqual(
                subprocess.run(args + extra, capture_output=True).returncode, 2
            )
        result = subprocess.run(
            args + ["--zip-receiver-pair"], capture_output=True, check=True, text=True
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        zip_receive.validate_plan(plan)
        self.assertEqual(plan["jobs"], zip_receive.JOBS)
        self.assertEqual(plan["gc_rank_sha256"], rerun.ZIP_GC_RANK_SHA256)
        self.assertEqual(plan["trainer_gc_sha256"], rerun.TRAINER_GC_SHA256)
        for field in ("gc_rank_sha256", "trainer_gc_sha256"):
            for v in ("0" * 64, None):
                with self.assertRaises(ValueError):
                    zip_receive.validate_plan(plan | {field: v})

    def test_entry_and_hashes(self):
        # Only the staged source has the 384-token receiver overlay.
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-S",
                "-c",
                "import sys\nfrom pathlib import Path\n"
                "sys.path.insert(0,'candidate/src')\n"
                "from scripts.openbind.profiling import zip_receive; "
                "zip_receive._stage(Path.cwd())",
            ],
            cwd=self.root,
            check=True,
            capture_output=True,
        )
        commands = (self.root / "submission/commands").read_text().splitlines()
        self.assertEqual(len(commands), 2)
        self.assertIn("--dependency=afterok:100", commands[1])
        for command, key in zip(commands, zip_receive.KEYS, strict=True):
            self.assertIn("-t 00:45:00", command)
            folder = Path((self.root / "candidate/plan" / key).read_text().strip())
            job = (folder / "job").read_text()
            self.assertEqual(
                job.count("exec python scripts/openbind/profiling/zip_gc_rank.py"), 1
            )
            self.assertIn("python -m scripts.openbind.profiling.zip_receive ", job)
        tools = self.root / "candidate/src/scripts/openbind/profiling"
        for filename in ("trainer_gc.py", "zip_gc_rank.py"):
            with (
                replaced(tools / filename, '"""', '"""changed '),
                self.assertRaises(ValueError),
            ):
                zip_receive.check_gc_files(tools, self.plan)
        with self.assertRaises(ValueError):
            zip_receive.check_gc_files(tools, {})

    def test_all_ranks_and_unchanged_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(8):
                path = root / f"rank-{rank}/trainer-gc.json"
                path.parent.mkdir()
                write(path, receipt(rank))
            zip_receive.check_gc_observations(root, self.plan)
            with self.assertRaises(ValueError):
                zip_receive.check_gc_observations(root, {})
            for change in (
                dict(enabled=False),
                dict(changed=True),
                dict(thresholds=[700, 10, 11]),
                dict(rank=0),
            ):
                write(path, receipt(7) | change)
                with self.assertRaises(ValueError):
                    zip_receive.check_gc_observations(root, self.plan)
            path.unlink()
            with self.assertRaises(ValueError):
                zip_receive.check_gc_observations(root, self.plan)
