"""Simulate two complete receiver runs in the generated timing checkout."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import paired_blocks, rerun
from scripts.openbind.profiling import tpf_slot_pair as pair
from scripts.openbind.profiling import tpf_slot_pair_prepare as prep
from scripts.openbind.profiling.hopper_flops import SCHEDULES
from scripts.openbind.profiling.test_graph_depth import write
from scripts.openbind.profiling.test_queue_thread import example as deliveries
from scripts.openbind.profiling.test_receiver_pair_reader import make_arm
from scripts.openbind.profiling.test_residual_pair import stamp
from scripts.openbind.profiling.test_stack_placement_reader import campaign
from scripts.openbind.profiling.test_tpf_slot_pair_rank import Snapshot, example

JOBS = (9700, 9701)
BUILD = """
from pathlib import Path
import sys
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.stack_adds_pair_prepare import adapt_head
p=Path(sys.argv[1])
plan=rerun.prepare(p,"suite",rerun.BASE,1,candidate="turbo",crop=768,
    candidate_name="stack-compile",experiment="stack-compile",turbo_runtime=8399,
    shared_prefetch=8,receiver_pair=True)
plan.update(nodes=1,per_node=8,train_seed=42)
adapt_head(p,plan)
"""
EXTRACT = """
from pathlib import Path
from unittest.mock import patch
from scripts.openbind.profiling import tpf_slot_pair as pair
import json
with patch.object(pair,'diagnostics') as check:
 data=pair.extract(Path.cwd(),9700,9701)
 check.assert_called_once_with(Path.cwd().parents[1])
 print(json.dumps(data,allow_nan=False))
"""


def arm(root, ref, key, job, seconds):
    folder, run, _ = make_arm(root, ref, key, job, seconds)
    (folder / "job").write_text(
        f"exec python scripts/openbind/profiling/{pair.ENTRY}\n"
    )
    (folder / "tools").mkdir()
    shutil.copyfile(rerun.HERE / pair.ENTRY, folder / "tools" / pair.ENTRY)
    replay = run / "replay/epoch-00002"
    replay.mkdir(parents=True)
    for rank in range(8):
        out = folder / f"rank-{rank}"
        write(
            out / "receiver.json",
            dict(
                rank=rank,
                resources=pair.graph.read(out / "resource-check.json"),
                deliveries=deliveries(200),
            ),
        )
        if key == pair.KEYS[1]:
            write(
                out / "slot-counts.json", example(rank, list(map(int, SCHEDULES[42])))
            )
        (replay / f"rank-{rank:05d}.pt").write_text(f"state-{rank}")
    return folder, run


class PairTest(Snapshot):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        ref = campaign((stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
        stamp(ref[1])
        cls.folder = prep.stage(stage / "checkout")
        root = cls.root = stage / "profiling/private"
        root.mkdir()
        subprocess.run(
            [sys.executable, "-BS", "-c", BUILD, str(root)],
            cwd=stage / "checkout",
            check=True,
        )
        cls.plan = pair.graph.read(root / "plan.json")
        (root / "candidate/plan").mkdir()
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "".join(
                f"candidate {key} {job}\n"
                for key, job in zip(pair.KEYS, JOBS, strict=True)
            )
        )
        cls.arms = [
            arm(root, ref, key, job, s)
            for key, job, s in zip(pair.KEYS, JOBS, (5, 4), strict=True)
        ]

    def extract(self):
        result = subprocess.run(
            [sys.executable, "-BS", "-c", EXTRACT],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_complete_different_roles(self):
        data = self.extract()
        self.assertEqual(data["comparison"]["speedup"], 1.25)
        self.assertEqual(data["comparison"]["matched_replay_ranks"], 8)
        self.assertEqual(data["original"]["coverage"]["restored"], 0)
        self.assertEqual(data["restore"]["coverage"]["restored"], 96000)
        self.assertEqual(data["restore"]["coverage"]["copy_count"], 288000)
        self.assertEqual(data["restore"]["coverage"]["memory_samples"], 4800)
        paired_blocks._delivery_coverage(data, paired_blocks.SLOT)
        data["restore"]["coverage"]["restored"] -= 1
        with self.assertRaises(ValueError):
            paired_blocks._delivery_coverage(data, paired_blocks.SLOT)

    def test_provenance(self):
        pair.stage(self.root, self.plan)
        for change in (
            dict(receiver_loop=True),
            dict(jobs=self.plan["jobs"][::-1]),
            dict(slot_diagnostics=[9668, 9665]),
            dict(slot_files={}),
            dict(case="stack-head-pair"),
            dict(slot_rank_sha256="0" * 64),
        ):
            with self.assertRaises(ValueError):
                pair.validate_plan(self.plan | change)
        with self.assertRaises((ValueError, FileNotFoundError)):
            pair.preflight(self.root, self.stage)

    def test_ordered_draws_and_hooks(self):
        control, trial = (x[0] for x in self.arms)
        self.assertIsNone(pair.coverage(control, "original"))
        for folder, mode in (
            (trial, "original"),
            (control, "restore"),
            (control, "direct"),
        ):
            with self.assertRaises(ValueError):
                pair.coverage(folder, mode)
        draws = {
            s: [dict(recycles=int(n)) for _ in range(8)]
            for s, n in enumerate(SCHEDULES[42], 201)
        }
        self.assertEqual(pair.coverage(trial, "restore", draws)["rank_updates"], 1600)
        draws[400][7]["recycles"] ^= 1
        with self.assertRaises(ValueError):
            pair.coverage(trial, "restore", draws)
        del draws[399]
        with self.assertRaises(ValueError):
            pair.coverage(control, "original", draws)

    def test_no_remote_operation_without_verified_window(self):
        for mode in ("check", "submit"):
            with (
                patch.object(prep, "prior", side_effect=ValueError),
                patch.object(subprocess, "run") as call,
            ):
                with self.assertRaises(ValueError):
                    prep.launch(self.folder, "worker-2", mode)
                call.assert_not_called()

    def test_rehearsal_only(self):
        cmd = [
            sys.executable,
            "-BS",
            str(self.folder / "rerun.py"),
            "--tpf-slot-pair",
            "--pairs",
            "1",
            "--experiment",
            "stack-compile",
            "--candidate-backend",
            "turbo",
            "--shared-prefetch",
            "8",
            "--turbo-runtime",
            "8399",
            "--crop",
            "768",
            "--node",
            "worker-3",
        ]
        p = subprocess.run(
            cmd, cwd=self.folder.parents[2], text=True, capture_output=True
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        for key, job in zip(pair.KEYS, (100, 101), strict=True):
            self.assertIn(f"candidate {key} {job}", p.stdout)
        self.assertIn("No upload or job submission", p.stdout)
