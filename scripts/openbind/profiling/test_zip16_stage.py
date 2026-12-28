"""Rehearse two 16-rank jobs using a synthetic CPU receipt in temporary trees."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun, zip_compare
from scripts.openbind.profiling import zip16_stage as z
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip16_compare import JOBS, PLAN, arm
from scripts.openbind.profiling.test_zip16_proof import example


class Zip16StageTest(unittest.TestCase):
    first = False

    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        (stage / "env").mkdir()
        (stage / "pilot.sha256").write_text("test")
        parent = stage / "runs/parent-native-384-8433"
        parent.mkdir(parents=True)
        for folder in (stage / "env", parent):
            (folder / "runtime-8399.sha256").write_text("d" * 64)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        root = cls.root = stage / "profiling/repeat-private1"
        root.mkdir(parents=True)
        # Pin only this temporary fixture and the two temporary staged modules.
        file = stage / z.PROOF
        file.parent.mkdir(parents=True)
        write(file, dict(example(), job=z.JOB, manifest_sha256=z.MANIFEST))
        digest = rerun.sha(file)
        cls.enterClassContext(patch.object(z, "CPU_SHA", digest))
        proof = z.proof

        def copyfile(src, dst):
            if src == rerun.HERE / "zip16_stage.py":
                dst.write_text(
                    re.sub(
                        "^CPU_SHA = .*",
                        f"CPU_SHA = {digest!r}",
                        src.read_text(),
                        flags=re.MULTILINE,
                    )
                )
            else:
                shutil.copyfile(file if src == rerun.ROOT / z.PROOF else src, dst)

        with (
            patch.object(rerun, "copyfile", copyfile),
            patch.object(z, "proof", lambda p: proof(stage if p == rerun.ROOT else p)),
        ):
            cls.plan = (
                rerun.prepare(
                    root,
                    "S01",
                    rerun.BASE,
                    1,
                    zip_wide_12=True,
                    zip16_pair=True,
                    turbo_runtime=8399,
                )
                | PLAN
            )
        if cls.first:
            z.decoder_first(root, cls.plan)
        write(root / "plan.json", cls.plan)
        cls.jobs = JOBS[::-1] if cls.first else JOBS
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "".join(
                f"{side} {key} {job}\n"
                for (side, key, _), job in zip(cls.plan["jobs"], JOBS, strict=True)
            )
        )
        cls.arms = [
            arm(root, s, j, t)
            for s, j, t in zip(zip_compare.SIDES, cls.jobs, (5, 4), strict=True)
        ]

    def test_plan_gates(self):
        self.assertEqual(z.stage(self.root, self.plan)["matched_batches"], 3200)
        with self.assertRaises(ValueError):
            zip_compare.validate_plan(self.plan)
        with self.assertRaises(ValueError):
            z.decoder_first(self.root, self.plan)
        for change in (
            dict(parent_job=8051),
            dict(audit_job=8432),
            dict(nodes=1),
            dict(zip16_pair=1),
            dict(train_seed=43),
            dict(receiver_pair_384=True),
            dict(zip16_receive=True),
            dict(decoder_first=1),
            dict(decoder_first=False),
            dict(zip_parity_sha256=zip_compare.WIDE_SHA),
            dict(jobs=self.plan["jobs"][::-1]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                z.validate_plan(self.plan | change)
        with (
            replaced(self.root / "baseline/src" / z.PROOF, z.MANIFEST, "0" * 64),
            self.assertRaises(ValueError),
        ):
            z.stage(self.root, self.plan)

    def test_dry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dry"
            shutil.copytree(
                self.root,
                root,
                copy_function=os.link,
                ignore=shutil.ignore_patterns(
                    "submission", "observations", "plan", "cueq-384-off.*"
                ),
            )
            subprocess.run(
                ["bash", "run_pair.sh", "dry"],
                cwd=root,
                check=True,
                stdout=subprocess.PIPE,
            )
            commands = (root / "submission/commands").read_text().splitlines()
            self.assertEqual(len(commands), 2)
            self.assertNotIn("afterok:", commands[0])
            self.assertIn("afterok:100", commands[1])
            sides = zip_compare.SIDES[::-1] if self.first else zip_compare.SIDES
            self.assertEqual(
                (root / "submission/ids").read_text(),
                f"{sides[0]} clean-1 100\n{sides[1]} clean-1 101\n",
            )
            for side, command in zip(sides, commands, strict=True):
                self.assertIn("-N2 -n16 --ntasks-per-node=8", command)
                self.assertIn("-t 00:55:00", command)
                path = compare_runs.attempt(root, side, "clean-1") / "job"
                job = path.read_text()
                subprocess.run(["bash", "-n", path], check=True)
                self.assertIn("exec python scripts/openbind/pilot_rank.py", job)
                self.assertLess(
                    job.index("python -m scripts.openbind.profiling.zip_compare"),
                    job.index('touch "$ATTEMPT/verified"'),
                )

    def test_postcheck_and_extraction(self):
        def evaluate(src, *args, script=None):
            return subprocess.run(
                [sys.executable, "-B", "-S", *map(str, args)],
                cwd=self.root,
                env=dict(os.environ, PYTHONPATH=str(src)),
                check=True,
                input=script,
                stdout=subprocess.PIPE,
            ).stdout

        for attempt, run, _ in self.arms:
            evaluate(
                attempt.parent / "src",
                "-m",
                "scripts.openbind.profiling.zip_compare",
                run,
                attempt,
                "clean-1",
            )
        result = evaluate(
            self.root / "candidate/src",
            "-",
            *self.jobs,
            script=(rerun.HERE / "zip16_compare.py").read_bytes(),
        )
        data = json.loads(result)
        self.assertEqual(data["cpu_job"], z.JOB)
        self.assertEqual("decoder_first" in data, self.first)
        if self.first:
            self.assertIs(data["decoder_first"], True)
        self.assertEqual((data["baseline"]["job"], data["candidate"]["job"]), self.jobs)
        self.assertEqual(data["matched_samples"], 3200)
        self.assertEqual(data["comparison"]["throughput_pct"], 25.0)

    def test_wrong_cli(self):
        args = [
            sys.executable,
            "-B",
            rerun.HERE / "rerun.py",
            "S01",
            "--zip16-pair",
            "--pairs",
            "1",
            "--zip-wide-12",
            "--node",
            "a,b",
            "--parent-job",
            "8433",
            "--audit-job",
            "8431",
        ]
        for flags in (
            ["--zip-norm-pair"],
            ["--decoder-first", "--zip16-receive"],
            ["--pairs", "3"],
            ["--parent-job", "8051"],
            ["--audit-job", "8432"],
            ["--per-node", "4"],
            ["--node", "a"],
            ["--node", "a,a"],
            ["--node", "a,auto"],
        ):
            with self.subTest(flags=flags):
                cmd = subprocess.run([*args, *flags], capture_output=True)
                self.assertEqual(cmd.returncode, 2, cmd.stderr)


class DecoderFirstTest(Zip16StageTest):
    first = True

    def test_guarded_order_only(self):
        plan = self.plan.copy()
        del plan["decoder_first"]
        with self.assertRaises(ValueError):
            z.validate_plan(plan)
        plan["jobs"] = plan["jobs"][::-1]
        # Even with all other digests re-used, the changed guard is required.
        with self.assertRaisesRegex(ValueError, "ZIP helper"):
            z.stage(self.root, plan)
        for side in zip_compare.SIDES:
            tools = self.root / side / "src" / z.TOOLS
            self.assertEqual(rerun.sha(tools / "zip_worker.py"), z.FIRST_WORKER)
            self.assertEqual(rerun.sha(tools / "zip_replay.py"), z.REPLAY)
            self.assertEqual(
                rerun.sha(self.root / side / "preflight/core"),
                z.graph.CORE["candidate"],
            )

    def test_staged_worker_preserves_decoder_role(self):
        for attempt, run, _ in self.arms:
            side = attempt.parent.name
            env = dict(
                PYTHONPATH=side + "/src",
                PAIR_ROOT=str(self.root),
                C=str(attempt.parent),
                ATTEMPT=str(attempt),
                RUN_KEY="clean-1",
                OF3_OBSERVE=str(self.root / "observations" / f"{side}-clean-1"),
                SLURM_PROCID="15",
                SLURM_LOCALID="7",
                SLURM_NODEID="1",
                SLURM_JOB_ID=(attempt / "id").read_text().strip(),
                SLURM_NTASKS="16",
                SLURM_JOB_NUM_NODES="2",
                OF3_NODES="2",
                OF3_PER_NODE="8",
                OF3_AUDIT_RANKS="16",
                PARENT="parent-native-384-8433",
                AUDIT_384="audit-8431",
                RUNTIME="8399",
                OF3_TRIANGLE_BACKEND="cueq",
                OF3_SHARED_GRAPH_LOOP="1",
                OF3_TRAIN_SEED="42",
                MODE="off",
                STOP="400",
            )
            subprocess.run(
                [sys.executable, "-B", "-S", "-", run / "runner.yaml", side],
                cwd=self.root,
                check=True,
                env=env,
                input=b"""
import os, sys
from pathlib import Path
from scripts.openbind.profiling import zip_worker
assert zip_worker._config(Path(sys.argv[1])) == (
    Path(os.environ["ATTEMPT"]), sys.argv[2], 15
)
""",
            )
