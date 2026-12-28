"""Offline seed-43 optimizer pair staging and rank guard checks."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import graph_depth, rerun
from scripts.openbind.profiling import stack16_seed_pair as pair
from scripts.openbind.profiling.test_graph_depth import replaced

PLAIN = "profiling/repeat-00009700/candidate/runs/compare-turbo-768-9700"
OPTIMIZER = "profiling/repeat-00009701/candidate/runs/compare-turbo-768-9701"
TOOLS = Path("scripts/openbind/profiling")
NODES = ["worker-1", "worker-10"]
ROLES = ("candidate-scale-compiled", "candidate-scale-batched")


def synthetic():
    """Only for a disposable dry run. No private CPU data required."""
    report = pair.audit._fixed(9673) | dict(
        changed_vs_42=[3200, 3199],
        minimum_height=603,
        maximum_height=16200,
        distinct_heights=3200,
        valid_tokens=3200 * 600,
        timed_valid_tokens=2880 * 600,
        audit768_sha256="a" * 64,
        ordered_draws_sha256="b" * 64,
        heights_sha256="c" * 64,
        prefix_heights_sha256="d" * 64,
    )
    report["receipt_sha256"] = pair.audit.seed._hash(report, canonical=True)
    return report


def fresh(root, folder, plain=PLAIN, optimizer=OPTIMIZER):
    """Prepare in a fresh interpreter that only sees the disposable checkout."""
    subprocess.run(
        [sys.executable, "-BS", "-", root, plain, optimizer],
        cwd=folder.parents[2],
        check=True,
        text=True,
        input="""
import sys
from pathlib import Path
from scripts.openbind.profiling import rerun, stack16_delivery_prepare as delivery
from scripts.openbind.profiling import stack16_optimizer_prepare as pair
root = Path(sys.argv[1])
plan = rerun.prepare(root, "suite", rerun.BASE, 1, crop=768, candidate="turbo",
    turbo_runtime=8399, experiment="stack-compile", candidate_name="stack-compile",
    shared_prefetch=8, stack16=True)
for key in ("pairs", "seeds", "arms"):
    del plan[key]
plan.update(case="candidate-scale", jobs=[["candidate","candidate-scale","off"]],
    backend="turbo", nodes=2, per_node=8, train_seed=43, parent_job=8529,
    audit_job=9673, stop=400, observe=1, stack16_smoke_reference=sys.argv[2])
delivery.adapt(root, plan)
pair.adapt(root, plan, sys.argv[3])
""",
    )
    return graph_depth.read(root / "plan.json")


class Pair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.receipt = base / "synthetic.json"
        cls.receipt.write_text(json.dumps(synthetic(), sort_keys=True))
        cls.tools = pair.stage(base / "checkout", PLAIN, OPTIMIZER, synthetic())
        cls.root = base / "trial"
        cls.root.mkdir()
        cls.plan = fresh(cls.root, cls.tools)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"],
            cwd=cls.root,
            check=True,
            capture_output=True,
        )

    def test_plan_and_launcher(self):
        root, plan = self.root, self.plan
        graph_depth.sources(root, plan)
        self.assertEqual(plan["changes"], rerun.STACK_LOOP_CHANGES)
        self.assertEqual(rerun.sha(root / "candidate.patch"), rerun.LOOP_SCREEN_PATCH)
        self.assertEqual(rerun.sha(root / "run_pair.sh"), pair.PAIR_OUT)
        self.assertEqual(plan["stack16_smoke_reference"], PLAIN)
        self.assertEqual(plan["optimizer_smoke_reference"], OPTIMIZER)
        self.assertNotIn("stack16_control_reference", plan)
        self.assertEqual(plan["stack16_audit_sha256"], synthetic()["receipt_sha256"])
        self.assertEqual(
            [plan[k] for k in ("parent_job", "audit_job", "train_seed", "stop")],
            [8529, 9673, 43, 400],
        )
        self.assertEqual(plan["manifests"]["baseline/core"], rerun.PHASE_CORE)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.STACK_LOOP_CORE)
        self.assertEqual(
            (root / "submission/ids").read_text().splitlines(),
            [
                "baseline candidate-scale-compiled 100",
                "candidate candidate-scale-batched 101",
            ],
        )
        commands = (root / "submission/commands").read_text().splitlines()
        self.assertEqual(len(commands), 2)
        for i, (side, key) in enumerate(
            zip(("baseline", "candidate"), ROLES, strict=True)
        ):
            attempt = Path((root / side / "plan" / key).read_text().strip())
            cmd = commands[i]
            for field in (
                str(attempt),
                "-N2 -n16 --ntasks-per-node=8",
                "-t 01:15:00",
                "gpu:nvidia_h100_80gb_hbm3:8",
            ):
                self.assertIn(field, cmd)
            self.assertEqual("afterok:100" in cmd, bool(i))
            self.assertEqual("--kill-on-invalid-dep=yes" in cmd, bool(i))
            job = (attempt / "job").read_text()
            self.assertEqual(
                job.count(
                    "exec python scripts/openbind/profiling/stack16_optimizer_rank.py"
                ),
                1,
            )
            self.assertNotIn("exec python scripts/openbind/pilot_rank.py", job)
            for name, digest in {
                "launch.sh": pair.LAUNCH_OUT,
                "queue_thread.py": pair.QUEUE,
                "stack16_delivery_rank.py": pair.DELIVERY_RANK,
                "stack16_optimizer_rank.py": pair.OPTIMIZER_RANK,
                "stack16_optimizer_smoke.py": pair.prefix.READER,
            }.items():
                self.assertEqual(rerun.sha(root / side / "src" / TOOLS / name), digest)
                self.assertEqual(rerun.sha(attempt / "tools" / name), digest)

    def test_dry_cli_and_emit(self):
        # Run exactly the local dry command, with only the receipt path changed.
        program = (
            "from scripts.openbind.profiling.stack16_seed_pair import launch\n"
            "import sys, pathlib\n"
            "launch(sys.argv[1:3], *sys.argv[3:5], receipt=pathlib.Path(sys.argv[5]))"
        )
        output = subprocess.check_output(
            [
                sys.executable,
                "-BS",
                "-c",
                program,
                *NODES,
                PLAIN,
                OPTIMIZER,
                self.receipt,
            ],
            text=True,
        )
        self.assertEqual(json.JSONDecoder().raw_decode(output)[0], self.plan)
        self.assertIn("Local rehearsal only", output)
        with redirect_stdout(io.StringIO()) as out:
            pair.launch([], PLAIN, OPTIMIZER, "emit", self.receipt)
        self.assertEqual(
            out.getvalue(), (self.tools / "stack16_optimizer.py").read_text()
        )

    def test_rank15(self):
        for i, (side, key) in enumerate(
            zip(("baseline", "candidate"), ROLES, strict=True)
        ):
            base = self.root / side
            attempt = Path((base / "plan" / key).read_text().strip())
            run = base / f"runs/compare-turbo-768-{100 + i}"
            (attempt / "run").write_text(str(run))
            env = dict(
                PAIR_ROOT=str(self.root),
                ATTEMPT=str(attempt),
                RUN_KEY=key,
                SLURM_PROCID="15",
                MODE="off",
                STOP="400",
                ARM="turbo",
                OF3_TRIANGLE_BACKEND="turbo",
                OF3_NODES="2",
                OF3_PER_NODE="8",
                OF3_TRAIN_SEED="43",
                OF3_AUDIT_RANKS="16",
                SLURM_NTASKS="16",
                SLURM_JOB_NUM_NODES="2",
                SLURM_LOCALID="7",
                SLURM_NODEID="1",
                SLURM_JOB_ID=str(100 + i),
                RUNTIME="8399",
                PARENT="parent-native-384-8529",
                TORCHINDUCTOR_COMPILE_THREADS="2",
                C=str(base),
                OF3_OBSERVE=str(self.root / "observations" / key),
            )
            cmd = [
                sys.executable,
                "-BS",
                "-c",
                "from scripts.openbind.profiling.stack16_optimizer_rank import role\n"
                "import sys, pathlib\n"
                "print(role(pathlib.Path(sys.argv[1]))[1:])",
                run / "runner.yaml",
            ]
            for edit in (
                {},
                {"OF3_TRAIN_SEED": "42"},
                {"PARENT": "parent-native-384-8433"},
                {"SLURM_LOCALID": "15"},
            ):
                with self.subTest(key=key, edit=edit):
                    result = subprocess.run(
                        cmd,
                        cwd=base / "src",
                        env=env | edit,
                        capture_output=True,
                        text=True,
                    )
                    if edit:
                        self.assertNotEqual(result.returncode, 0)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(result.stdout.strip(), str((15, bool(i))))

    def test_reject_stale_inputs_before_checkout(self):
        with patch.object(pair.prefix, "stage") as stage:
            for first, second in (
                (OPTIMIZER, PLAIN),
                (PLAIN, PLAIN),
                (PLAIN, OPTIMIZER.replace("00009701", "00009700")),
                (PLAIN.replace("768-9700", "768-9673"), OPTIMIZER),
                ("../" + PLAIN, OPTIMIZER),
            ):
                with (
                    self.subTest(first=first, second=second),
                    self.assertRaises(ValueError),
                ):
                    pair.stage(self.root, first, second, synthetic())
            for nodes in (["worker-1", "worker-1"], ["worker-2", "worker-11"], []):
                with self.assertRaises(ValueError):
                    pair.launch(nodes, PLAIN, OPTIMIZER, "check", self.receipt)
            with (
                replaced(self.receipt, '"parent_job": 8529', '"parent_job": 8433'),
                self.assertRaises(ValueError),
            ):
                pair.launch(NODES, PLAIN, OPTIMIZER, "check", self.receipt)
            stage.assert_not_called()


if __name__ == "__main__":
    unittest.main()
