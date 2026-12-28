"""Rehearse the fused-first 16-GPU pair with synthetic archives and local stubs."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import adds16_launch, adds16_smoke, rerun, test_stack16
from scripts.openbind.profiling import adds16_pair as pair
from scripts.openbind.profiling import adds16_pair_launch as run
from scripts.openbind.profiling.test_adds16_proof import rows
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_seed_smoke import stub_transport
from scripts.openbind.profiling.test_stack16_delivery import ArchiveJob

HOSTS = ["worker-0", "worker-1"]
ORDER = ("candidate-scale-fused", "candidate-scale-original")


class SmokeJob(int):
    def __format__(self, spec):
        return pair.SMOKE.split("-")[-1] if spec == "08d" else super().__format__(spec)


def prefix(stage):
    """Reproduce the pinned 9953 plan and supply five synthetic proofs per rank."""

    def adapt(path, value):
        if path.name == "plan.json":
            adds16_smoke.adapt(path.parent, value)
        else:
            write(path, value)

    # Use the private launcher sources to reproduce the original helper manifest.
    with tempfile.TemporaryDirectory() as tmp:
        tools = adds16_launch.stage(Path(tmp).resolve() / "prefix")
        with (
            patch.object(rerun, "HERE", tools),
            patch.object(rerun, "ROOT", tools.parents[2]),
            patch.object(test_stack16, "write", adapt),
        ):
            root, attempt, archive = test_stack16.campaign_fixture(
                stage, SmokeJob(9953)
            )
    if root != stage / pair.SMOKE or rerun.sha(root / "plan.json") != pair.PLAN:
        raise AssertionError("Unexpected synthetic additions campaign")
    for rank in range(16):
        write(attempt / f"rank-{rank}/adds-checks.json", rows(rank))
    return root, attempt, archive


class Launch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.folder = run.stage(cls.tmp / "private")
        stage = cls.tmp / "sim"
        test_stack16.stage_fixture(stage)
        _, _, prior = test_stack16.campaign_fixture(stage, ArchiveJob(9367))
        test_stack16.campaign_fixture(stage, ArchiveJob(9368), prior)
        _, cls.smoke, _ = prefix(stage)
        cls.env = stub_transport(cls.tmp, stage)
        (cls.tmp / "bin/sbatch").write_text(
            '#!/bin/bash\nset -eu\necho "$@" >> "$CALLS"\n'
            'if [[ -n "${REJECT:-}" ]]; then echo "stub rejection" >&2; exit 1; fi\n'
            'echo "$((9959+$(wc -l < "$CALLS")))"\n'
        )

    def setUp(self):
        self.calls = self.tmp / self.id()

    def invoke(self, *options, cli=False, **env):
        command = (
            [sys.executable, "-BS", "-m", run.__name__, *HOSTS]
            if cli
            else run.command(self.folder, HOSTS)
        )
        return subprocess.run(
            [*command, *options],
            cwd=rerun.ROOT if cli else self.folder.parents[2],
            env=dict(self.env, CALLS=str(self.calls), **env),
            capture_output=True,
            text=True,
            timeout=90,
        )

    def test_workers(self):
        for hosts in (
            HOSTS[:1],
            HOSTS * 2,
            [HOSTS[0]] * 2,
            ["auto", HOSTS[1]],
            ["worker-11", HOSTS[0]],
        ):
            with self.subTest(hosts=hosts), self.assertRaises(ValueError):
                run.command(self.folder, hosts)

    def test_dry_cli(self):
        result = self.invoke(cli=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.calls.exists())
        plan, end = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(
            [s for s in result.stdout[end:].splitlines() if s.startswith("candidate ")],
            [f"candidate {key} {i}" for i, key in enumerate(ORDER, 100)],
        )
        run.verify(plan)
        self.assertIs(plan["trial_first"], True)
        self.assertEqual(plan["jobs"], [["candidate", key, "off"] for key in ORDER])
        self.assertEqual(plan["additions_smoke_reference"], pair.SMOKE)
        self.assertEqual(plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL])
        self.assertEqual(plan["stop"], 400)
        self.assertNotIn("receiver_loop", plan)
        for changes in (
            dict(jobs=plan["jobs"][::-1]),
            dict(trial_first=False),
            dict(launcher_sha256="0" * 64),
            dict(manifests=plan["manifests"] | {"candidate/helpers": "0" * 64}),
        ):
            with self.subTest(keys=list(changes)), self.assertRaises(ValueError):
                run.verify(plan | changes)
        # Even a valid plan must stop if the rehearsal scheduled the wrong role.
        drift = result.stdout.replace(
            "candidate-scale-fused 100", "candidate-scale-original 100"
        )
        with (
            patch.object(subprocess, "check_output", return_value=drift),
            patch.object(subprocess, "run") as submit,
        ):
            with self.assertRaises(ValueError):
                run.launch(self.folder, HOSTS, "submit")
            submit.assert_not_called()

    def test_placement_and_proof(self):
        for env in (dict(BUSY=HOSTS[1]), dict(PENDING=HOSTS[0])):
            with self.subTest(env=env):
                result = self.invoke("--submit", **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Placement unavailable", result.stderr)
        proof = self.smoke / "rank-15/adds-checks.json"
        with replaced(proof, '"step": 205', '"step": 206'):
            self.assertNotEqual(self.invoke("--submit").returncode, 0)
        self.assertFalse(self.calls.exists())

    def test_scheduler_rejection(self):
        result = self.invoke("--submit", REJECT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("stub rejection", result.stderr)
        (line,) = self.calls.read_text().splitlines()
        ledger = Path(line.split()[-6]).parents[2] / "submission/ids"
        self.assertFalse(ledger.exists() and ledger.read_text().strip())

    def test_submit(self):
        check = self.invoke("--check")
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertFalse(self.calls.exists())
        result = self.invoke("--submit", cli=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        run.verify(plan)
        lines = self.calls.read_text().splitlines()
        root = Path(lines[0].split()[-6]).parents[2]
        self.assertEqual(json.loads((root / "plan.json").read_text()), plan)
        self.assertEqual(
            (root / "submission/ids").read_text().splitlines(),
            [f"candidate {key} {i}" for i, key in enumerate(ORDER, 9960)],
        )
        for i, (line, key) in enumerate(zip(lines, ORDER, strict=True)):
            for flag in (
                "-t 01:15:00",
                "-N2 -n16 --ntasks-per-node=8",
                "--gres=gpu:nvidia_h100_80gb_hbm3:8",
                "-w worker-0,worker-1",
                "prof-turbo-768-off",
                "compare turbo 768 parent-native-384-8433 high",
            ):
                self.assertIn(flag, line)
            self.assertEqual("--dependency=afterok:9960" in line, bool(i))
            self.assertEqual("--kill-on-invalid-dep=yes" in line, bool(i))
            job = Path(line.split()[-6])
            self.assertEqual(
                job.parent, pair.compare_runs.attempt(root, "candidate", key)
            )
            script = job.read_text()
            self.assertEqual(script.count(f"exec python {pair.TOOLS}/{pair.ENTRY}"), 1)
            self.assertEqual(
                script.count("python -m scripts.openbind.profiling.adds16_pair "), 1
            )
            self.assertNotIn("stack16_delivery_rank.py", script)
            self.assertNotIn("stack16_optimizer_rank.py", script)
            subprocess.run(["bash", "-n", job], check=True)
            pair.check_files(job.parent / "tools")
