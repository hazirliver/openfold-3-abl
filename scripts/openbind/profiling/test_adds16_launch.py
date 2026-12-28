"""Rehearse the two-node addition prefix with CPU fixtures and local stubs."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import adds16_launch as run
from scripts.openbind.profiling import adds16_smoke as smoke
from scripts.openbind.profiling import rerun, test_stack16_launch
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_index16_seed_smoke import stub_transport
from scripts.openbind.profiling.test_stack16 import campaign_fixture, stage_fixture
from scripts.openbind.profiling.test_stack16_delivery import ArchiveJob

HOSTS = ["worker-1", "worker-6"]


class Launch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.folder = run.stage(cls.tmp / "private")
        stage = cls.stage = cls.tmp / "sim"
        stage_fixture(stage)
        _, cls.prefix, prior = campaign_fixture(stage, ArchiveJob(9367))
        campaign_fixture(stage, ArchiveJob(9368), prior)
        cls.env = stub_transport(cls.tmp, stage)
        # Keep the transport local and use the target placement in the idle list.
        nodes = cls.tmp / "bin/sinfo"
        nodes.write_text(nodes.read_text().replace("worker-0", HOSTS[1]))
        (cls.tmp / "bin/sbatch").write_text(
            '#!/bin/bash\nset -eu\necho "$@" >> "$CALLS"\n'
            'if [[ -n "${REJECT:-}" ]]; then echo "stub rejection" >&2; exit 1; fi\n'
            "echo 9960\n"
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
            text=True,
            capture_output=True,
            timeout=90,
        )

    def test_workers(self):
        args = run.command(self.folder, list(reversed(HOSTS)))
        self.assertEqual(args[args.index("--node") + 1], "worker-6,worker-1")
        self.assertIn("--stack-16", args)
        self.assertIn("--candidate-smoke", args)
        self.assertNotIn("--submit", args)
        with patch.object(subprocess, "run") as invoke:
            for hosts in (
                [],
                HOSTS[:1],
                HOSTS + ["worker-2"],
                [HOSTS[0]] * 2,
                ["auto", HOSTS[0]],
                ["worker-11", HOSTS[0]],
                ["worker-1,worker-2", HOSTS[1]],
            ):
                with self.subTest(hosts=hosts), self.assertRaises(ValueError):
                    run.command(self.folder, hosts)
            with self.assertRaises(ValueError):
                run.launch(self.folder, HOSTS, "scale")
            invoke.assert_not_called()

    def test_dry_cli(self):
        result = self.invoke(cli=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.calls.exists())
        plan, end = json.JSONDecoder().raw_decode(result.stdout)
        self.assertIn("candidate candidate-smoke 100", result.stdout[end:])
        self.assertIn("Local rehearsal only", result.stdout[end:])
        run.verify(plan)
        self.assertIsNone(smoke.validate_plan(plan))
        rerun.validate_stack16(smoke.normalized(plan))
        self.assertIs(plan["stack16_adds"], True)
        self.assertEqual(plan["jobs"], [["candidate", "candidate-smoke", "markers"]])
        for key, expected in dict(
            nodes=2,
            per_node=8,
            train_seed=42,
            parent_job=8433,
            audit_job=8432,
            crop=768,
            first=203,
            last=203,
            stop=205,
            shared_prefetch=8,
            turbo_runtime=8399,
            expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL],
            adds16_proof_sha256=rerun.sha(self.folder / "adds16_proof.py"),
            launcher_sha256=run.LAUNCHER,
            patch_sha256=rerun.STACK_PLACEMENT_PATCH,
        ).items():
            self.assertEqual(plan[key], expected, key)
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        self.assertEqual(plan["manifests"]["candidate/helpers"], run.HELPERS)
        for key, (name, sha) in rerun.adds_helpers(True).items():
            field = key + "_sha256"
            self.assertEqual(plan[field], sha)
            self.assertEqual(rerun.sha(self.folder / name), sha)
            with self.subTest(helper=name), self.assertRaises(ValueError):
                smoke.validate_plan(plan | {field: "0" * 64})
        for changes in (
            dict(stack16_adds=1),
            dict(stack16_index=True),
            dict(adds16_proof_sha256="0" * 64),
            dict(train_seed=43),
            dict(stop=400),
            dict(per_node=4),
            dict(audit_job=9635),
            dict(parent_job=8051),
            dict(expected_calls=plan["expected_calls"] + [rerun.CLIP_CALL]),
            dict(launcher_sha256="0" * 64),
            dict(manifests=plan["manifests"] | {"candidate/helpers": "0" * 64}),
        ):
            with self.subTest(keys=list(changes)), self.assertRaises(ValueError):
                run.verify(plan | changes)
        # A failed dry check must stop before the transport command.
        drift = json.dumps(plan | dict(launcher_sha256="0" * 64)) + result.stdout[end:]
        with (
            patch.object(subprocess, "check_output", return_value=drift),
            patch.object(subprocess, "run") as submit,
        ):
            with self.assertRaises(ValueError):
                run.launch(self.folder, HOSTS, "submit")
            submit.assert_not_called()

    def test_source_drift(self):
        with self.assertRaises(ValueError):
            run.stage(self.folder.parents[2])
        path = self.folder / "verify_adds_control.py"
        with replaced(path, "import ", "# changed\nimport "):
            result = self.invoke()
            self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.calls.exists())

    def test_placement_and_prior(self):
        for env in (dict(BUSY=HOSTS[0]), dict(PENDING=HOSTS[1])):
            with self.subTest(env=env):
                result = self.invoke("--submit", **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Placement unavailable", result.stderr)
        marker = self.prefix / "partial-verified"
        missing = marker.rename(self.prefix / "unchecked")
        try:
            self.assertNotEqual(self.invoke("--submit").returncode, 0)
        finally:
            missing.rename(marker)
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
        (line,) = self.calls.read_text().splitlines()
        for value in (
            "-t 00:20:00",
            "-N2 -n16 --ntasks-per-node=8",
            "--gres=gpu:nvidia_h100_80gb_hbm3:8",
            "-w worker-1,worker-6",
            "prof-turbo-768-markers",
            "compare turbo 768 parent-native-384-8433 high",
        ):
            self.assertIn(value, line)
        self.assertNotIn("--dependency", line)
        job = Path(line.split()[-6])
        root = job.parents[2]
        plan = json.loads((root / "plan.json").read_bytes())
        run.verify(plan)
        self.assertEqual(rerun.sha(root / "run_pair.sh"), run.LAUNCHER)
        self.assertEqual(rerun.sha(root / "candidate/preflight/helpers"), run.HELPERS)
        rerun.adds_files(job.parent / "tools", control=True)
        self.assertEqual(
            (root / "submission/ids").read_text().splitlines(),
            ["candidate candidate-smoke 9960"],
        )
        self.assertEqual(
            (job.parent / "config").read_text().strip(),
            "turbo 768 markers 202 204 205 0",
        )
        subprocess.run(["bash", "-n", job], check=True)
        test_stack16_launch.ScaleLaunch.check_worker_prefix(self, self.stage, line)
