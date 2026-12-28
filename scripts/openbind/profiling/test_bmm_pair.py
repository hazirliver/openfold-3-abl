"""Offline dry launcher and reader checks for one stock and packed BMM pair."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import bmm_rank, compare_runs, rerun
from scripts.openbind.profiling import receiver_pair as reader
from scripts.openbind.profiling import test_receiver_pair as launch
from scripts.openbind.profiling.test_bmm_rank import rows
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_receiver_pair_reader import make_arm
from scripts.openbind.profiling.test_stack_placement_reader import campaign

KEYS = ("candidate-stock", "candidate-pack")
JOBS = (100, 101)
COMMAND = [
    "--bmm-pair" if arg == "--receiver-pair" else arg
    for arg in launch.ReceiverPairTest.command
]


class BmmPairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        cls.ref = campaign((stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
        root = cls.root = stage / "profiling/trial"
        root.mkdir()
        plan = cls.plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            crop=768,
            candidate="turbo",
            candidate_name="stack-compile",
            experiment="stack-compile",
            turbo_runtime=8399,
            shared_prefetch=8,
            bmm_pair=True,
        )
        rerun.bmm_pair_plan(plan)
        write(root / "plan.json", plan)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, check=True
        )
        cls.tools = root / "candidate/src/scripts/openbind/profiling"
        cls.dry = [compare_runs.attempt(root, "candidate", key) for key in KEYS]
        cls.env = dict(
            PATH=os.environ["PATH"],
            PYTHONPATH="candidate/src",
            PYTHONDONTWRITEBYTECODE="1",
            STAGE=str(stage),
            PAIR_ROOT=str(root),
            PARENT=parent.name,
            AUDIT_768="audit-8050",
            RUNTIME="8399",
            OF3_PROBE_REFERENCE=rerun.PHASE_PROBE_REFERENCE,
        )
        # Replace dry pointers with synthetic completed attempts in ledger order.
        cls.stock, cls.packed = (
            make_arm(root, cls.ref, key, job, seconds)
            for key, job, seconds in zip(KEYS, JOBS, (5, 4), strict=True)
        )
        for rank in range(8):
            write(cls.packed[0] / f"rank-{rank}/bmm-coverage.json", rows(rank))

    def script(self, arm=None, **changes):
        args = [sys.executable, "-B", "-S", "-"]
        env = self.env.copy()
        if arm is None:
            code = (
                (self.root / "run_pair.sh")
                .read_text()
                .split("<<'PY' > submission/queue\n")[1]
                .split("\nPY\n")[0]
            )
        else:
            folder, run, _ = (self.stock, self.packed)[arm]
            job = (self.dry[arm] / "job").read_text()
            blocks = re.findall(
                r"""python - "\$run" <<'(\w+)'\n(.*?)\n\1\n""", job, re.S
            )
            (code,) = [body for _, body in blocks if "bmm_rank.coverage" in body]
            args.append(str(run))
            env.update(ATTEMPT=str(folder), RUN_KEY=KEYS[arm])
        return subprocess.run(
            args,
            cwd=self.root,
            input=code,
            env=env | changes,
            text=True,
            capture_output=True,
        )

    def test_cli_and_submission(self):
        output = subprocess.run(COMMAND, check=True, capture_output=True, text=True)
        plan, _ = json.JSONDecoder().raw_decode(output.stdout)
        rerun.validate_bmm_pair(plan)
        self.assertEqual(plan["case"], "bmm-pair")
        self.assertEqual(plan["jobs"], [["candidate", k, "off"] for k in KEYS])
        self.assertEqual(plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        self.assertEqual(plan["patch_sha256"], rerun.STACK_PLACEMENT_PATCH)
        self.assertEqual(plan["chunk_dispatch_sha256"], rerun.STACK_HOOKS)
        self.assertEqual(plan["expected_calls"], [rerun.PREP_CALL, rerun.CHUNK_CALL])
        self.assertEqual(plan["resources_sha256"], rerun.RECEIVER_SHA256)
        self.assertEqual(
            set(rerun.bmm_files()),
            {f"bmm_{k}_sha256" for k in ("observer", "trial", "pack", "fast", "rank")}
            | {"resources_sha256"},
        )
        self.assertNotIn("receiver_sha256", plan)
        submission = self.root / "submission"
        self.assertEqual(
            (submission / "ids").read_text().splitlines(),
            ["candidate candidate-stock 100", "candidate candidate-pack 101"],
        )
        first, second = (submission / "commands").read_text().splitlines()
        self.assertNotIn("--dependency", first)
        self.assertIn("--dependency=afterok:100", second)
        self.assertIn("--kill-on-invalid-dep=yes", second)
        self.assertFalse((submission / "profiles").exists())
        for command, folder in zip((first, second), self.dry, strict=True):
            self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
            self.assertIn("--gres=gpu:nvidia_h100_80gb_hbm3:8", command)
            self.assertEqual(
                (folder / "config").read_text().strip(), "turbo 768 off 232 238 400 0"
            )
            job = (folder / "job").read_text()
            self.assertEqual(
                job.count("exec python scripts/openbind/profiling/bmm_rank.py"), 1
            )
            self.assertNotIn("exec python scripts/openbind/pilot_rank.py", job)
            self.assertNotIn("tools/rank.sh", job)
            self.assertLess(job.index("check_audit.py"), job.index("bmm_rank.coverage"))
            self.assertLess(
                job.index("bmm_rank.coverage"), job.index('touch "$ATTEMPT/verified"')
            )
            tools = folder / "tools"
            for name in ("receive_rank.py", "phase_clock.py"):
                self.assertFalse((tools / name).exists())
            for key, (name, digest) in rerun.bmm_files().items():
                self.assertEqual(rerun.sha(tools / name), plan[key])
                self.assertEqual(plan[key], digest)

    def test_cli_guards(self):
        for flags in (
            ["--receiver-pair"],
            ["--receiver-loop"],
            ["--candidate-phases"],
            ["--bmm-probe"],
            ["--bmm-pack-check"],
            ["--candidate-smoke"],
            ["--profile"],
            ["--shared-prefetch", "12"],
            ["--experiment", "stack-loop"],
            ["--node", "worker-1,worker-2", "--per-node", "4"],
            ["--crop", "384"],
            ["--pairs", "2"],
            ["--seeds", "1"],
        ):
            with self.subTest(flags=flags):
                result = subprocess.run([*COMMAND, *flags], capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_plan_guards(self):
        for change in (
            dict(jobs=self.plan["jobs"][::-1]),
            dict(phase_probe_reference="other"),
            dict(receiver_sha256=rerun.RECEIVER_SHA256),
            dict(receiver_loop=True),
            dict(observe=True),
            dict(stop=244),
            dict(nodes=2, per_node=4),
            dict(expected_calls=[*self.plan["expected_calls"], rerun.CLIP_CALL]),
            *({field: "0" * 64} for field in rerun.bmm_files()),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rerun.validate_bmm_pair(self.plan | change)
        for validator in (rerun.validate_receiver_pair, rerun.validate_bmm_probe):
            with self.assertRaises(ValueError):
                validator(self.plan)

    def test_preflight(self):
        result = self.script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            [
                f"candidate {key} off turbo 768 0 232 238 400 1 8 0 42 1 0"
                for key in KEYS
            ],
        )
        for key in ("RUNTIME", "PARENT", "AUDIT_768", "OF3_PROBE_REFERENCE"):
            self.assertNotEqual(self.script(**{key: "wrong"}).returncode, 0)
        check = rerun.graph_probe_check(self.plan)

        def archive():
            return subprocess.run(
                ["bash", "--noprofile", "--norc", "-euc", check],
                cwd=self.root,
                env=self.env,
                capture_output=True,
            )

        self.assertEqual(archive().returncode, 0)
        with replaced(self.ref[1] / "dispatch.json", "492", "491"):
            self.assertNotEqual(self.script().returncode, 0)
            self.assertNotEqual(archive().returncode, 0)
        for name, _ in rerun.bmm_files().values():
            helper = self.tools / name
            with (
                self.subTest(name=name),
                replaced(helper, helper.read_text(), "# changed\n"),
            ):
                self.assertNotEqual(self.script().returncode, 0)
                with self.assertRaises(ValueError):
                    reader.campaign(self.root, JOBS)

    def test_staged_postchecks_and_reader(self):
        for i in range(2):
            result = self.script(i)
            self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-", *map(str, JOBS)],
            input=Path(reader.__file__).read_text(),
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for marker in ("private", "sha256", str(self.root), "example", "receiver"):
            self.assertNotIn(marker, result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data["reference_job"], 9310)
        info = data["comparison"]
        self.assertEqual(info["compiled_calls_per_run"], 51200)
        self.assertEqual(info["matched_rank_heights"], 1600)
        self.assertEqual(info["speedup"], 1.25)
        self.assertEqual(info["p95_saved_s"], 1)
        self.assertEqual(info["all_updates_saved_s"], 200)
        self.assertEqual(info["max_abs_mean_loss_delta"], 0)
        a, b = data["stock"], data["packed"]
        self.assertEqual((a["job"], b["job"]), JOBS)
        self.assertEqual(a["resources"], b["resources"])
        self.assertEqual(a["resources"]["max_open_fds"], 107)
        for row, arm, packed in ((a, self.stock, False), (b, self.packed, True)):
            self.assertEqual(row["coverage"], bmm_rank.coverage(arm[0], packed))
            self.assertEqual(row["coverage"]["snapshots"], 24)
            self.assertEqual(row["coverage"]["packed_products"], 51200 * packed)
            self.assertEqual(row["coverage"]["packed_operands"], 102400 * packed)

    def test_order_and_devices(self):
        with self.assertRaises(ValueError):
            reader.extract(self.root, *reversed(JOBS))
        # A consistent replacement in both the rank log and the observer is
        # still a different board from the stock run.
        _, run, sensors = self.packed
        summary = run / "summary.json"
        rank = run / "metrics/rank-00001.jsonl"
        device = reader.read(sensors / "gpu-00001.json")["device"]
        with (
            replaced(rank, device, "c" * 64),
            replaced(sensors / "gpu-00001.json", device, "c" * 64),
            replaced(
                summary,
                reader.read(summary)["provenance"]["placement"],
                compare_runs.load_run(run)[0]["provenance"]["placement"],
            ),
            self.assertRaises(ValueError),
        ):
            reader.extract(self.root, *JOBS)

    def test_bad_evidence_cannot_pass_either_gate(self):
        for i, (attempt, run, _) in enumerate((self.stock, self.packed)):
            path = run / "dispatch.json"
            dispatch = reader.read(path) | {rerun.CLIP_CALL: 1}
            for file, before, after in (
                (path, path.read_text(), json.dumps(dispatch)),
                (run / "chunk-00007.json", '"height": 3997', '"height": 3998'),
                (attempt / "rank-1/resource-check.json", '"step": 400', '"step": 244'),
            ):
                with self.subTest(i=i, file=file.name), replaced(file, before, after):
                    self.reject(i)
        coverage = self.packed[0] / "rank-7/bmm-coverage.json"
        with replaced(coverage, '"packed_products": 32', '"packed_products": 31'):
            self.reject(1)
        for name in ("receiver.json", "bmm-coverage.json"):
            path = self.stock[0] / "rank-7" / name
            path.write_bytes(coverage.read_bytes())
            try:
                self.reject(0)
            finally:
                path.unlink()

    def reject(self, i):
        self.assertNotEqual(self.script(i).returncode, 0)
        with self.assertRaises(ValueError):
            reader.extract(self.root, *JOBS)
