"""Local dry comparison and failure checks using synthetic files only."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun, suite
from scripts.openbind.profiling.test_compile_chunk import receipts
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record

KEYS = ("candidate-sync", "candidate-receive")


class ReceiverPairTest(unittest.TestCase):
    loop = False
    command = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "--receiver-pair",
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
        "worker-1",
    ]

    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        root = cls.root = stage / "profiling/trial"
        root.mkdir(parents=True)
        plan = cls.plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            crop=768,
            candidate="turbo",
            turbo_runtime=8399,
            shared_prefetch=8,
            candidate_name="stack-compile",
            experiment="stack-compile",
            receiver_pair=True,
            receiver_loop=cls.loop,
        )
        rerun.receiver_pair_plan(plan)
        write(root / "plan.json", plan)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, check=True
        )
        cls.attempts = {
            k: Path((root / "candidate/plan" / k).read_text().strip()) for k in KEYS
        }
        ref = cls.ref = stage / rerun.PHASE_PROBE_REFERENCE
        core = ref.parents[1] / "preflight/core"
        core.parent.mkdir(parents=True)
        # 9310 always used the original optimizer, even in a loop comparison.
        manifest = (root / "candidate/preflight/core").read_text()
        if cls.loop:
            for before, after in rerun.STACK_LOOP_CHANGES.values():
                manifest = manifest.replace(after, before)
        core.write_text(manifest)
        calls = cls.calls = {
            "turbo_attention": 360,
            "turbo_trimul": 360,
            "turbo_trimul_fallback": 16,
            "_cueq_triangle_attn": 16,
            rerun.NORM_CALL: 492,
            rerun.GRAD_CALL: 468,
            rerun.PREP_CALL: 1,
            rerun.CHUNK_CALL: 32,
        }
        cls.run_dir = root / "candidate/runs/compare-turbo-768-100"
        for folder in (ref, cls.run_dir):
            folder.mkdir(parents=True)
            measured = cls.loop and folder != ref
            write(
                folder / "dispatch.json",
                calls | ({rerun.CLIP_CALL: 1} if measured else {}),
            )
            for rank in range(8):
                write(
                    folder / f"chunk-{rank:05d}.json",
                    [dict(row, rank=rank) for row in receipts(False)],
                )
        for key, attempt in cls.attempts.items():
            for rank in range(8):
                row = record(rank, 200)
                folder = attempt / f"rank-{rank}"
                folder.mkdir()
                write(folder / "resource-check.json", row["resources"])
                if key == "candidate-receive":
                    write(folder / "receiver.json", row)
        cls.preflight = (
            (root / "run_pair.sh")
            .read_text()
            .split("<<'PY' > submission/queue\n")[1]
            .split("\nPY\n")[0]
        )
        cls.env = dict(
            PATH=os.environ["PATH"],
            PYTHONPATH=str(root / "candidate/src"),
            PYTHONDONTWRITEBYTECODE="1",
            STAGE=str(stage),
            PAIR_ROOT=str(root),
            PARENT="parent-cueq-384-8051",
            AUDIT_768="audit-8050",
            RUNTIME="8399",
            OF3_PROBE_REFERENCE=rerun.PHASE_PROBE_REFERENCE,
        )

    def check_script(self, key=None, **changes):
        env = self.env.copy()
        args = [sys.executable, "-B", "-"]
        code = self.preflight
        if key:
            attempt = self.attempts[key]
            job = (attempt / "job").read_text()
            code = job.split("<<'RECEIVER'\n")[1].split("\nRECEIVER\n")[0]
            args.append(str(self.run_dir))
            env.update(ATTEMPT=str(attempt), RUN_KEY=key)
        return subprocess.run(
            args,
            input=code,
            cwd=self.root,
            env=env | changes,
            text=True,
            capture_output=True,
        )

    def test_dry_and_contract(self):
        output = subprocess.run(
            self.command, check=True, capture_output=True, text=True
        )
        plan, _ = json.JSONDecoder().raw_decode(output.stdout)
        rerun.validate_receiver_pair(plan)
        self.assertNotIn("stack_loop", plan)
        self.assertEqual("receiver_loop" in plan, self.loop)
        self.assertEqual(plan["manifests"]["baseline/core"], rerun.STACK_CONTROL_CORE)
        self.assertEqual(
            plan["manifests"]["candidate/core"],
            rerun.STACK_LOOP_CORE if self.loop else rerun.PHASE_CORE,
        )
        self.assertEqual(
            plan["patch_sha256"],
            rerun.STACK_LOOP_PATCH if self.loop else rerun.STACK_PLACEMENT_PATCH,
        )
        self.assertEqual(plan["chunk_dispatch_sha256"], rerun.STACK_HOOKS)
        self.assertEqual(
            plan["expected_calls"],
            [rerun.PREP_CALL, rerun.CHUNK_CALL]
            + ([rerun.CLIP_CALL] if self.loop else []),
        )
        self.assertEqual(plan["jobs"], [["candidate", k, "off"] for k in KEYS])
        submission = self.root / "submission"
        self.assertEqual(
            (submission / "ids").read_text().splitlines(),
            ["candidate candidate-sync 100", "candidate candidate-receive 101"],
        )
        commands = (submission / "commands").read_text().splitlines()
        self.assertEqual(len(commands), 2)
        self.assertNotIn("--dependency", commands[0])
        self.assertIn("--dependency=afterok:100", commands[1])
        for command, attempt in zip(commands, self.attempts.values(), strict=True):
            self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
            self.assertIn(
                "--gres=gpu:nvidia_h100_80gb_hbm3:8 -t 01:00:00 -w dry", command
            )
            self.assertEqual(
                (attempt / "config").read_text().strip(), "turbo 768 off 232 238 400 0"
            )
            job = (attempt / "job").read_text()
            self.assertEqual(
                job.count("exec python scripts/openbind/profiling/receive_rank.py"), 1
            )
            self.assertNotIn("exec python scripts/openbind/pilot_rank.py", job)
            self.assertNotIn("tools/rank.sh", job)
            self.assertNotIn("partial-verified", job)
            self.assertLess(
                job.index("check_audit.py"), job.index("suite.receiver_evidence")
            )
            self.assertLess(
                job.index("queue_thread.prefix_stats"),
                job.index('touch "$ATTEMPT/verified"'),
            )
            self.assertFalse((attempt / "tools/phase_clock.py").exists())
            self.assertTrue((attempt / "tools/stack_placement.py").is_file())
            self.assertEqual(
                rerun.sha(attempt / "tools/receive_rank.py"), rerun.RECEIVE_RANK_SHA256
            )
            self.assertEqual(
                rerun.sha(attempt / "tools/queue_thread.py"), plan["receiver_sha256"]
            )

    def test_invalid_cli(self):
        for flags in (
            ["--candidate-phases"],
            ["--threaded-receive"],
            ["--stack-placement"],
            ["--candidate-smoke"],
            ["--stack-loop"],
            ["--matched-screen"],
            ["--pairs", "2"],
            ["--seeds", "1"],
            ["--profile"],
            ["--shared-readinto"],
            ["--experiment", "stack-loop"],
            ["--experiment", "loss-compile"],
            ["--node", "worker-1,worker-2", "--per-node", "4"],
            ["--shared-prefetch", "12"],
            ["--crop", "640"],
            ["--candidate-backend", "native"],
            ["--turbo-runtime", "8181"],
        ):
            with self.subTest(flags=flags):
                result = subprocess.run([*self.command, *flags], capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_plan_guards(self):
        for bad in (
            dict(nodes=2, per_node=4),
            dict(stop=244),
            dict(observe=True),
            dict(receiver_loop=not self.loop),
            dict(receiver_loop=1),
            dict(stack_loop=True),
            dict(receiver_sha256=rerun.PREFIX_RECEIVER_SHA256),
            dict(phase_probe_reference="other"),
            dict(expected_calls=[]),
            dict(profiles=[]),
            dict(jobs=self.plan["jobs"][::-1]),
            dict(jobs=self.plan["jobs"][:1]),
            dict(jobs=[self.plan["jobs"][0]] * 2),
            dict(patch_sha256="a" * 64),
            dict(manifests=self.plan["manifests"] | {"candidate/core": "a" * 64}),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rerun.validate_receiver_pair(self.plan | bad)
        for validator in (rerun.validate_phase_probe, rerun.validate_stack_placement):
            with self.assertRaises(ValueError):
                validator(self.plan)
        calls = json.loads((self.run_dir / "dispatch.json").read_bytes())
        with self.assertRaises(ValueError):
            suite.check_hybrid(self.plan, "turbo", calls)
        with self.assertRaises(ValueError):
            suite.check_chunks(self.plan, "candidate", calls, self.run_dir, smoke=True)

    def test_archived_reference(self):
        ref = self.ref
        self.assertEqual(rerun.sha(ref.parents[1] / "preflight/core"), rerun.PHASE_CORE)
        parent = self.stage / "runs" / self.env["PARENT"]
        parent.mkdir(parents=True)
        (self.stage / "env").mkdir()
        write(ref / "verified.json", dict(global_step=400, next_epoch=2))
        write(parent / "verified.json", dict(sha256="a" * 64))
        (ref / "inputs.sha256").write_text("a" * 64 + "  last.ckpt\n")
        for folder in (ref, self.stage / "env"):
            (folder / "runtime-8399.sha256").write_text("b" * 64)
        script = rerun.graph_probe_check(self.plan)

        def preflight():
            return subprocess.run(
                ["bash", "--noprofile", "--norc", "-euc", script],
                cwd=self.root,
                env=self.env,
                text=True,
                capture_output=True,
            )

        result = preflight()
        self.assertEqual(result.returncode, 0, result.stderr)
        for path, original, bad in (
            ("dispatch.json", "360", "359"),
            ("chunk-00007.json", '"calls": 32', '"calls": 30'),
            ("inputs.sha256", "a" * 64, "c" * 64),
        ):
            with self.subTest(path=path), replaced(ref / path, original, bad):
                self.assertNotEqual(preflight().returncode, 0)

    def test_before_submission(self):
        result = self.check_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            [
                f"candidate {key} off turbo 768 0 232 238 400 1 8 0 42 1 0"
                for key in KEYS
            ],
        )
        for changes in (
            dict(PARENT="wrong"),
            dict(AUDIT_768="wrong"),
            dict(RUNTIME="123"),
            dict(OF3_PROBE_REFERENCE="other"),
        ):
            with self.subTest(changes=changes):
                self.assertNotEqual(self.check_script(**changes).returncode, 0)
        for path, old, new in (
            (self.ref / "dispatch.json", "492", "491"),
            (self.ref / "chunk-00007.json", '"step": 400', '"step": 399'),
            (self.root / "plan.json", "candidate-sync", "candidate-receive"),
            (
                self.root / "candidate/src/scripts/openbind/profiling/receive_rank.py",
                "import sys",
                "import io",
            ),
        ):
            with self.subTest(path=path), replaced(path, old, new):
                self.assertNotEqual(self.check_script().returncode, 0)

    def test_after_training(self):
        for key in KEYS:
            result = self.check_script(key)
            self.assertEqual(result.returncode, 0, result.stderr)
        sync, receive = self.attempts.values()
        with replaced(
            self.run_dir / "chunk-00007.json", '"height": 1200', '"height": 1201'
        ):
            self.assertNotEqual(self.check_script(KEYS[0]).returncode, 0)
        with replaced(
            sync / "rank-1/resource-check.json", '"step": 400', '"step": 244'
        ):
            self.assertNotEqual(self.check_script(KEYS[0]).returncode, 0)
        with replaced(
            receive / "rank-2/receiver.json", '"ordinal": 200', '"ordinal": 201'
        ):
            self.assertNotEqual(self.check_script(KEYS[1]).returncode, 0)
        other = sync / "rank-0/receiver.json"
        other.symlink_to("missing")
        try:
            self.assertNotEqual(self.check_script(KEYS[0]).returncode, 0)
        finally:
            other.unlink()

    def test_clip_evidence_is_role_specific(self):
        checked = suite.receiver_evidence(self.plan, self.ref, reference=True)
        self.assertEqual(checked[0], self.calls)
        self.assertEqual(suite.receiver_evidence(self.plan, self.run_dir), checked)
        for directory, reference in ((self.ref, True), (self.run_dir, False)):
            path = directory / "dispatch.json"
            expected = self.loop and not reference
            for value in (None, 0, True, 2) if expected else (1,):
                bad = self.calls.copy()
                if value is not None:
                    bad[rerun.CLIP_CALL] = value
                with (
                    self.subTest(reference=reference, value=value),
                    replaced(path, path.read_text(), json.dumps(bad)),
                    self.assertRaises(ValueError),
                ):
                    suite.receiver_evidence(self.plan, directory, reference=reference)


class ReceiverLoopTest(ReceiverPairTest):
    loop = True
    command = [*ReceiverPairTest.command, "--receiver-loop"]

    def test_modifier_scope(self):
        standalone = self.command.copy()
        standalone.remove("--receiver-pair")
        result = subprocess.run(standalone, capture_output=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIs(self.plan["receiver_loop"], True)
        changes = self.plan["changes"].copy()
        for name, digests in rerun.STACK_LOOP_CHANGES.items():
            self.assertEqual(changes.pop(name), digests)
        self.assertEqual(list(changes), [rerun.EXPERIMENTS["stack-compile"]])
        for bad in (
            dict(changes=changes),
            dict(expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL]),
            dict(patch_sha256=rerun.STACK_PLACEMENT_PATCH),
            dict(
                manifests=self.plan["manifests"] | {"candidate/core": rerun.PHASE_CORE}
            ),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rerun.validate_receiver_pair(self.plan | bad)
        with self.assertRaises(ValueError):
            rerun.validate_receiver_pair(
                {k: v for k, v in self.plan.items() if k != "receiver_loop"}
            )
        with self.assertRaises(ValueError):
            rerun.validate_stack_loop(self.plan)

    def test_no_clip_on_9310_and_required_on_both_new_jobs(self):
        path = self.ref / "dispatch.json"
        bad = json.dumps(self.calls | {rerun.CLIP_CALL: 1})
        with replaced(path, path.read_text(), bad):
            self.assertNotEqual(self.check_script().returncode, 0)
        path = self.run_dir / "dispatch.json"
        with replaced(path, path.read_text(), json.dumps(self.calls)):
            for key in KEYS:
                self.assertNotEqual(self.check_script(key).returncode, 0)


if __name__ == "__main__":
    unittest.main()
