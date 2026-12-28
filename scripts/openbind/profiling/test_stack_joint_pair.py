"""Synthetic upstream parity and two timing jobs with real staged validators."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_joint_pair as pair
from scripts.openbind.profiling import test_tpf_joint_probe as smoke
from scripts.openbind.profiling.hopper_flops import SCHEDULES
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import example as deliveries
from scripts.openbind.profiling.test_receiver_pair_reader import make_arm
from scripts.openbind.profiling.test_residual_pair import stamp
from scripts.openbind.profiling.test_stack_head_pair import prepare
from scripts.openbind.profiling.test_stack_joint_pair_rank import example
from scripts.openbind.profiling.test_stack_placement_reader import campaign

JOBS = (9600, 9601)


def build(folder):
    pins = rerun.TPF_JOINT_TEXT
    write(
        folder / "joint-build.json",
        smoke.build(pinned=True) | dict(text_sha256=pins, replica_sha256=pins),
    )


def upstream(stage):
    root = stage / pair.SMOKE
    prepare(root, tpf_joint_check=True)
    (root / "submission").mkdir()
    (root / "submission/ids").write_text("candidate candidate-smoke 9571\n")
    base = root / "candidate"
    run = base / "runs/compare-turbo-768-9571"
    run.mkdir()
    folder = base / "turbo-768-markers.job9571"
    folder.mkdir()
    (base / "plan").mkdir()
    (base / "plan/candidate-smoke").write_text(str(folder))
    (folder / "id").write_text("9571")
    (folder / "run").write_text(str(run))
    (folder / "partial-verified").touch()
    (folder / "config").write_text("turbo 768 markers 202 204 205 0")
    write(folder / "prefix.json", dict(first=201, last=205, ranks=8, matched=40))
    build(folder)
    for rank in range(8):
        out = folder / f"rank-{rank}"
        out.mkdir()
        write(out / "joint-checks.json", smoke.JointProbe.receipts(rank))
    return folder


def arm(root, ref, key, job, seconds):
    dry = compare_runs.attempt(root, "candidate", key)
    folder, run, _ = make_arm(root, ref, key, job, seconds)
    shutil.copyfile(dry / "job", folder / "job")
    shutil.copytree(dry / "tools", folder / "tools")
    build(folder)
    replay = run / "replay/epoch-00002"
    replay.mkdir(parents=True)
    mode = key.removeprefix("candidate-joint-")
    for rank in range(8):
        out = folder / f"rank-{rank}"
        write(
            out / "receiver.json",
            dict(
                rank=rank,
                resources=pair.read(out / "resource-check.json"),
                deliveries=deliveries(200),
            ),
        )
        write(out / "joint-counts.json", example(rank, mode, map(int, SCHEDULES[42])))
        (replay / f"rank-{rank:05d}.pt").write_text(f"state-{rank}")
    return folder, run


class Timing(unittest.TestCase):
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
        cls.smoke = upstream(stage)
        root = cls.root = stage / "profiling/private"
        plan = prepare(root, receiver_pair=True)
        plan.update(nodes=1, per_node=8, train_seed=42)
        cls.plan = pair.adapt(root, plan)
        result = subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, text=True
        )
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.arms = [
            arm(root, ref, k, j, s)
            for k, j, s in zip(pair.KEYS, JOBS, (5, 4), strict=True)
        ]
        (root / "submission/ids").write_text(
            "".join(
                f"candidate {key} {job}\n"
                for key, job in zip(pair.KEYS, JOBS, strict=True)
            )
        )

    def staged(self, code=None, args=JOBS, **env):
        return subprocess.run(
            [sys.executable, "-BS", "-", *map(str, args)],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src", **env),
            input=Path(pair.__file__).read_text() if code is None else code,
            text=True,
            capture_output=True,
        )

    def postcheck(self, index, key):
        folder, run = self.arms[index]
        script = (folder / "job").read_text()
        (code,) = re.findall(
            r"""python - "\$run" <<'RECEIVER'\n(.*?)\nRECEIVER\n""", script, re.S
        )
        self.assertIn("stack_joint_pair.coverage", code)
        return self.staged(
            code,
            (run,),
            PAIR_ROOT=str(self.root),
            ATTEMPT=str(folder),
            RUN_KEY=key,
            STAGE=str(self.stage),
        )

    def test_dry_and_postcheck(self):
        commands = (self.root / "submission/commands").read_text().splitlines()
        self.assertEqual(len(commands), 2)
        self.assertNotIn("--dependency", commands[0])
        self.assertIn("--dependency=afterok:100", commands[1])
        self.assertIn("--kill-on-invalid-dep=yes", commands[1])
        for i, key in enumerate(pair.KEYS):
            self.assertIn("-N1 -n8 --ntasks-per-node=8", commands[i])
            self.assertIn("01:00:00", commands[i])
            folder, _ = self.arms[i]
            script = (folder / "job").read_text()
            self.assertEqual(
                script.count(f"exec python scripts/openbind/profiling/{pair.ENTRY}"), 1
            )
            self.assertNotIn("trace_rank.py", script)
            self.assertLess(
                script.index('source "$ATTEMPT/tools/prebuild.sh"'),
                script.index("\nsrun -N"),
            )
            self.assertIn(
                'tpf_joint_build.build(expected=plan["tpf_joint_text"])',
                (folder / "tools/prebuild.sh").read_text(),
            )
            check = self.postcheck(i, key)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertNotEqual(self.postcheck(i, pair.KEYS[1 - i]).returncode, 0)

    def test_staged_reader(self):
        code = """from scripts.openbind.profiling import stack_joint_pair as p
print(p.json.dumps(p.extract(p.Path.cwd(), *map(int,p.sys.argv[1:]))))"""
        package = self.staged(code)
        self.assertEqual(package.returncode, 0, package.stderr)
        result = self.staged()
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(result.stdout)
        self.assertEqual(row, json.loads(package.stdout))
        for marker in ("private", "sha256", str(self.root), "example", "a" * 64):
            self.assertNotIn(marker, result.stdout)
        self.assertEqual((row["reference_job"], row["smoke_job"]), (9310, 9571))
        self.assertEqual(row["comparison"]["matched_replay_ranks"], 8)
        self.assertEqual(row["comparison"]["compiled_calls_per_run"], 51200)
        self.assertEqual(row["comparison"]["speedup"], 1.25)
        for mode in ("original", "tiles"):
            self.assertEqual(row[mode]["receiver"]["timed"]["deliveries"], 1440)
            counts = row[mode]["coverage"]
            self.assertEqual(counts["rank_updates"], 1600)
            self.assertEqual(counts["recycles"], 8 * 287)
            self.assertEqual(counts["forward"], 8 * 104 * 687)
            self.assertEqual(counts["backward"], 1600 * 104)
            self.assertEqual(counts["stock16_forward"], 8 * 16 * 687)
            self.assertEqual(counts["stock16_backward"], 1600 * 16)
            for k in ("forward", "backward"):
                self.assertEqual(
                    counts["joint_" + k], counts[k] if mode == "tiles" else 0
                )

    def test_plan_and_snapshot(self):
        self.assertEqual(
            pair.KEYS, ("candidate-joint-original", "candidate-joint-tiles")
        )
        self.assertEqual(self.plan["manifests"]["candidate/core"], rerun.PHASE_CORE)
        for k in pair.fields():
            with self.assertRaises(ValueError):
                pair.validate_plan(
                    {name: v for name, v in self.plan.items() if name != k}
                )
        for change in (
            dict(receiver_loop=True),
            dict(jobs=self.plan["jobs"][::-1]),
            dict(joint_smoke_job=9571.0),
            dict(tpf_joint_text=dict.fromkeys(rerun.TPF_JOINT_TEXT, "f" * 64)),
            dict(tpf_joint_sha256="a" * 64),
            dict(joint_timing_sha256="f" * 64),
            dict(shared_prefetch=12),
        ):
            with self.assertRaises(ValueError):
                pair.validate_plan(self.plan | change)
        tools = self.root / "candidate/src/scripts/openbind/profiling"
        for file in (
            "tpf_joint_route.py",
            "tpf_joint_timing.py",
            pair.ENTRY,
            "receiver_pair.py",
        ):
            path = tools / file
            with (
                replaced(path, path.read_text(), "changed"),
                self.assertRaises(ValueError),
            ):
                pair.stage(self.root, self.plan)
        with self.assertRaises(ValueError):
            pair.extract(self.root, *JOBS[::-1])

    def test_live_proof_and_build_pins(self):
        for path, before, after in (
            ("id", "9571", "9570"),
            ("prefix.json", '"matched": 40', '"matched": 39'),
            (
                "rank-0/joint-checks.json",
                '"checked_forward": 312',
                '"checked_forward": 311',
            ),
            ("joint-build.json", '"pinned": 1', '"pinned": 0'),
        ):
            with (
                replaced(self.smoke / path, before, after),
                self.assertRaises(ValueError),
            ):
                pair.preflight(self.root, self.stage)
        # Change both copies identically. Internal agreement alone is insufficient.
        for folder in [self.smoke, *(f for f, _ in self.arms)]:
            path = folder / "joint-build.json"
            for pin in rerun.TPF_JOINT_TEXT.values():
                raw = path.read_text()
                self.assertEqual(raw.count(pin), 2)
                with replaced(path, raw, raw.replace(pin, "b" * 64)):
                    if folder == self.smoke:
                        with self.assertRaises(ValueError):
                            pair.preflight(self.root, self.stage)
                    else:
                        i = int(folder == self.arms[1][0])
                        self.assertNotEqual(
                            self.postcheck(i, pair.KEYS[i]).returncode, 0
                        )

    def test_rank_recycles_and_coverage(self):
        for i, (folder, _) in enumerate(self.arms):
            mode = pair.KEYS[i].removeprefix("candidate-joint-")
            wrong = "tiles" if mode == "original" else "original"
            with self.assertRaises(ValueError):
                pair.coverage(folder, wrong)
            path = folder / "rank-0/joint-counts.json"
            rows = pair.read(path)
            rows[0]["proof"], rows[1]["proof"] = rows[1]["proof"], rows[0]["proof"]
            with replaced(path, path.read_text(), json.dumps(rows)):
                pair.coverage(folder, mode)
                result = self.staged()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(str(self.root), result.stderr)
            with (
                replaced(path, '"stock16_backward": 16', '"stock16_backward": 15'),
                self.assertRaises(ValueError),
            ):
                pair.coverage(folder, mode)
            with replaced(
                folder / "rank-7/receiver.json", '"ordinal": 200', '"ordinal": 199'
            ):
                self.assertNotEqual(self.postcheck(i, pair.KEYS[i]).returncode, 0)

    def test_timing_entry_and_replay(self):
        folder, run = self.arms[1]
        for path in (
            folder / "job",
            folder / "tools/tpf_joint_timing.py",
            run / "replay/epoch-00002/rank-00003.pt",
        ):
            with replaced(path, path.read_text(), "changed"):
                self.assertNotEqual(self.staged().returncode, 0)

    def test_cli(self):
        command = [
            sys.executable,
            "-BS",
            rerun.__file__,
            "--stack-joint-pair",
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
        ]
        for flags in (
            [],
            ["--node", "worker-1", "--receiver-loop"],
            ["--node", "worker-1", "--stack-head-pair"],
            ["--node", "worker-1", "--pairs", "2"],
        ):
            result = subprocess.run(command + flags, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stderr)
        dry = subprocess.run(
            [*command, "--node", "worker-1"], capture_output=True, text=True
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("Local rehearsal only.", dry.stdout)
        self.assertEqual(json.JSONDecoder().raw_decode(dry.stdout)[0], self.plan)
