"""Staged two-host receiver rehearsal using synthetic rank records only."""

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
    zip16_receive_prepare,
    zip16_stage,
)
from scripts.openbind.profiling import zip16_receive as probe
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_stack16 import stage_fixture
from scripts.openbind.profiling.test_zip16_compare import JOBS, PLAN, arm
from scripts.openbind.profiling.test_zip16_proof import example

MODULE = "scripts.openbind.profiling.zip16_receive"


def campaign(root, jobs, *, bounded=False):
    (root / "submission").mkdir()
    (root / "submission/ids").write_text(
        f"baseline clean-1 {jobs[0]}\ncandidate clean-1 {jobs[1]}\n"
    )
    runs = []
    for side, job, seconds in zip(probe.SIDES, jobs, (5, 4), strict=True):
        attempt, run, _ = arm(root, side, job, seconds)
        if jobs == probe.JOBS:
            # The synthetic fixture names a four-digit job with only 7 characters.
            attempt = attempt.rename(attempt.with_name(attempt.name + "x"))
            (root / side / "plan/clean-1").write_text(str(attempt))
        else:
            for rank in range(16):
                folder = attempt / f"rank-{rank}"
                folder.mkdir()
                row = record(rank, 200)
                row["deliveries"]["prefetch"] = 12
                write(folder / "resource-check.json", row["resources"])
                if side == "candidate":
                    write(folder / "receiver.json", row)
        runs.append((attempt, run))
    if jobs != probe.JOBS:
        # The queue changes. Both new arms must report the same decoder side.
        source, target = runs if bounded else runs[::-1]
        for name in ("zip-stream", "zip-rss"):
            folder = target[0] / name
            folder.rename(folder.with_name("stock-" + name))
            shutil.copytree(source[0] / name, folder)
    return runs


class DeliveryCliTest(unittest.TestCase):
    def test_delivery_cli(self):
        command = [
            sys.executable,
            "-B",
            "-S",
            str(rerun.HERE / "rerun.py"),
            "S01",
            "--zip-wide-12",
            "--zip16-receive",
            "--pairs",
            "1",
            "--parent-job",
            "8433",
            "--audit-job",
            "8431",
            "--node",
            "worker-1,worker-2",
        ]
        missing = subprocess.run(command, capture_output=True)
        self.assertEqual(missing.returncode, 2)
        self.assertIn(b"--zip16-receive requires --zip16-pair", missing.stderr)
        command.append("--zip16-pair")
        for bounded in (False, True):
            args = [*command, "--zip16-bounded"] if bounded else command
            result = subprocess.run(args, check=True, text=True, capture_output=True)
            plan, _ = json.JSONDecoder().raw_decode(result.stdout)
            probe.validate_plan(plan)
            self.assertEqual("zip16_bounded" in plan, bounded)
            self.assertIn("baseline clean-1 100\ncandidate clean-1 101", result.stdout)
            self.assertIn("Local rehearsal only", result.stdout)
        for args, message in (
            (
                [*command, "--zip16-bounded", "--decoder-first"],
                b"--decoder-first requires",
            ),
            (
                [a for a in command if a != "--zip16-receive"] + ["--zip16-bounded"],
                b"--zip16-bounded requires --zip16-receive",
            ),
        ):
            result = subprocess.run(args, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(message, result.stderr)


class Zip16ReceiveTest(unittest.TestCase):
    bounded = False

    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        stage_fixture(stage)
        cls.root = stage / "profiling/repeat-private1"
        cls.ref = stage / "profiling" / probe.REFERENCE
        cls.ref.mkdir()
        # Pin synthetic worker counters in both private snapshots only.
        source = stage / zip16_stage.PROOF
        source.parent.mkdir(parents=True)
        write(
            source,
            dict(example(), job=zip16_stage.JOB, manifest_sha256=zip16_stage.MANIFEST),
        )
        digest = rerun.sha(source)
        original = zip16_stage.CPU_SHA
        proof = zip16_stage.proof

        def copyfile(src, dst):
            if src == rerun.HERE / "zip16_stage.py":
                dst.write_text(src.read_text().replace(original, digest))
            else:
                shutil.copyfile(
                    source if src == rerun.ROOT / zip16_stage.PROOF else src, dst
                )

        cls.enterClassContext(patch.object(zip16_stage, "CPU_SHA", digest))
        with (
            patch.object(rerun, "copyfile", copyfile),
            patch.object(
                zip16_stage, "proof", lambda p: proof(stage if p == rerun.ROOT else p)
            ),
        ):
            ref = rerun.prepare(
                cls.ref,
                "S01",
                rerun.BASE,
                1,
                zip_wide_12=True,
                zip16_pair=True,
                turbo_runtime=8399,
            )
            write(cls.ref / "plan.json", ref | PLAN)
            cls.plan = zip16_receive_prepare.build(cls.root, bounded=cls.bounded)
        campaign(cls.ref, probe.JOBS)
        cls.sync, cls.receive = campaign(cls.root, JOBS, bounded=cls.bounded)

    def invoke(self, *args, side="candidate", stdin=None, ok=True):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                *(["-"] if stdin else ["-m", MODULE]),
                *map(str, args),
            ],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH=side + "/src"),
            input=stdin,
            capture_output=True,
        )
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b"")
            self.assertNotIn(str(self.root).encode(), result.stderr)
        return result.stdout

    def test_staged_and_reference_validation(self):
        self.invoke("check")
        self.invoke("preflight")
        opposite = probe.MARKERS if self.bounded else probe.BOUNDED_MARKERS
        for plan in (
            dict(zip16_receive=1),
            dict(zip16_bounded=1),
            dict(zip16_bounded=False),
            dict(zip16_receive_rank_sha256=opposite["zip16_receive_rank_sha256"]),
            dict(decoder_first=True),
            dict(receiver_sha256=rerun.ZIP_RECEIVER_SHA256),
            dict(nodes=1),
            dict(jobs=self.plan["jobs"][::-1]),
            dict(receiver_pair_384=True),
            dict(audit_job=8047),
            dict(parent_job=8051),
            dict(train_seed=41),
        ):
            with self.subTest(change=plan), self.assertRaises(ValueError):
                probe.validate_plan(self.plan | plan)
        with self.assertRaises(ValueError):
            zip16_stage.validate_plan(self.plan)
        with self.assertRaisesRegex(ValueError, "unlaunched"):
            zip16_receive_prepare.adapt(self.root, self.plan)
        for side in probe.SIDES:
            tools = self.root / side / "src" / zip16_stage.TOOLS
            probe.check_rank_files(tools)
            worker = "baseline" if self.bounded else "candidate"
            other = "candidate" if self.bounded else "baseline"
            with (
                replaced(
                    tools / "zip16_receive_rank.py",
                    f'return attempt, "{worker}", rank',
                    f'return attempt, "{other}", rank',
                ),
                self.assertRaises(ValueError),
            ):
                probe.check_rank_files(tools)
            with replaced(tools / "queue_thread.py", "rank < 16", "rank < 8"):
                self.invoke("check", ok=False)
                with self.assertRaises(ValueError):
                    probe.check_rank_files(tools)
        with replaced(self.ref / "submission/ids", "9393", "9394"):
            self.invoke("preflight", ok=False)
        with replaced(
            self.root.parents[1] / "audit-8431/rank-00015.jsonl",
            '"valid_tokens": 301',
            '"valid_tokens": 299',
        ):
            self.invoke("preflight", ok=False)

    def test_dry_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dry"
            shutil.copytree(
                self.root,
                root,
                copy_function=os.link,
                ignore=shutil.ignore_patterns(
                    "submission", "observations", "runs", "plan", "cueq-384-off.*"
                ),
            )
            subprocess.run(
                ["bash", "run_pair.sh", "dry"],
                cwd=root,
                capture_output=True,
                check=True,
            )
            cmds = (root / "submission/commands").read_text().splitlines()
            self.assertEqual(len(cmds), 2)
            self.assertNotIn("afterok:", cmds[0])
            self.assertIn("afterok:100", cmds[1])
            for side, command in zip(probe.SIDES, cmds, strict=True):
                self.assertIn("-N2 -n16 --ntasks-per-node=8", command)
                self.assertIn("-t 00:55:00", command)
                path = compare_runs.attempt(root, side, "clean-1") / "job"
                subprocess.run(["bash", "-n", path], check=True)
                job = path.read_text()
                self.assertEqual(
                    job.count(
                        "exec python scripts/openbind/profiling/zip16_receive_rank.py"
                    ),
                    1,
                )
                self.assertNotIn("exec python scripts/openbind/pilot_rank.py", job)
                self.assertLess(
                    job.index("python -m " + MODULE),
                    job.index('touch "$ATTEMPT/verified"'),
                )

    def test_postcheck_and_stdin(self):
        for side, (attempt, run) in zip(
            probe.SIDES, (self.sync, self.receive), strict=True
        ):
            marker = attempt / "verified"
            marker.rename(attempt / "pending")
            try:
                self.invoke(run, attempt, probe.KEY, side=side)
            finally:
                (attempt / "pending").rename(marker)
        source = (rerun.HERE / "zip16_receive.py").read_bytes()
        report = json.loads(self.invoke(*JOBS, stdin=source))
        self.assertEqual(report["comparison"]["throughput_pct"], 25)
        self.assertEqual(report["reference_jobs"], list(probe.JOBS))
        self.assertEqual(report["matched_samples"], 3200)
        self.assertEqual(report["sync"]["stream"], report["receive"]["stream"])
        self.assertEqual("zip16_bounded" in report, self.bounded)
        self.assertEqual("reference_job" in report, self.bounded)
        if self.bounded:
            self.assertIs(report["zip16_bounded"], True)
            self.assertEqual(report["reference_job"], 9392)
            reader = Path(paired_blocks.__file__).read_bytes()
            receipt = json.loads(self.invoke(*JOBS, stdin=reader))
            self.assertEqual(len(receipt["rank_seconds"][0][0]), 16)
            self.assertIs(paired_blocks.verify(receipt, report), receipt)
            for change in (
                dict(reference_job=9393),
                dict(zip16_bounded=False),
                dict(matched_samples=1600),
                dict(world_size=8),
            ):
                with self.assertRaises(ValueError):
                    paired_blocks.verify(receipt, report | change)
            receipt["rank_seconds"][1][-1].pop()
            with self.assertRaises(ValueError):
                paired_blocks.verify(receipt, report)
        for window in report["sync"]["stream"].values():
            self.assertGreater(window["cpu_ns"], 0)
            self.assertGreater(window["elapsed_ns"], 0)
            self.assertEqual(window["native_members"] == 0, self.bounded)
        self.assertNotIn("receiver", report["sync"])
        details = report["receive"]["receiver"]
        self.assertEqual(details["warmup"]["deliveries"], 320)
        self.assertEqual(details["timed"]["deliveries"], 2880)
        self.assertEqual(details["timed"]["ready"], 1440)
        self.assertEqual(report["receive"]["resources"]["max_open_fds"], 115)
        self.invoke(*reversed(JOBS), stdin=source, ok=False)

    def test_missing_rank_wrong_delivery_and_worker(self):
        folder, run = self.receive
        worker = "baseline" if self.bounded else "candidate"
        for path, before, after in (
            (folder / "rank-15/receiver.json", '"rank": 15', '"rank": 7'),
            (folder / "rank-8/receiver.json", '"prefetch": 12', '"prefetch": 8'),
            (folder / "rank-12/resource-check.json", '"fds": 112', '"fds": 113'),
            (run / "dispatch.json", "376", "375"),
            (
                folder / f"zip-stream/{worker}-15-200.json",
                '"native_members": 0' if self.bounded else '"native_members": 3400',
                '"native_members": 3300',
            ),
        ):
            with self.subTest(file=path.name), replaced(path, before, after):
                self.invoke(run, folder, probe.KEY, ok=False)
        folder, run = self.sync
        extra = folder / "rank-15/receiver.json"
        extra.symlink_to("missing")
        try:
            self.invoke(run, folder, probe.KEY, side="baseline", ok=False)
        finally:
            extra.unlink()

    def test_second_host_role_isolation_and_restore_on_abort(self):
        # Import the actual staged worker privately. No scheduler or GPU needed.
        script = b"""
import os, sys
from pathlib import Path
from types import SimpleNamespace
from scripts.openbind.profiling import zip16_receive_rank, zip_worker

path = Path(sys.argv[1]) / "runner.yaml"
attempt = Path(sys.argv[2])
side = attempt.parent.name
key = "candidate-sync" if side == "baseline" else "candidate-receive"
os.environ.update(
    C=str(attempt.parent), PAIR_ROOT=str(Path.cwd()), ATTEMPT=str(attempt),
    OF3_OBSERVE=str(Path.cwd()/"observations"/(side+"-clean-1")),
    RUN_KEY="clean-1", SLURM_JOB_ID=(attempt/"id").read_text().strip(),
    SLURM_PROCID="15", SLURM_LOCALID="7", SLURM_NODEID="1", SLURM_NTASKS="16",
    SLURM_JOB_NUM_NODES="2", OF3_NODES="2", OF3_PER_NODE="8", OF3_AUDIT_RANKS="16",
    PARENT="parent-native-384-8433", AUDIT_384="audit-8431", RUNTIME="8399",
    OF3_TRIANGLE_BACKEND="cueq", OF3_SHARED_GRAPH_LOOP="1", OF3_TRAIN_SEED="42",
    MODE="off", STOP="400",
)
config = zip_worker._config
assert config(path) == (attempt, side, 15)
def run(target,rank,role,directory,*_):
    assert (rank,role,directory) == (15,key,attempt/"rank-15")
    assert zip_worker._config(target) == (attempt, sys.argv[3], 15)
    os.environ["SLURM_LOCALID"]="15"
    zip_worker._config(target)
    raise AssertionError("Bad local rank accepted")

try:
    zip16_receive_rank.run(path,zip_worker,SimpleNamespace(run=run),None,None,None)
except ValueError:
    assert os.environ["SLURM_LOCALID"]=="15"
else:
    raise AssertionError("Bad mapping accepted")
assert zip_worker._config is config
"""
        for attempt, run in (self.sync, self.receive):
            worker = "baseline" if self.bounded else "candidate"
            self.invoke(run, attempt, worker, side=attempt.parent.name, stdin=script)


class BoundedZip16ReceiveTest(Zip16ReceiveTest):
    bounded = True

    def test_bounded_marker_and_receipt_identity(self):
        plan = self.plan.copy()
        del plan["zip16_bounded"]
        with self.assertRaises(ValueError):
            probe.validate_plan(plan)
        ref, run = probe.reference(self.root, self.plan)
        self.assertEqual(run, ref / "baseline/runs/compare-cueq-384-9392")
        for folder, run in (self.sync, self.receive):
            path = folder / "zip-rss/baseline-15.json"
            wrong = path.with_name("candidate-15.json")
            path.rename(wrong)
            try:
                self.invoke(run, folder, probe.KEY, side=folder.parent.name, ok=False)
            finally:
                wrong.rename(path)


if __name__ == "__main__":
    unittest.main()
