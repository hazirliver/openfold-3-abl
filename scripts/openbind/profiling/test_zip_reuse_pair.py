"""Local dry schedules and synthetic 1,600-draw reuse comparison receipts."""

import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun, zip_suffix
from scripts.openbind.profiling import zip_reuse_pair as reuse
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_zip_gc_clean import sample
from scripts.openbind.profiling.test_zip_index import arm
from scripts.openbind.profiling.test_zip_suffix import calls, marker


def coverage(side, rank):
    return dict(
        rank=rank, counts=[[s, int(side == "candidate")] for s in range(201, 401)]
    )


def fake_arm(root, side, job, dry):
    attempt, run, obs = arm(root, side, job, 5 if side == "baseline" else 4)
    shutil.copytree(dry / "tools", attempt / "tools")
    shutil.copyfile(dry / "job", attempt / "job")
    dispatch = calls("baseline")
    if side == "candidate":
        dispatch[rerun.PREP_CALL] = 1
    write(run / "dispatch.json", dispatch)
    for rank in range(8):
        directory = attempt / f"rank-{rank}"
        directory.mkdir()
        row = record(rank, 200)
        row["deliveries"]["prefetch"] = 12
        write(directory / "receiver.json", row)
        write(directory / "resource-check.json", row["resources"])
        write(directory / "gc-counts.json", sample(rank, True))
        write(directory / "reuse-counts.json", coverage(side, rank))
    return attempt, run, obs


def exercise_entry():
    """Run the staged callback chain with no PyTorch, data or device."""
    import os
    import sys
    import tempfile
    from contextlib import ExitStack
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    from scripts.openbind.profiling import zip_reuse_pair as reuse
    from scripts.openbind.profiling import zip_suffix_gc_rank as entry
    from scripts.openbind.profiling import zip_worker

    campaign = Path(os.environ["C"])
    candidate = campaign.name == "candidate"
    diffusion = SimpleNamespace(__file__=campaign / "src" / reuse.SOURCE)
    if candidate:

        def prepare(x):
            return x

        diffusion._prepare_lddt_reuse = prepare

    class Callback:
        def on_train_batch_start(self, *args):
            pass

    sys.modules["pytorch_lightning"] = SimpleNamespace(Callback=Callback)
    sys.modules["openfold3.core.loss"] = SimpleNamespace(diffusion=diffusion)
    from scripts.openbind import dispatch

    original = dispatch.DispatchCounts

    def start(self, trainer, pl_module):
        self.stack, self.expected, self.compiled = ExitStack(), [], False

    def measure(path, rank, directory, **kwargs):
        assert zip_worker._config(path) == (attempt, "candidate", 0)
        assert kwargs["scheduled"] is True and directory == attempt / "rank-0"
        directory.mkdir()
        trainer = SimpleNamespace(
            global_step=200, world_size=8, global_rank=0, local_rank=0
        )
        counter = dispatch.DispatchCounts(attempt)
        counter.on_train_start(trainer, None)
        for i in range(200):
            counter.on_train_batch_start(trainer, None, None, i)
            if candidate and not missing:
                assert diffusion._prepare_lddt_reuse(path) == path
            trainer.global_step += 1
            counter.on_train_batch_end(trainer, None, None, None, i)

    for missing in range(1 + candidate):
        with tempfile.TemporaryDirectory(dir=campaign) as location:
            attempt = Path(location)
            with (
                patch.object(
                    zip_worker, "_config", return_value=(attempt, campaign.name, 0)
                ),
                patch.object(entry.zip_gc_clean_rank, "measure", measure),
                patch.object(original, "on_train_start", start),
            ):
                try:
                    entry.run(campaign / "runner.yaml", object(), zip_worker, object())
                except ValueError as err:
                    assert missing and "Wrong number" in str(err)
                else:
                    assert not missing
                    row = reuse.graph.read(attempt / "rank-0/reuse-counts.json")
                    assert (
                        reuse.validate_counts(row, 0, campaign.name) == 200 * candidate
                    )
                    expected = {reuse.rerun.PREP_CALL: 1} if candidate else {}
                    assert reuse.graph.read(attempt / "dispatch.json") == expected
            assert dispatch.DispatchCounts is original
            if candidate:
                assert diffusion._prepare_lddt_reuse is prepare


def fixture(stage, reverse=False):
    stage.mkdir()
    (stage / "env").mkdir()
    (stage / "env/runtime-8399.sha256").write_text("d" * 64)
    (stage / "pilot.sha256").write_text("private")
    parent = stage / "runs/parent-cueq-384-8051"
    parent.mkdir(parents=True)
    write(
        parent / "verified.json", dict(global_step=200, next_epoch=1, sha256="a" * 64)
    )
    root = stage / "profiling/private"
    root.mkdir(parents=True)
    plan = rerun.prepare(
        root,
        "S01",
        rerun.BASE,
        1,
        turbo_runtime=8399,
        zip_wide_12=True,
        zip_suffix_pair=True,
        zip_suffix_receiver=True,
        zip_suffix_gc=True,
        suffix_first=reverse,
        zip_reuse_pair=True,
    )
    plan.update(nodes=1, per_node=8, train_seed=42)
    assert reuse.adapt(root, plan) is plan
    dry = stage / "dry"
    shutil.copytree(root, dry, copy_function=os.link)
    result = subprocess.run(
        ["bash", "run_pair.sh", "dry"],
        cwd=dry,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "Depth-12 eager reuse comparison" in result.stdout
    (root / "submission").mkdir()
    with (root / "submission/ids").open("w") as ledger:
        jobs, arms = {}, {}
        for i, (side, key, _) in enumerate(plan["jobs"], 95001):
            print(side, key, i, file=ledger)
            jobs[side] = i
            arms[side] = fake_arm(root, side, i, compare_runs.attempt(dry, side, key))
    return root, plan, jobs, arms


class ReusePairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.pairs = [fixture(tmp / str(i), bool(i)) for i in range(2)]
        cls.root, cls.plan, cls.jobs, cls.arms = cls.pairs[0]

    @staticmethod
    def execute(root, jobs, side="candidate", *, check=None, legacy=False):
        if check is None:
            path = rerun.HERE if legacy else root / side / "src" / reuse.TOOLS
            code = (path / reuse.READER).read_text()
            args = ["-", str(jobs["baseline"]), str(jobs["candidate"])]
        else:
            attempt, run, _ = check
            code = None
            args = [
                "-m",
                "scripts.openbind.profiling.zip_suffix",
                run,
                attempt,
                "clean-1",
            ]
        return subprocess.run(
            [sys.executable, "-BS", *args],
            cwd=root,
            text=True,
            input=code,
            env=dict(os.environ, PYTHONPATH=f"{side}/src"),
            capture_output=True,
        )

    def test_plan_and_dry_cli(self):
        for reverse, (root, plan, _, _) in enumerate(self.pairs):
            self.assertEqual(reuse.graph.read(root / "plan.json"), plan)
            commands = (
                (root.parents[1] / "dry/submission/commands").read_text().splitlines()
            )
            first, second = commands
            self.assertNotIn("--dependency", first)
            self.assertIn("--dependency=afterok:100", second)
            for command in commands:
                self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
                self.assertIn("-t 00:45:00", command)
            self.assertNotIn("suffix_pair_384", plan)
            self.assertEqual(reuse.validate_plan(plan, receiver=True).depth, 12)
            self.assertEqual(plan["jobs"], reuse.JOBS[::-1] if reverse else reuse.JOBS)
            with self.assertRaises(ValueError):
                zip_suffix.validate_plan(plan, receiver=True)
            args = [
                sys.executable,
                "-BS",
                rerun.HERE / "rerun.py",
                "S01",
                "--pairs",
                "1",
                "--zip-wide-12",
                "--zip-reuse-pair",
                "--node",
                "worker-7",
            ]
            proc = subprocess.run(
                args + (["--reuse-first"] if reverse else []),
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.JSONDecoder().raw_decode(proc.stdout)[0], plan)

    def test_reject_wrong_plan(self):
        for change in (
            dict(suffix_pair_384=True),
            dict(eager_reuse_384=1),
            dict(suffix_first=True),
            dict(changes={}),
            dict(patch_sha256=zip_suffix.PATCH),
            dict(suffix_receiver_384=False),
            dict(zip_suffix_phases=True),
            dict(suffix_gc_sha256=rerun.ZIP_SUFFIX_GC_RANK_SHA256),
            dict(launcher_sha256=reuse.ORIGINAL[reuse.RUN]),
            dict(jobs=reuse.JOBS[::-1]),
            dict(expected_calls=[rerun.PREP_CALL]),
            dict(train_seed=43),
            dict(
                manifests=self.plan["manifests"] | {"candidate/core": zip_suffix.CORE}
            ),
        ):
            with self.subTest(keys=list(change)), self.assertRaises(ValueError):
                reuse.validate_plan(self.plan | change, receiver=True)
        with self.assertRaises(ValueError):
            reuse.adapt(self.root, self.plan)

    def test_actual_worker_chain(self):
        for side in reuse.SIDES:
            proc = subprocess.run(
                [sys.executable, "-BS", "-"],
                cwd=self.root,
                input=inspect.getsource(exercise_entry) + "\nexercise_entry()\n",
                env=dict(
                    os.environ,
                    PYTHONPATH=f"{side}/src",
                    C=str(self.root / side),
                    PAIR_ROOT=str(self.root),
                    RUN_KEY="clean-1",
                    OF3_OBSERVE=str(self.root / f"observations/{side}-clean-1"),
                ),
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_verified_extract_and_job(self):
        for reverse, (root, _, jobs, arms) in enumerate(self.pairs):
            for side in reuse.SIDES:
                result = self.execute(root, jobs, side, check=arms[side])
                self.assertEqual(result.returncode, 0, result.stderr)
                result = self.execute(root, jobs, side)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn("suffix", result.stdout)
                self.assertNotIn("private", result.stdout)
                report = json.loads(result.stdout)
                self.assertEqual(report["matched_samples"], 1600)
                self.assertIs(report["reuse_gc"], True)
                self.assertIs(report["reuse_receiver_384"], True)
                self.assertEqual(report["reuse_smoke_job"], 9604)
                self.assertEqual(report.get("reuse_first"), True if reverse else None)
                self.assertEqual(report[side]["job"], jobs[side])
                self.assertEqual(report[side]["retained_blocks"], 0)
                self.assertEqual(report[side]["first_batch_attention"], 434)
                self.assertEqual(
                    report[side]["preparations"], 1600 * (side == "candidate")
                )
                self.assertEqual(
                    report[side]["first_batch_preparations"], int(side == "candidate")
                )
                self.assertEqual(report[side]["gen2"]["explicit"], 128)
            self.assertNotEqual(self.execute(root, jobs, legacy=True).returncode, 0)
            self.assertNotEqual(
                self.execute(
                    root,
                    dict(zip(reuse.SIDES, reversed(list(jobs.values()))))
                    if not reverse
                    else dict(zip(reuse.SIDES, jobs.values())),
                ).returncode,
                0,
            )

    def test_coverage(self):
        for side in reuse.SIDES:
            for rank in range(8):
                row = coverage(side, rank)
                self.assertEqual(
                    reuse.validate_counts(row, rank, side), 200 * (side == "candidate")
                )
                for bad in (
                    row["counts"][1:],
                    row["counts"] + [[401, 0]],
                    [[201, side == "candidate"], *row["counts"][1:]],
                    [[202, int(side == "candidate")], *row["counts"][1:]],
                ):
                    with self.assertRaises(ValueError):
                        reuse.validate_counts(row | {"counts": bad}, rank, side)

    def test_tampered_receipts(self):
        attempt, run, _ = self.arms["candidate"]
        baseline, _, _ = self.arms["baseline"]
        log = attempt / "job.log"
        for path, old, new in (
            (self.root / "submission/ids", "baseline clean-1", "candidate clean-1"),
            (attempt / "job", reuse.RANK, "zip_suffix_rank.py"),
            (attempt / "tools" / reuse.HELPER, "def observe", "def other"),
            (attempt / "rank-7/reuse-counts.json", "[400, 1]", "[400, 0]"),
            (baseline / "rank-1/reuse-counts.json", "[201, 0]", "[201, 1]"),
            (run / "dispatch.json", rerun.PREP_CALL, "unexpected"),
            (run / "dispatch.json", "434", "418"),
            (log, log.read_text(), log.read_text() + marker(1)),
        ):
            with self.subTest(path=path.name), replaced(path, old, new):
                self.assertNotEqual(self.execute(self.root, self.jobs).returncode, 0)
        extra = attempt / "rank-5/reuse-checks.json"
        extra.symlink_to("missing")
        try:
            with self.assertRaises(ValueError):
                reuse.check_attempt(attempt)
        finally:
            extra.unlink()


if __name__ == "__main__":
    unittest.main()
