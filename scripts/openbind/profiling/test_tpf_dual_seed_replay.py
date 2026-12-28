"""Exercise the real seed-43 job scripts against synthetic data and inert files."""

import json
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_dual_pair as dual
from scripts.openbind.profiling import test_tpf_tri_pair as triangle
from scripts.openbind.profiling import test_tpf_tri_seed_replay as previous
from scripts.openbind.profiling import tpf_dual_seed as training
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_tpf_dual_seed import JOBS

replay = previous.replay


class SeedDual(previous.SeedTriangle):
    jobs = JOBS
    module = "stack_dual_seed_pair"

    @classmethod
    def setUpClass(cls):
        with patch.object(previous, "trial", training):
            super().setUpClass()

    @classmethod
    def upstream(cls, stage):
        prefix = training.trial.prefix
        cls.enterClassContext(patch.object(prefix, "pins", return_value=prefix.pins()))
        tools = prefix.stage(stage / "original")
        receipt, _ = dual.prior()

        def build(folder):
            write(folder / "joint-build.json", receipt)

        script = triangle.PREPARE.replace(", stack_joint_pair as pair", "")
        with patch.multiple(
            triangle, PREPARE=script, trial=training.trial, rows=dual.rows
        ):
            cls.smoke = triangle.smoke(tools.parents[2], stage, build)
        return build, dual.rows, receipt

    @classmethod
    def prepare_files(cls, stage, receipt):
        control = cls.arms[0][0]
        (control / "joint-build.json").unlink()
        for path in control.glob("rank-*/joint-counts.json"):
            path.unlink()
        write(cls.arms[1][0] / "joint-seconds.json", 530.0)
        cls.scratch = stage / "scratch"
        cls.scratch.mkdir(mode=0o700)
        for name, builder in training.trial.prefix.builder.BUILDERS.items():
            directory = cls.scratch / name
            directory.mkdir(mode=0o700)
            hashes = {}
            for key, stem in builder.NAMES.items():
                path = directory / (stem + builder.SUFFIX)
                path.write_text(stem)
                path.chmod(0o400)
                hashes[key] = training.rerun.sha(path)
            manifest = directory / "build.json"
            write(manifest, dict(receipt=receipt[name], binary_sha256=hashes))
            manifest.chmod(0o400)

    def test_pair(self):
        raw = self.extract()
        self.assertNotIn("private", raw)
        result = json.loads(raw)
        self.assertEqual(result, json.loads(self.extract(side="baseline")))
        self.assertEqual(result["reference_job"], JOBS[0])
        self.assertEqual(result["dispatch_reference"], 9310)
        self.assertEqual(result["smoke_job"], 9799)
        self.assertEqual(result["train_seed"], 43)
        self.assertEqual(result["parent_job"], replay.PARENT)
        self.assertEqual(result["comparison"]["matched_samples"], 1600)
        self.assertEqual(result["comparison"]["compiled_calls_per_run"], 51200)
        self.assertEqual(result["comparison"]["matched_replay_ranks"], 8)
        self.assertEqual(result["comparison"]["speedup"], 1.25)
        for role in ("original", "tiles"):
            self.assertEqual(
                result[role]["coverage"],
                dict(
                    ranks=8,
                    updates=200,
                    rank_updates=1600,
                    **training.dispatch_counts(200, 317, role),
                ),
            )

    def test_dry_and_postchecks(self):
        self.check_worker(0)
        self.check_worker(1)
        self.check_worker(0, ok=False, OF3_TPF_JOINT=str(self.scratch))
        self.check_worker(1, ok=False, OF3_TPF_JOINT="")
        self.check_worker(0, ok=False, OF3_TRAIN_SEED="42")
        self.check_worker(1, ok=False, PARENT="parent-cueq-384-8051")
        with replaced(
            self.arms[0][1] / "chunk-00007.json", '"height": 8779', '"height": 8778'
        ):
            self.check_worker(0, ok=False)

    def test_prebuild_uses_seed_plan(self):
        self.assertFalse((self.arms[0][0] / "tools/prebuild.sh").exists())
        with patch.object(self, "arms", self.arms[1:]):
            super().test_prebuild_uses_seed_plan()

    def test_invalid_evidence(self):
        self.extract(jobs=JOBS[::-1], ok=False)
        folder, run = self.arms[1]
        for path, before, after in (
            (self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'),
            (self.smoke / "prefix.json", '"matched": 40', '"matched": 39'),
            (self.parent / "runner.yaml", "data_seed: 43", "data_seed: 42"),
            (run / "replay/epoch-00002/rank-00007.pt", "state-7", "changed"),
            (
                folder / "rank-2/joint-counts.json",
                '"attention_joint_backward": 104',
                '"attention_joint_backward": 103',
            ),
            (
                folder / "rank-3/joint-counts.json",
                '"multiplication_backward": 104',
                '"multiplication_backward": 103',
            ),
            (folder / "joint-build.json", '"pinned": 1', '"pinned": 0'),
            (folder / "joint-seconds.json", "530.0", "721.0"),
            (folder / "tools/prebuild.sh", "alarm(720)", "alarm(725)"),
        ):
            with self.subTest(path=path.name), replaced(path, before, after):
                self.extract(ok=False)
