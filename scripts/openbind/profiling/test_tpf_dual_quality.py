"""Offline dual checkpoint panel with synthetic timing jobs and local stubs."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs, rerun, zip_quality
from scripts.openbind.profiling import test_tpf_dual_pair as fixture
from scripts.openbind.profiling import test_tpf_tri_quality as rehearsal
from scripts.openbind.profiling import tpf_dual_quality as panel
from scripts.openbind.profiling.test_graph_depth import replaced, write

timing = panel.timing
NAME, JOB, JOBS = rehearsal.NAME, rehearsal.JOB, rehearsal.JOBS[::-1]


class Trial:
    """The live smoke is simulated. The generated shell ends before any SSH."""

    snapshot = staticmethod(timing.snapshot)
    validate = staticmethod(timing.validate)
    verified = False

    def prior(self):
        return self.verified


def campaign(stage, trial):
    stock, tri = fixture.stock, fixture.tri
    tools, _ = timing.scratch.stage(stage / "timing")
    upstream = timing.prefix.stage(stage / "prefix")
    root = stage / "profiling" / NAME
    ref = stock.campaign((stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
    stock.stamp(ref[1])
    shutil.copyfile(stage / "env/runtime-8399.sha256", ref[1] / "runtime-8399.sha256")
    write(ref[1] / "summary.json", compare_runs.load_run(ref[1])[0])
    receipt, _ = fixture.prior()

    def build(folder):
        write(folder / "joint-build.json", receipt)

    with patch.multiple(
        tri,
        trial=timing,
        rows=fixture.rows,
        PREPARE=tri.PREPARE.replace(", stack_joint_pair as pair", ""),
    ):
        tri.smoke(upstream.parents[2], stage, build)
    tri.stage(tools.parents[2], root, "timing")
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
    )
    ledger = []
    for i, (key, job) in enumerate(zip(stock.pair.KEYS, JOBS, strict=True)):
        ledger.append(f"candidate {key} {job}\n")
        with patch.multiple(stock, build=build, example=fixture.rows):
            attempt, run = stock.arm(root, ref, key, job, 5 - i)
        if i:
            write(attempt / "joint-seconds.json", 530.0)
        else:
            (attempt / "joint-build.json").unlink()
            for path in attempt.glob("rank-*/joint-counts.json"):
                path.unlink()
        ckpt = run / "checkpoints/epoch.ckpt"
        ckpt.parent.mkdir()
        ckpt.write_text(run.name)
        ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
        proof = run / "verified.json"
        write(proof, json.loads(proof.read_bytes()) | dict(sha256=rerun.sha(ckpt)))
    (root / "submission/ids").write_text("".join(ledger[::-1]))
    trial.report = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-BS",
                "-m",
                "scripts.openbind.profiling.stack_joint_pair",
                *map(str, JOBS),
            ],
            cwd=root,
            env=dict(PYTHONPATH="candidate/src"),
        )
    )
    trial.verified = True
    return root


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.multiple(
            rehearsal, panel=panel, campaign=campaign, Trial=Trial, prefix=timing.prefix
        ):
            rehearsal.Quality.setUpClass.__func__(cls)
        cls.control, cls.tiles = [
            compare_runs.attempt(cls.root, "candidate", k)
            for k in fixture.stock.pair.KEYS
        ]

    local = classmethod(rehearsal.Quality.local.__func__)

    def test_roles(self):
        source = (self.snapshot / panel.SCRIPT).read_text()
        self.assertNotIn("ssh ", source)
        self.assertNotRegex(source, r"\b957[134]\b")
        for pin in (
            timing.HELPERS,
            timing.PLAN,
            timing.TIMING,
            self.digest,
            rerun.sha(self.tiles / "tools/prebuild.sh"),
            *timing.prefix.pins().values(),
        ):
            self.assertIn(pin, source)
        manifest = json.loads((self.out / "manifest.json").read_bytes())
        self.assertEqual(manifest["analysis_job"], max(JOBS))
        self.assertEqual(manifest["training"], [self.trial.report])
        coverage = manifest["coverage"]
        self.assertEqual(
            coverage["original"], self.trial.report["original"]["coverage"]
        )
        self.assertEqual(coverage["tiles"]["warmup"], timing.counts(20, 33))
        self.assertEqual(coverage["tiles"]["timed"], timing.counts(180, 254))
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"1 {s} {i}" for i in range(5) for s in ("baseline", "candidate")],
        )

    def test_read(self):
        self.assertEqual(self.local("check").returncode, 0)
        result = self.local("read")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report["reference_job"], report["smoke_job"]), (9310, 9799))
        self.assertEqual(report["quality_job"], int(JOB))
        self.assertEqual((report["checkpoints"], report["evaluations"]), (2, 10))
        self.assertEqual(report["seeds"], list(range(5)))
        (pair,) = report["pairs"]
        self.assertEqual((pair["original_job"], pair["tiles_job"]), JOBS)
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertEqual(row["delta"], row["tiles"] - row["original"])
        for private in (str(self.stage), "sha256", NAME, *zip_quality.quality.PANEL):
            self.assertNotIn(private, result.stdout.decode())

    def test_require_timing(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        report = self.trial.report
        with patch.object(self.trial, "verified", False), self.assertRaises(ValueError):
            panel.stage(out, NAME, report, self.trial)
        for delta in (
            dict(smoke_job=9712),
            dict(tiles=dict(job=timing.SMOKE)),
            dict(original=report["tiles"], tiles=report["original"]),
            dict(comparison={}),
            dict(
                original=report["original"] | {"coverage": report["tiles"]["coverage"]}
            ),
        ):
            with self.assertRaises(ValueError):
                panel.stage(out, NAME, report | delta, self.trial)
        changed = report | {
            "comparison": report["comparison"] | {"speedup": 1.2500000000000002}
        }
        with (
            patch.object(self.trial, "validate", return_value=changed),
            self.assertRaisesRegex(ValueError, "Changed timing"),
        ):
            panel.stage(out, NAME, report, self.trial)
        self.assertFalse(list(out.iterdir()))

    def test_scheduler(self):
        before = set(self.root.parent.iterdir())
        for failure in (dict(PENDING="worker-2"), *(dict(FAILED=str(j)) for j in JOBS)):
            self.assertNotEqual(self.local("submit", **failure).returncode, 0)
        self.assertEqual(before, set(self.root.parent.iterdir()))
        self.assertNotEqual(self.local("read", GPUS="2").returncode, 0)
        self.assertNotEqual(self.local("read", job="98004").returncode, 0)

    def test_control_untouched(self):
        for name in (
            "joint-seconds.json",
            "tools/prebuild.sh",
            "joint-build.json",
            "rank-5/joint-counts.json",
        ):
            path = self.control / name
            path.symlink_to("absent")
            try:
                self.assertNotEqual(self.local("check").returncode, 0)
            finally:
                path.unlink()

    def test_tamper(self):
        scores = zip_quality.folder(self.out, 1, "candidate", 4)
        for path, old, new in (
            (self.root / "submission/ids", "98002", "98001"),
            (self.root.parent / timing.UPSTREAM / "submission/ids", "9799", "9712"),
            (
                self.tiles / "rank-7/joint-counts.json",
                '"attention_joint_backward": 104',
                '"attention_joint_backward": 103',
            ),
            (self.tiles / "joint-build.json", timing.prefix.pins()["input"], "a" * 64),
            (self.tiles / "joint-seconds.json", "530.0", "531.0"),
            (self.tiles / "tools/prebuild.sh", "720", "721"),
            (self.control / "tools" / panel.ATTN, "class _Timing", "class _Missing"),
            (
                compare_runs.run_path(self.tiles) / "checkpoints/epoch.ckpt",
                "98001",
                "98002",
            ),
            (self.out / "timing.json", '"smoke_job": 9799', '"smoke_job": 9712'),
            (self.out / "result.json", JOB, "98004"),
            (scores / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(file=path), replaced(path, old, new):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
