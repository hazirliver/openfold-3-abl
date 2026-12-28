"""Exercise the private seed-43 dual reader against local, dry job scripts."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_dual_seed_pair as pair
from scripts.openbind.profiling import tpf_dual_pair as dual
from scripts.openbind.profiling import tpf_dual_seed as trial
from scripts.openbind.profiling.test_graph_depth import replaced


class Contract(unittest.TestCase):
    def test_parent_and_schedule(self):
        path = rerun.ROOT / "docs/research/profiling/hopper-20261225"
        data = pair.audit._load(path / "stack-seed43-parent.json")
        self.assertEqual(pair.audit._hash(data, canonical=True), pair.DIGEST)
        self.assertEqual(data["parent_job"], pair.PARENT)
        schedule = list(map(int, pair.audit.SCHEDULE[200:]))
        self.assertEqual(
            pair.audit._hash([[n] * 8 for n in schedule]), data["recycles_sha256"]
        )
        self.assertEqual((len(schedule), sum(schedule)), (200, 317))
        counts = dual.counts(len(schedule), sum(schedule))
        for name in ("attention", "multiplication"):
            self.assertEqual(counts[name + "_joint_forward"], 596544)
            self.assertEqual(counts[name + "_backward"], 166400)

    def test_job_order_even_with_matching_ledger(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        ledger = root / "submission/ids"
        ledger.parent.mkdir()
        with patch.object(pair, "_preflight", side_effect=AssertionError):
            for jobs in ((9835, 9836), (9837, 9836), (9836, 9836), (9836.0, 9837)):
                ledger.write_text(
                    "".join(
                        f"candidate {k} {j}\n"
                        for k, j in zip(pair.KEYS, jobs, strict=True)
                    )
                )
                with (
                    self.subTest(jobs=jobs),
                    self.assertRaisesRegex(ValueError, "original then tiles"),
                ):
                    pair.extract(root, *jobs)

    def test_postcheck_before_releasing_trial(self):
        stage = Path("/fixture")
        run = stage / "profiling/repeat-00000001/candidate/runs/control"
        reference = stage / rerun.PHASE_PROBE_REFERENCE
        calls = pair.evidence.project(pair.evidence._ARCHIVE)
        heights = [[1000 + r] * 200 for r in range(8)]
        checked = dict(heights_sha256=pair.audit._hash(heights))
        with (
            patch.object(pair, "validate_plan"),
            patch.object(pair, "inputs", return_value=checked),
            patch.object(pair.evidence, "receiver_evidence") as evidence,
            patch.object(pair.compare_runs, "load_run") as control,
            patch.object(pair, "_schedule") as schedule,
        ):
            ref = (pair.evidence._ARCHIVE, [])
            evidence.side_effect = [ref, (calls, heights)]
            pair.postcheck({}, run, reference)
            schedule.assert_called_once_with(control.return_value, reference)
            for altered in ((calls, []), (pair.evidence._ARCHIVE, heights)):
                evidence.side_effect = [ref, altered]
                with self.assertRaises(ValueError):
                    pair.postcheck({}, run, reference)
            with self.assertRaises(ValueError):
                pair.postcheck({}, run, run)


class Staged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.plan = trial._stage(cls.root, pair.PARENT, pair.DIGEST)
        # In dry mode run_pair replaces sbatch with a local shell function.
        result = subprocess.run(
            ["bash", "run_pair.sh", "dry"],
            cwd=cls.root,
            env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=45,
        )
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.folders = [
            pair.compare_runs.attempt(cls.root, "candidate", key) for key in pair.KEYS
        ]

    def private(self, code, payload=None):
        result = subprocess.run(
            [
                sys.executable,
                "-BS",
                "-c",
                "import json,sys\nfrom pathlib import Path\n"
                "from scripts.openbind.profiling import stack_dual_seed_pair as pair\n"
                "source = Path.cwd() / 'candidate/src' / pair.TOOL\n"
                "assert Path(pair.__file__).resolve() == source\n" + code,
            ],
            cwd=self.root,
            env={"PYTHONPATH": "candidate/src"},
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_private_plan(self):
        p = self.plan
        self.assertEqual(p["tpf_joint_text"], dual.prefix.pins())
        changes = [
            ("receiver_loop", False),
            ("train_seed", 42),
            ("parent_job", 8051),
            ("audit_job", 8050),
            ("audit384_job", 9634.0),
            ("seed_receipt_sha256", "0" * 64),
            ("joint_rank_sha256", "0" * 64),
            ("receiver_sha256", rerun.RECEIVER_SHA256),
            ("launcher_sha256", "0" * 64),
            ("joint_smoke_job", 9712),
            ("joint_timing_sha256", pair.original.TIMING),
            ("tpf_joint_sha256", rerun.TPF_JOINT_BUNDLE),
            ("tpf_joint_text", p["tpf_joint_text"] | {"input": "0" * 64}),
            ("jobs", p["jobs"][::-1]),
            ("expected_calls", [*p["expected_calls"], rerun.CLIP_CALL]),
            ("stop", 244),
            ("shared_prefetch", 12),
            ("manifests", p["manifests"] | {"candidate/core": "2" * 64}),
        ]
        self.private(
            """
plan = pair.audit._load(Path.cwd() / "plan.json")
pair.stage(Path.cwd(), plan)
for key, value in json.load(sys.stdin):
    try:
        pair.validate_plan(plan | {key: value})
    except ValueError:
        continue
    raise AssertionError(key)
""",
            changes,
        )

    def test_timing_modules_in_source_and_both_attempts(self):
        source = self.root / "candidate/src" / Path(pair.TOOL).parent
        for tools in (source, *(f / "tools" for f in self.folders)):
            pair._timing(tools)
            for name in ("tpf_joint_timing.py", "tpf_attn_timing.py"):
                path = tools / name
                with (
                    self.subTest(path=path),
                    replaced(path, "\n", "\n# altered\n"),
                    self.assertRaisesRegex(ValueError, "dual timing"),
                ):
                    pair._timing(tools)

    def test_control_has_no_prebuild_or_hooks(self):
        for index, folder in enumerate(self.folders):
            script = (folder / "job").read_text()
            self.assertEqual(script.count('source "$ATTEMPT/tools/prebuild.sh"'), index)
            self.assertEqual((folder / "tools/prebuild.sh").exists(), bool(index))
        self.private("""
control = pair.compare_runs.attempt(Path.cwd(), "candidate", pair.KEYS[0])
assert pair.coverage(control, "original") == dict(custom_hooks=0, custom_build=0)
for name in ("joint-build.json", "joint-seconds.json",
             "tools/prebuild.sh", "rank-2/joint-counts.json"):
    path = control / name
    path.parent.mkdir(exist_ok=True)
    path.symlink_to(control / "missing")
    try:
        pair.coverage(control, "original")
    except ValueError:
        continue
    else:
        raise AssertionError(name)
    finally:
        path.unlink()
""")
