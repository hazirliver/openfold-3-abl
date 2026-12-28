"""Offline checks for both indexing archives, readers and placement."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_checks, rerun
from scripts.openbind.profiling import index_batch_probe as probe
from scripts.openbind.profiling.test_tpf_trimul_joint_probe import temporary_text

TOOLS = Path("scripts/openbind/profiling")


def examples():
    arms = ["stock", "candidate"]
    times = dict(stock=2.0, candidate=1.0)
    return [
        dict(
            scope="synthetic group indexing",
            tokens=768,
            device=hopper_checks.GPU,
            torch=hopper_checks.TORCH,
            simulated=False,
            layout=layout,
            rows=8832,
            multiple_choices=192,
            exact=True,
            inputs_unchanged=True,
            rng_equal=True,
            dispatch=dict(helper=2, fallback=0 if layout == "sorted" else 2),
            samples=[
                dict(order=arms[::-1] if i % 2 else arms, wall_ms=times, warmup=i < 2)
                for i in range(10)
            ],
            median_wall_ms=times,
            median_paired_speedup=2.0,
            median_saved_ms=1.0,
        )
        for layout in ("sorted", "unsorted")
    ]


def lines(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


class Probe(unittest.TestCase):
    def test_384_profile(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        folder = probe.stage(root / "checkout", crop=384)
        self.assertEqual(rerun.sha(folder / probe.SCRIPT), probe.CHECK)
        self.assertEqual(rerun.sha(folder / probe.PATCH), probe.BATCH)
        self.assertEqual(rerun.sha(folder / probe.READER), probe.original.CHECKS)
        self.assertNotEqual(probe.MANIFEST, probe.MANIFEST_384)
        self.assertIn("$2 == 384", (folder / "hopper.sbatch").read_text())
        shell = (folder / "hopper_probe.sh").read_text()
        self.assertIn("$3 == 384", shell)
        local = shell.split("if [[ $action == dry ]];", 1)[0] + 'tar czf "$5" .\n'
        tar = root / "384.tar.gz"
        cmd = probe._cmd(folder, "worker-2", "dry", crop=384)
        subprocess.run(
            ["bash", "-c", local, *cmd[1:], tar], capture_output=True, check=True
        )
        snapshot = root / "pilot"
        snapshot.mkdir()
        subprocess.run(["tar", "xzf", tar], cwd=snapshot, check=True)
        self.assertEqual(rerun.sha(snapshot / "hopper.sha256"), probe.MANIFEST_384)
        (snapshot / "selection").write_text("group-index 384 worker-2\n")
        (snapshot / "id").write_text("9991\n")
        (snapshot / "job.log").write_text(f"{hopper_checks.GPU}, 555.32.0, 700.00 W\n")
        out = snapshot / "results-9991"
        out.mkdir()
        (out / "verified").touch()
        rows = [dict(x, tokens=384, rows=4416, multiple_choices=96) for x in examples()]
        (out / "check.log").write_text(lines(rows))
        reader = probe.emit(folder, crop=384)
        args = [sys.executable, "-BS", "-", out.name]
        value = json.loads(
            subprocess.check_output(args, input=reader, cwd=snapshot, text=True)
        )
        self.assertEqual(value["records"], rows)
        self.assertIs(probe.validate(folder, value, 9991, crop=384), value)
        (out / "check.log").write_text(lines(examples()))
        wrong = subprocess.run(
            args, input=reader, cwd=snapshot, capture_output=True, text=True
        )
        self.assertNotEqual(wrong.returncode, 0)
        self.assertEqual(wrong.stdout, "")
        for invalid in (768, 384.0, True, 640):
            with self.assertRaises(ValueError):
                probe.manifest(folder, crop=invalid)
        with self.assertRaises(ValueError):
            probe.validate(self.folder, value, 9991, crop=384)

    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        folder = cls.folder = probe.stage(root / "checkout")
        cls.reader = probe.emit(folder)
        cmd = probe._cmd(folder, "worker-2", "dry")
        script = (folder / "hopper_probe.sh").read_text()
        cls.remote = script.split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        # Save the exact dry snapshot with no SSH or real scheduler commands.
        local = script.split("if [[ $action == dry ]];", 1)[0] + 'tar czf "$5" .\n'
        tar = root / "dry.tar.gz"
        subprocess.run(
            ["bash", "-c", local, *cmd[1:], tar], check=True, capture_output=True
        )
        cls.archive = tar.read_bytes()
        snapshot = cls.snapshot = root / "snapshot"
        snapshot.mkdir()
        subprocess.run(["tar", "xzf", tar], cwd=snapshot, check=True)
        (snapshot / "id").write_text("9991\n")
        (snapshot / "selection").write_text("group-index 768 worker-2\n")
        (snapshot / "job.log").write_text(f"{hopper_checks.GPU}, 555.32.0, 700.00 W\n")
        result = cls.result = snapshot / "results-9991"
        result.mkdir()
        (result / "check.log").write_text(lines(examples()))
        (result / "verified").touch()

    def read(self):
        return subprocess.run(
            [sys.executable, "-BS", "-", self.result.name],
            cwd=self.snapshot,
            input=self.reader,
            capture_output=True,
            text=True,
        )

    def test_snapshot(self):
        src = self.snapshot / TOOLS
        self.assertEqual(
            {p.name for p in src.iterdir()},
            {"hopper.sbatch", probe.PATCH, probe.SCRIPT},
        )
        self.assertEqual(rerun.sha(src / probe.PATCH), probe.BATCH)
        self.assertEqual(rerun.sha(rerun.HERE / probe.PATCH), rerun.INDEX_PATCH)
        stock = self.snapshot / rerun.EXPERIMENTS["group-index"]
        self.assertEqual(rerun.sha(stock), rerun.INDEX_FILES[0])
        self.assertEqual(
            (src / probe.SCRIPT).read_text(),
            (rerun.HERE / probe.SCRIPT).read_text().replace("384", "768"),
        )
        old = (rerun.HERE / probe.READER).read_text()
        block = old[old.index("def group_index(") : old.index("def pair_swiglu(")]
        scaled = (
            block.replace("384", "768").replace("4416", "8832").replace("=96", "=192")
        )
        self.assertEqual(
            (self.folder / probe.READER).read_text(), old.replace(block, scaled)
        )
        self.assertNotEqual(probe.MANIFEST, probe.OLD)
        self.assertEqual(rerun.sha(self.snapshot / "hopper.sha256"), probe.MANIFEST)
        batch = (src / "hopper.sbatch").read_text()
        self.assertIn('profiling.check_group_index --hopper --tokens "$2"', batch)
        self.assertIn("#SBATCH --time=00:15:00", batch)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", batch)

    @unittest.skipUnless(find_spec("torch") and find_spec("biotite"), "Needs OpenFold3")
    def test_exact_cpu(self):
        code = """
from scripts.openbind.profiling import check_group_index as check
check.torch.set_num_threads(2)
candidate = check.candidate()
assert hasattr(candidate, "_checked_index_batch")
assert not hasattr(check.stock, "_split_ordered_groups")
for layout, fallback in (("sorted",0), ("unsorted",2)):
    row = check.run(candidate, 768, layout, False)
    assert row["simulated"] and row["exact"] and "samples" not in row
    assert row["inputs_unchanged"] and row["rng_equal"]
    assert (row["rows"], row["multiple_choices"]) == (8832, 192)
    assert row["dispatch"] == dict(helper=2, fallback=fallback)
"""
        cache = self.enterContext(tempfile.TemporaryDirectory())
        subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=self.snapshot,
            check=True,
            env=dict(
                os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH="", XDG_CACHE_HOME=cache
            ),
            timeout=120,
        )

    def test_readers(self):
        result = self.read()
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = dict(
            job_id=9991,
            experiment="group-index",
            crop=768,
            records=examples(),
            manifest_sha256=probe.MANIFEST,
        )
        self.assertEqual(json.loads(result.stdout), expected)
        self.assertIs(probe.validate(self.folder, expected, 9991), expected)
        # Check individual data failures against the verified snapshot digest.
        with patch.object(probe, "manifest", return_value=probe.MANIFEST):
            for change in (
                dict(crop=384),
                dict(crop=768.0),
                dict(job_id=9992),
                dict(manifest_sha256=probe.OLD),
                dict(capture_job=9155),
                dict(records=examples()[::-1]),
            ):
                with self.assertRaises(ValueError):
                    probe.validate(self.folder, expected | change, 9991)
            for change in (
                dict(tokens=384),
                dict(rows=4416),
                dict(multiple_choices=96),
                dict(exact=1),
                dict(inputs_unchanged=False),
                dict(rng_equal=False),
                dict(dispatch=dict(helper=2, fallback=0)),
                dict(median_saved_ms=0),
                dict(median_paired_speedup=1),
                dict(simulated=True),
            ):
                rows = examples()
                rows[1].update(change)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    probe.validate(self.folder, expected | dict(records=rows), 9991)

    def test_tamper(self):
        for path, value in (
            ("selection", "group-index 384 worker-2"),
            ("selection", "group-index 768 worker-11"),
            ("job.log", f"{hopper_checks.GPU}, 555.32.0, 650.00 W\n"),
            ("results-9991/check.log", lines(examples()[:1])),
            (
                "results-9991/check.log",
                lines(examples()).replace('"exact": true', '"exact": false'),
            ),
            (TOOLS / probe.PATCH, (rerun.HERE / probe.PATCH).read_text()),
        ):
            with self.subTest(path=path), temporary_text(self.snapshot / path, value):
                result = self.read()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(str(self.snapshot), result.stderr)
        with patch.object(subprocess, "run", side_effect=AssertionError("command")):
            for name in ("hopper_probe.sh", probe.PATCH, probe.READER):
                with (
                    temporary_text(self.folder / name, "# changed"),
                    self.assertRaises(ValueError),
                ):
                    probe.run(self.folder, "worker-2", "submit")
            for worker in ("worker-11", "worker-1,worker-2", "auto"):
                with self.assertRaises(ValueError):
                    probe.run(self.folder, worker, "submit")

    def test_placement(self):
        stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        (stage / "pilot.env").write_text('STAGE="$PWD"\n')
        (stage / "profiling").mkdir()
        env = stage / "env"
        env.mkdir()
        for name in ("runtime-8399.tar", "runtime-8399.sha256", "installed-8399.txt"):
            (env / name).write_text("turbopairformer==0.1.3.post1\n")
        for name, body in {
            "sinfo": 'echo "$IDLE gpu:nvidia_h100_80gb_hbm3:8"',
            "squeue": """[[ $* == *"PENDING -w worker-2"* ]]
if [[ -f selection ]]; then echo "$SECOND"; else echo "$FIRST"; fi""",
            "sbatch": """[[ $* == *"--time=00:15:00 -w worker-2 -J of3-group-index"* ]]
[[ $* == *"hopper.sbatch group-index 768" && -z ${SBATCH_GPUS:-} ]]
echo 9991""",
        }.items():
            path = stage / name
            path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
            path.chmod(0o700)
        for action, idle, first, second, ok in (
            ("check", "worker-2", "", "", True),
            ("check", "worker-1", "", "", False),
            ("submit", "worker-2", "9990", "", False),
            ("submit", "worker-1", "", "", False),
            ("submit", "worker-2", "", "9990", False),
            ("submit", "worker-2", "", "", True),
        ):
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    self.remote,
                    "bash",
                    stage,
                    "group-index",
                    "768",
                    "worker-2",
                    action,
                    probe.MANIFEST,
                ],
                input=self.archive if action == "submit" else b"",
                env=dict(
                    PATH=f"{stage}:/usr/bin:/bin",
                    SBATCH_GPUS="8",
                    IDLE=idle,
                    FIRST=first,
                    SECOND=second,
                ),
                capture_output=True,
            )
            self.assertEqual(result.returncode == 0, ok, result.stderr)
            if action == "check":
                self.assertFalse(list((stage / "profiling").iterdir()))
            self.assertEqual(
                len(list(stage.glob("profiling/*/id"))), int(ok and action == "submit")
            )
