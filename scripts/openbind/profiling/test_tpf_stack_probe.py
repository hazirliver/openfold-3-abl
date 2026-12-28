"""Exercise the synthetic stack probe, archive and both readers without Slurm."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun, tpf_stack, tpf_tri_build
from scripts.openbind.profiling import test_tpf_trimul_probe as harness
from scripts.openbind.profiling import tpf_stack_probe as probe
from scripts.openbind.profiling.test_tpf_stack import example
from scripts.openbind.profiling.test_tpf_trimul_joint_probe import temporary_text

TOOLS = Path("scripts/openbind/profiling")


class StackProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.object(harness, "probe", probe._runner),
            patch.object(harness, "example", example),
        ):
            harness.Probe.setUpClass.__func__(cls)
        (cls.snapshot / "selection").write_text("tpf-stack 768 worker-2\n")
        receipt = tpf_tri_build._receipt(tpf_stack.PINS, dict(input=0, output=0), True)
        (cls.result / "build.log").write_text(json.dumps(receipt) + "\n")

    read = harness.Probe.read

    def test_staged_protocol(self):
        self.assertNotEqual(self.pin, probe.PRIOR)
        self.assertEqual(probe.build._runner.NAME, "tpf-tri-build")
        self.assertEqual(probe.build.joint._runner.NAME, "tpf-trimul-joint")
        src = self.snapshot / TOOLS
        self.assertEqual(rerun.sha(src.parent / "turbo.py"), probe.TURBO)
        for name, digest in probe.EXTRA.items():
            self.assertEqual(rerun.sha(src / name), digest)
        self.assertEqual(
            rerun.sha(src / probe.PROBE), rerun.sha(rerun.HERE / probe.PROBE)
        )
        self.assertFalse(any(self.snapshot.rglob("*.pt")))
        self.assertFalse(any(self.snapshot.rglob("*.so")))
        self.assertEqual(self.script.count('available "$4"'), 2)
        self.assertIn("squeue -a -h -t PENDING", self.script)
        self.assertIn("sinfo -p main -N -h -t idle", self.script)
        script = (src / "hopper.sbatch").read_text()
        for part in (
            "#SBATCH --time=00:20:00",
            "#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1",
            "#SBATCH --no-requeue",
            'export OF3_TPF_TRI="$scratch"\n'
            "python -B -m scripts.openbind.profiling.tpf_tri_build --expect "
            f"{tpf_stack.PINS['input']} {tpf_stack.PINS['output']} >build.log\n"
            "python -B -m scripts.openbind.profiling.tpf_stack | tee check.log\n"
            "touch verified",
        ):
            self.assertIn(part, script)

    def test_cli(self):
        cmd = [sys.executable, "-BS", "-m", probe.__name__]
        for arg, expected in (
            ("worker-2", f"{self.pin}  hopper.sha256\ndry tpf-stack 768 worker-2"),
            ("--emit", self.reader),
        ):
            with self.subTest(arg=arg):
                out = subprocess.check_output([*cmd, arg], text=True, cwd=rerun.ROOT)
                self.assertEqual(out.rstrip(), expected.rstrip())

    def test_export(self):
        ready = self.read()
        self.assertEqual(ready.returncode, 0, ready.stderr)
        data = json.loads(ready.stdout)
        self.assertEqual(
            data,
            dict(
                job_id=9991,
                experiment=probe.NAME,
                manifest_sha256=self.pin,
                **example(),
            ),
        )
        self.assertIs(probe.validate(self.folder, data, 9991), data)
        for change in (
            dict(crop=384),
            dict(blocks=1),
            dict(job_id=9992),
            dict(text_sha256={}),
            dict(manifest_sha256=probe.PRIOR),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.validate(self.folder, data | change, 9991)
        with self.assertRaises(ValueError):
            probe.validate(self.folder, data | dict(job_id=9711), 9711)

    def test_source_guards(self):
        with patch.object(subprocess, "run", side_effect=AssertionError("command")):
            for name in (*probe.EXTRA, probe.PROBE, *probe.graph.GUARDS, "../turbo.py"):
                with (
                    self.subTest(name=name),
                    temporary_text(self.folder / name, "# changed\n"),
                    self.assertRaises(ValueError),
                ):
                    probe.run(self.folder, "worker-2", "submit")
            for node in ("worker-11", "worker-1,worker-2", "auto"):
                with self.assertRaises(ValueError):
                    probe.run(self.folder, node, "submit")

    def test_archive_guards(self):
        receipt = json.loads((self.result / "build.log").read_text())
        for path, value in (
            ("selection", "tpf-tri-build 768 worker-2\n"),
            ("results-9991/build.log", json.dumps(receipt | dict(pinned=0))),
            ("results-9991/build.log", json.dumps(receipt | dict(text_sha256={}))),
            ("results-9991/check.log", json.dumps(example() | dict(blocks=1))),
            (TOOLS / "tpf_tri_route.py", "# changed\n"),
            (TOOLS / probe.PROBE, "# changed\n"),
            (TOOLS.parent / "turbo.py", "# changed\n"),
        ):
            with self.subTest(path=path), temporary_text(self.snapshot / path, value):
                read = self.read()
                self.assertNotEqual(read.returncode, 0)
                self.assertFalse(read.stdout)


if __name__ == "__main__":
    unittest.main()
