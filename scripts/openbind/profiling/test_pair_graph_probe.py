"""Exercise the private graph launcher with a CPU payload and scheduler stubs."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import pair_graph_probe as probe
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_tpf_trimul_probe as harness
from scripts.openbind.profiling.test_pair_graph import example
from scripts.openbind.profiling.test_tpf_trimul_joint_probe import temporary_text

TOOLS = Path("scripts/openbind/profiling")


class GraphProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.object(harness, "probe", probe._runner),
            patch.object(harness, "example", example),
        ):
            harness.Probe.setUpClass.__func__(cls)
        (cls.snapshot / "selection").write_text("pair-graph 384 worker-2\n")

    read = harness.Probe.read

    def test_entrypoint(self):
        code = """
import json,sys
from importlib.util import find_spec
from pathlib import Path
from scripts.openbind.profiling import pair_graph, graph_dropout
source = Path(pair_graph.__file__).resolve().parents[3]
assert Path(find_spec('openfold3').origin) == source/'openfold3/__init__.py'
assert callable(graph_dropout.prepare)
print(json.dumps(pair_graph.validate(json.load(sys.stdin))))
"""
        output = subprocess.check_output(
            [sys.executable, "-BS", "-c", code],
            input=json.dumps(example()).encode(),
            cwd=self.result,
            env=dict(PYTHONPATH=str(self.snapshot)),
        )
        self.assertEqual(json.loads(output), example())

    def test_prior_and_scope(self):
        self.assertEqual(probe.prior()["parameter_gradients"], 2736)
        self.assertNotEqual(self.pin, probe.MANIFEST_9219)
        self.assertEqual(probe.original.NAME, "tpf-trimul")
        self.assertEqual(probe.joint._runner.NAME, "tpf-trimul-joint")
        src = self.snapshot / TOOLS
        self.assertEqual(
            {p.name for p in src.iterdir()},
            {"hopper_checks.py", "hopper.sbatch", *probe.FILES},
        )
        self.assertEqual(rerun.sha(src / probe.GROUPS), probe.SCRIPT)
        for path in (
            "pyproject.toml",
            "scripts/openbind/turbo.py",
            "openfold3/__init__.py",
            "openfold3/core/model/latent/pairformer.py",
            "openfold3/projects/of3_all_atom/config/model_config.py",
        ):
            self.assertTrue((self.snapshot / path).is_file())
        self.assertFalse(any(self.snapshot.rglob("*.pt")))
        batch = (src / "hopper.sbatch").read_text()
        for text in (
            "#SBATCH --time=00:15:00",
            "#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1",
            'PYTHONPATH="$src"',
            "$RUNTIME == 8399",
            "python -B -m scripts.openbind.profiling.pair_graph | tee check.log",
        ):
            self.assertIn(text, batch)
        for stale in ("trimul", "768", "capture", "00:20:00"):
            self.assertNotIn(stale, batch)
        self.assertEqual(self.script.count('available "$4"'), 2)
        self.assertIn("squeue -a -h -t PENDING", self.script)

    def test_submit_guards(self):
        # Failure must precede both rehearsal and any real command.
        with patch.object(subprocess, "run", side_effect=AssertionError("command")):
            for key in ("SCRIPT", "AGGREGATE", "MANIFEST_9219"):
                with patch.object(probe, key, "0" * 64), self.assertRaises(ValueError):
                    probe.run(self.folder, "worker-2", "submit")
            for name in (*probe.FILES, *probe.GUARDS):
                with (
                    temporary_text(self.folder / name, "# changed\n"),
                    self.assertRaises(ValueError),
                ):
                    probe.run(self.folder, "worker-2", "submit")
            for node in ("worker-11", "worker-1,worker-2", "auto", ""):
                with self.assertRaises(ValueError):
                    probe.run(self.folder, node, "submit")

    def test_local_reader(self):
        ready = self.read()
        self.assertEqual(ready.returncode, 0, ready.stderr)
        data = json.loads(ready.stdout)
        self.assertEqual(
            data,
            dict(
                job_id=9991,
                experiment="pair-graph",
                manifest_sha256=self.pin,
                **example(),
            ),
        )
        self.assertIs(probe.validate(self.folder, data, 9991), data)
        for key, value in (
            ("job_id", 9219),
            ("experiment", "pair-groups"),
            ("manifest_sha256", probe.MANIFEST_9219),
            ("crop", 768),
            ("crop", 384.0),
            ("blocks", 1),
            ("invalid", 1),
            ("changed", 1),
            ("capture_job", 8138),
            ("input_sha256", "0" * 64),
            ("records", []),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.validate(self.folder, data | {key: value}, 9991)

    def test_archive_checks(self):
        for path, value in (
            ("selection", "pair-graph 768 worker-2\n"),
            ("selection", "pair-graph 384 worker-11\n"),
            ("job.log", "NVIDIA H100 80GB HBM3, 555.32.0, 650.00 W\n"),
            ("results-9991/check.log", (json.dumps(example()) + "\n") * 2),
            ("results-9991/check.log", '{"crop":384,"crop":384,"blocks":48}\n'),
            ("results-9991/check.log", json.dumps(dict(**example(), job_id=33))),
            (TOOLS / "pair_graph.py", "# changed\n"),
            (TOOLS / "graph_dropout.py", "CROP = 768\n"),
            (TOOLS / probe.GROUPS, "# changed\n"),
        ):
            with self.subTest(path=path), temporary_text(self.snapshot / path, value):
                result = self.read()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)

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
            "sbatch": """[[ $* == *"--time=00:15:00 -w worker-2 -J of3-pair-graph"* ]]
[[ $* == *"hopper.sbatch pair-graph 384" && -z ${SBATCH_GPUS:-} ]]
echo 9991""",
        }.items():
            path = stage / name
            path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
            path.chmod(0o700)
        for idle, first, second, ok in (
            ("worker-2", "9990", "", False),
            ("worker-1", "", "", False),
            ("worker-2", "", "9990", False),
            ("worker-2", "", "", True),
        ):
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    self.script,
                    "bash",
                    stage,
                    probe.NAME,
                    "384",
                    "worker-2",
                ],
                input=self.archive,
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
            self.assertEqual(len(list(stage.glob("profiling/*/id"))), int(ok))


if __name__ == "__main__":
    unittest.main()
