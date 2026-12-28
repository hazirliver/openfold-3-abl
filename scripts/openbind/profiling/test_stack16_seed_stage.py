"""Inspect the isolated 16-rank CPU staging tree without executing its launchers."""

import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack16_seed_stage as builder


class AuditStage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.path = cls.root / "cpu"
        cls.path.mkdir()
        cls.digest = builder.stage(cls.path)

    def test_manifest_and_rebuild(self):
        path = self.path
        self.assertEqual(self.digest, builder.MANIFEST)
        self.assertEqual(builder.sha(path / "manifest.sha256"), self.digest)
        subprocess.run(
            ["sha256sum", "--quiet", "--strict", "-c", "manifest.sha256"],
            cwd=path,
            check=True,
        )
        repeat = self.root / "rebuild"
        repeat.mkdir()
        result = subprocess.check_output(
            [sys.executable, "-BS", builder.__file__, str(repeat)],
            cwd=self.root,
            text=True,
        )
        self.assertEqual(result.strip(), self.digest)
        self.assertEqual(
            (repeat / "manifest.sha256").read_bytes(),
            (path / "manifest.sha256").read_bytes(),
        )
        loader = path / "src/scripts/openbind/audit_loader.py"
        self.assertEqual(builder.sha(loader), builder.LOADER)
        self.assertIn('"height": int(batch["atom_mask"].shape[-1])', loader.read_text())
        self.assertEqual(list(path.rglob("*.sbatch")), [path / "audit.sbatch"])

    def test_static_submission(self):
        for script in ("audit.sbatch", "submit.sh"):
            subprocess.run(["bash", "-n", self.path / script], check=True)
        wrapper = (self.path / "submit.sh").read_text()
        self.assertEqual(wrapper.count("sbatch --"), 1)
        gates = (
            "--preflight-verified",
            "manifest.sha256",
            "sinfo -p main",
            "squeue -ah -t PENDING",
            "scontrol show hostnames",
            'unset "$var"',
            "mkdir submission.lock",
            "sbatch --",
            "> 768.id",
        )
        positions = [wrapper.index(gate) for gate in gates]
        self.assertEqual(positions, sorted(positions))
        call = wrapper.split("id=$(", 1)[1].split(")", 1)[0].replace("\\\n", " ")
        expected = (
            "sbatch --parsable -N1 -n16 --ntasks-per-node=16 -c4 --mem=400G "
            "-w $worker -p main --time=01:40:00 -J of3-cpu43-16-768 "
            "-o audit-768-%j.log audit.sbatch 768"
        )
        self.assertEqual(shlex.split(call), expected.split())

    def test_batch_guards(self):
        text = (self.path / "audit.sbatch").read_text()
        self.assertEqual(text.count("srun --"), 1)
        self.assertNotIn("sbatch ", text)
        for field in (
            "#SBATCH --ntasks=16",
            "#SBATCH --ntasks-per-node=16",
            "#SBATCH --cpus-per-task=4",
            "#SBATCH --mem=400G",
            "#SBATCH --time=01:40:00",
            "[[ $# == 1 && $1 == 768 ]]",
            "$SLURM_NTASKS:$SLURM_JOB_NUM_NODES:$SLURM_CPUS_PER_TASK == 16:1:4",
            "-z ${SLURM_JOB_GPUS:-}",
            "RUNTIME=8399 OF3_TRAIN_SEED=43 OF3_AUDIT_RANKS=16 OF3_PER_NODE=8",
            '"$OF3_AUDIT_MANIFEST" | sha256sum --quiet --strict -c -',
            'OF3_SOURCE="$PWD/src"',
            "PYTHONHASHSEED=42",
            "runs/parent-native-384-8529/runtime-8399.sha256",
            "CUDA_VISIBLE_DEVICES=''",
            "crop=768",
            'python -m scripts.openbind.audit_loader "$STAGE"',
            '"$STAGE/audit-$SLURM_JOB_ID" --epochs 2 --crop "$crop"',
        ):
            with self.subTest(field=field):
                self.assertEqual(text.count(field), 1)

    def test_snapshot_checks(self):
        empty = self.root / "empty"
        empty.mkdir()
        alias = self.root / "alias"
        alias.symlink_to(empty, target_is_directory=True)
        for path in (alias, self.path, self.root / "missing"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                builder.stage(path)
        with (
            patch.object(builder.pilot, "stage", return_value="0" * 64),
            self.assertRaisesRegex(ValueError, "Changed seed-43 pilot"),
        ):
            builder.stage(empty)
        self.assertEqual(list(empty.iterdir()), [])
        with self.assertRaises(ValueError):
            builder.adapt((self.path / "audit.sbatch").read_text())
        with (
            patch.object(builder, "SUBMIT", builder.SUBMIT + "# drift\n"),
            self.assertRaisesRegex(ValueError, "Changed CPU audit or launcher"),
        ):
            builder.stage(empty)
