"""Offline seed-43 replay checks with synthetic workers and a fake scheduler."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack_seed_stage, test_zip16_probe
from scripts.openbind.profiling import zip_seed_parity as parity
from scripts.openbind.profiling.test_graph_depth import replaced, write

PARENT = (
    parity.rerun.ROOT
    / "docs/research/profiling/hopper-20261225/stack-seed43-parent.json"
)


class SeedParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root = stage / "profiling/parity-AbC12345"
        cls.root.mkdir(parents=True)
        parity.build(cls.root)
        cls.scratch = stage / "draws"
        cls.scratch.mkdir()

        def eight(path, record):
            if record["rank"] < 8:
                write(path, record)

        with patch.object(test_zip16_probe, "write", eight):
            test_zip16_probe.synthetic(cls.scratch)

    def compare(self, **env):
        return subprocess.run(
            [
                sys.executable,
                "-BS",
                self.root / "prefetch_parity.py",
                "zip-wide-12-full",
                self.scratch,
                "compare",
            ],
            capture_output=True,
            text=True,
            env=dict(
                PAIR_ROOT=str(self.root / "snapshot"),
                AUDIT_384="audit-9634",
                PARENT="parent-cueq-384-9662",
                RUNTIME="8399",
                OF3_TRAIN_SEED="43",
                OF3_AUDIT_RANKS="8",
                PYTHONHASHSEED="42",
                CUDA_VISIBLE_DEVICES="",
                SLURM_JOB_ID="12345",
                SLURM_NTASKS="8",
                SLURM_JOB_NUM_NODES="1",
                SLURM_CPUS_PER_TASK="4",
            )
            | env,
        )

    def test_complete_cpu_replay(self):
        result = self.compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = parity.validate(json.loads(result.stdout), job=12345)
        self.assertEqual(data["matched_batches"], 1600)
        self.assertEqual(data["baseline"]["tensors"], 4800)
        totals = data["stream"]["221_400"]["candidate"]["volume_by_rank"]
        self.assertEqual(
            [r["native_members"] for r in totals], list(range(180, 1620, 180))
        )
        cmd = [
            sys.executable,
            "-BS",
            "-m",
            parity.__name__,
            "validate",
            self.root,
            "12345",
            "--receipt",
            "-",
        ]
        proc = subprocess.run(cmd, input=result.stdout, text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), data)
        duplicate = '{"job":12345,' + result.stdout[1:]
        proc = subprocess.run(cmd, input=duplicate, text=True, capture_output=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, "")

    def test_provenance_and_window_guards(self):
        data = json.loads(self.compare().stdout)
        for change in (
            dict(job=True),
            dict(train_seed=42),
            dict(parent_job=8051),
            dict(audit_job=8047),
            dict(ranks=16),
            dict(matched_batches=1599),
            dict(seed_receipt_sha256="f" * 64),
            dict(manifest_sha256="a" * 64),
            dict(private="field"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                parity.validate(data | change, job=12345)
        window = data["stream"]["221_400"]["candidate"]
        for row, key in (
            (data["baseline"], "tensors"),
            (window["total"], "elapsed_ns"),
            (window["volume_by_rank"][5], "native_members"),
        ):
            with patch.dict(row, {key: row[key] + 1}), self.assertRaises(ValueError):
                parity.validate(data, job=12345)

    def test_different_draw_or_generator(self):
        for field in ("e" * 64, "a" * 64, f"{1599:064x}"):
            with replaced(self.scratch / "candidate-7.json", field, "c" * 64):
                self.assertNotEqual(self.compare().returncode, 0)
        for change in (
            dict(AUDIT_384="audit-8047"),
            dict(PARENT="parent-cueq-384-8051"),
            dict(OF3_TRAIN_SEED="42"),
            dict(PYTHONHASHSEED="43"),
            dict(CUDA_VISIBLE_DEVICES="0"),
            dict(SLURM_NTASKS="16"),
        ):
            with self.subTest(change=change):
                self.assertNotEqual(self.compare(**change).returncode, 0)

    def test_staged_source_guards(self):
        with self.assertRaises(ValueError):
            parity.build(self.root)
        for name, key in (
            ("audit_loader.py", '"height": int(batch["atom_mask"].shape[-1])'),
            ("prefetch_parity.py", "loader.sampler.seed == 43"),
            ("prefetch_parity.py", "record == rows[STEPS + i]"),
            ("prefetch_parity.sbatch", "#SBATCH --time=01:00:00"),
        ):
            with (
                replaced(self.root / name, key, "changed"),
                self.assertRaises(ValueError),
            ):
                parity.verify(self.root)
        batch = (self.root / "prefetch_parity.sbatch").read_text()
        self.assertIn("-N1 -n8 --ntasks-per-node=8 -c4", batch)
        self.assertIn("#SBATCH --mem=256G", batch)
        self.assertIn("CUDA_VISIBLE_DEVICES=''", batch)
        self.assertNotIn("--gres", batch)

    def test_private_submit_and_export(self):
        stage = self.root.parents[1]
        seed = stage / "profiling/seed-sou8c36i"
        seed.mkdir()
        stack_seed_stage.stage(seed)
        self.assertEqual(
            (self.root / "audit_loader.py").read_bytes(),
            (seed / "src/scripts/openbind/audit_loader.py").read_bytes(),
        )
        (seed / "384.id").write_text("9634")
        (seed / "parent.id").write_text("9662")
        (stage / "pilot.env").write_text("STAGE=$PWD\n")
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.tar").write_text("fixture")
        commands = stage / "commands"
        commands.mkdir()
        for name, body in {
            "python3": f"""exec '{sys.executable}' -BS -c '
import sys, json, os, stack_seed_audit as audit
assert sys.argv[1] == os.environ["STAGE"]
audit.extract = lambda *args: json.load(open(os.environ["RECEIPT"]))
exec(sys.stdin.read())' "$3" """,
            "sinfo": 'echo "worker-1 ${STATE-idle}"',
            "squeue": 'echo "${PENDING-}"',
            "scontrol": 'echo "$3"',
            "sbatch": """[[ -z ${SBATCH_GPUS+x} && $PARENT == parent-cueq-384-9662 ]]
[[ $AUDIT_384 == audit-9634 && $RUNTIME == 8399 ]]
[[ $* == '--parsable -w worker-1 prefetch_parity.sbatch zip-wide-12-full' ]]
echo 12345""",
            "sacct": 'echo "12345|COMPLETED|0:0|32|1|60|256G|cpu=32${EXTRA-}"',
        }.items():
            command = commands / name
            command.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
            command.chmod(0o700)

        def invoke(action, value="worker-1", **env):
            return subprocess.run(
                ["/bin/bash", "submit.sh", action, value, parity.MANIFEST],
                cwd=self.root,
                env=dict(
                    PATH=f"{commands}:/usr/bin:/bin",
                    RECEIPT=str(PARENT),
                    SBATCH_GPUS="8",
                )
                | env,
                text=True,
                capture_output=True,
            )

        for change in (dict(PENDING="worker-1"), dict(STATE="allocated")):
            self.assertNotEqual(invoke("submit", **change).returncode, 0)
        result = invoke("check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.root / "id").exists())
        result = invoke("submit")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "12345")
        self.assertNotEqual(invoke("submit").returncode, 0)
        (self.root / "parity-12345.json").write_text(self.compare().stdout)
        self.assertNotEqual(
            invoke("export", "12345", EXTRA=",gres/gpu=1").returncode, 0
        )
        result = invoke("export", "12345")
        self.assertEqual(result.returncode, 0, result.stderr)
        parity.validate(json.loads(result.stdout), job=12345)
