"""Local staging, synthetic 16-rank parity and a simulated rank-15 loader."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import (
    prefetch_parity,
    rerun,
    zip16_proof,
    zip_replay,
)
from scripts.openbind.profiling.test_graph_depth import replaced, write

PROBE = rerun.HERE / "zip16_probe.sh"
MODE = "zip-wide-12-full"


def synthetic(scratch):
    (scratch / "stream").mkdir()
    for rank in range(16):
        for side in ("baseline", "candidate"):
            write(
                scratch / f"{side}-{rank}.json",
                dict(
                    rank=rank,
                    depth=12,
                    elapsed_s=500,
                    waits_s=[2] * 200,
                    worker_cpu_s=400,
                    draws=[[f"{i + 200 * rank:064x}", 3] for i in range(200)],
                    audit="e" * 64,
                    generator="a" * 64,
                    rank_peak_kib=200,
                    worker_peak_kib=100,
                    min_shm_free_bytes=1000,
                ),
            )
            for n in (20, 44, 200):
                members = n * (rank + 1) if side == "candidate" else 0
                write(
                    scratch / "stream" / f"{side}-{rank}-{n}.json",
                    dict(
                        rank=rank,
                        count=n,
                        elapsed_ns=n * 10**9,
                        cpu_ns=n * 900_000_000,
                        native_members=members,
                        native_input_bytes=members * 30,
                        native_output_bytes=members * 500,
                        native_ns=members * 5000,
                        fallback_members=0,
                        fallback_input_bytes=0,
                        fallback_output_bytes=0,
                        fallback_ns=0,
                    ),
                )


class Zip16ProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.tools = root / "tools"
        cls.tools.mkdir()
        proc = subprocess.run(
            ["bash", "-c", 'source "$1"; zip16_stage "$2"', "_", PROBE, cls.tools],
            check=True,
            capture_output=True,
            text=True,
        )
        cls.manifest = rerun.sha(cls.tools / "sha256sums")
        if cls.manifest not in proc.stdout:
            raise AssertionError("Missing private snapshot manifest")
        cls.scratch = root / "scratch"
        cls.scratch.mkdir()
        synthetic(cls.scratch)
        cls.env = dict(
            PAIR_ROOT=str(cls.tools / "snapshot"),
            STAGE=str(root),
            AUDIT_384="audit-8431",
            PARENT="parent-native-384-8433",
            OF3_TRAIN_SEED="42",
            OF3_AUDIT_RANKS="16",
            RUNTIME="8399",
            PYTHONHASHSEED="42",
            CUDA_VISIBLE_DEVICES="",
            SLURM_JOB_ID="12345",
            SLURM_NTASKS="16",
            SLURM_JOB_NUM_NODES="1",
            SLURM_CPUS_PER_TASK="4",
        )

    def compare(self, mode=MODE, **env):
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                self.tools / "prefetch_parity.py",
                mode,
                self.scratch,
                "compare",
            ],
            env=self.env | env,
            capture_output=True,
            text=True,
        )

    def test_isolated_allocation_and_dry(self):
        self.assertEqual(prefetch_parity.RANKS, 8)
        self.assertEqual(zip_replay.RANKS, range(8))
        for name in ("prefetch_parity.py", "prefetch_parity.sbatch", "zip_replay.py"):
            self.assertNotEqual(
                rerun.sha(self.tools / name), rerun.sha(rerun.HERE / name)
            )
        batch = (self.tools / "prefetch_parity.sbatch").read_text()
        for value in (
            "--nodes=1",
            "--ntasks=16",
            "--ntasks-per-node=16",
            "--cpus-per-task=4",
            "--time=01:00:00",
            "--mem=512G",
        ):
            self.assertIn(f"#SBATCH {value}\n", batch)
        self.assertNotIn("--gres", batch)
        self.assertIn("CUDA_VISIBLE_DEVICES=''", batch)
        self.assertIn("for side in baseline candidate", batch)
        self.assertIn("-N1 -n16 --ntasks-per-node=16 -c4", batch)
        self.assertEqual(batch.count("srun "), 1)
        # A CPU-only Slurm step can remove an inherited empty GPU mask.
        task = batch.split("srun ", 1)[1].splitlines()[1].strip()
        self.assertEqual(
            task,
            'env CUDA_VISIBLE_DEVICES="" python "$tools/prefetch_parity.py" '
            '"$mode" "$base" "$side"',
        )
        self.assertIn('PYTHONPATH="$pair/candidate/src:$tools"', batch)
        remote = PROBE.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        subprocess.run(["bash", "-n"], input=remote, check=True, text=True)
        self.assertLess(remote.rindex("-t idle"), remote.index("sbatch --parsable"))
        self.assertIn("AUDIT_384=audit-8431", remote)
        self.assertIn("PARENT=parent-native-384-8433", remote)
        self.assertIn("RUNTIME=8399", remote)
        proc = subprocess.run(
            ["bash", PROBE, "dry", "worker-1"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("16 ranks, 200 updates, depth 12, CPU only", proc.stdout)
        self.assertIn(self.manifest, proc.stdout)
        for args in (["other", "worker-1"], ["dry", "worker-1,worker-2"], ["dry"]):
            result = subprocess.run(["bash", PROBE, *args], capture_output=True)
            self.assertEqual(result.returncode, 2)

    def test_receipt_and_volumes(self):
        result = self.compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads(result.stdout)
        summary = zip16_proof.validate(receipt, job=12345, manifest=self.manifest)
        self.assertEqual(summary["matched_batches"], 3200)
        self.assertEqual(summary["tensors_per_arm"], 9600)
        for name, count in (("201_400", 200), ("221_244", 24), ("221_400", 180)):
            arms = receipt["stream"][name]
            self.assertEqual(
                [row["native_members"] for row in arms["candidate"]["volume_by_rank"]],
                [count * (i + 1) for i in range(16)],
            )
            self.assertEqual(arms["baseline"]["total"]["native_members"], 0)
        for private in ("generator", "draws", str(self.tools), "e" * 64):
            self.assertNotIn(private, result.stdout)

    def test_reject_wrong_environment_and_source(self):
        for change in (
            dict(mode="zip-wide-full"),
            dict(SLURM_NTASKS="8"),
            dict(SLURM_JOB_NUM_NODES="2"),
            dict(SLURM_CPUS_PER_TASK="8"),
            dict(CUDA_VISIBLE_DEVICES="0"),
            dict(OF3_AUDIT_RANKS="8"),
            dict(AUDIT_384="audit-8047"),
            dict(PARENT="parent-cueq-384-8051"),
            dict(OF3_TRAIN_SEED="43"),
            dict(RUNTIME="8400"),
        ):
            with self.subTest(change=change):
                self.assertNotEqual(self.compare(**change).returncode, 0)
        path = self.tools / "snapshot/candidate/src" / rerun.EXPERIMENTS["msa-readinto"]
        with replaced(path, "_BoundedArchive", "_OtherArchive"):
            self.assertNotEqual(self.compare().returncode, 0)

    def test_reject_wrong_draws_and_traffic(self):
        end = self.scratch / "candidate-15.json"
        volume = self.scratch / "stream/candidate-15-44.json"
        for path, before, after in (
            (end, f"{3199:064x}", "c" * 64),
            (end, "a" * 64, "b" * 64),
            (end, "e" * 64, "f" * 64),
            (end, '"depth": 12', '"depth": 8'),
            (volume, '"rank": 15', '"rank": 7'),
            (volume, '"native_members": 704', '"native_members": 0'),
        ):
            with self.subTest(before=before), replaced(path, before, after):
                self.assertNotEqual(self.compare().returncode, 0)
        extra = volume.with_name("candidate-16-44.json")
        write(extra, {})
        try:
            self.assertNotEqual(self.compare().returncode, 0)
        finally:
            extra.unlink()

    def test_rank_15_restore_sampler_and_eof(self):
        spec = importlib.util.spec_from_file_location(
            "_parity16", self.tools / "prefetch_parity.py"
        )
        p = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(p)
        p.DEPTHS = dict(baseline=12, candidate=12)
        path = Path(self.env["STAGE"]) / "audit-8431"
        path.mkdir()
        (path / "rank-00015.jsonl").write_text(
            "".join(
                json.dumps(dict(rank=15, epoch=e, batch_idx=i, datapoint_index=i))
                + "\n"
                for e in range(2)
                for i in range(200)
            )
        )
        identity = dict(
            format=1,
            rank=15,
            world_size=16,
            epoch=1,
            step=200,
            data_seed=42,
            workers=1,
            batch_size=1,
            epoch_len=3200,
            device="cuda",
        )
        state = dict(identity=identity, loader=object())
        torch = SimpleNamespace(load=Mock(return_value=state))
        config = Path(self.env["PAIR_ROOT"]) / "candidate/src"
        framework = SimpleNamespace(
            data_module=SimpleNamespace(
                __file__=config / rerun.EXPERIMENTS["prefetch-12"]
            )
        )

        class Sampler:
            rank, num_replicas, epoch_len, seed = 15, 16, 3200, 42
            datasets = [
                SimpleNamespace(datapoint_cache=SimpleNamespace(iloc=range(200)))
            ]
            set_epoch = Mock()

            def __iter__(self):
                return iter((0, i) for i in range(200))

        class Loader:
            num_workers = 1
            persistent_workers = False
            prefetch_factor = 12
            worker_init_fn = Mock()
            generator = Mock()
            sampler = Sampler()

            def __iter__(self):
                return iter(range(200))

        loader = Loader()
        original = loader.worker_init_fn
        rng = loader.generator.get_state.return_value.numpy.return_value
        rng.tobytes.return_value = b"rng"
        stub = SimpleNamespace(
            build_loader=Mock(return_value=loader),
            inspect_batch=lambda *_: {},
            __file__=self.tools / "audit_loader.py",
        )
        modules = {
            "torch": torch,
            "audit_loader": stub,
            "openfold3.core.data.framework": framework,
            "zip_replay": SimpleNamespace(install=Mock()),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.dict(
                os.environ, self.env | dict(SLURM_LOCALID="15", SLURM_PROCID="15")
            ),
            patch.object(p, "fingerprint", return_value=("c" * 64, 3)),
            patch.object(p, "worker_stats", return_value=(100, 2)),
            tempfile.TemporaryDirectory() as tmp,
        ):
            scratch = Path(tmp)
            p.run_rank("candidate", scratch, stream=True)
            stub.build_loader.assert_called_once_with(
                Path(self.env["STAGE"]), scratch / "candidate-15", 384, 15, world=16
            )
            loader.generator.set_state.assert_called_once_with(state["loader"])
            loader.sampler.set_epoch.assert_called_once_with(1)
            bound = loader.worker_init_fn.keywords
            self.assertIs(bound["original"], original)
            self.assertEqual((bound["rank"], bound["stop"]), (15, 200))
            row = json.loads((scratch / "candidate-15.json").read_bytes())
            self.assertEqual(len(row["draws"]), 200)
            identity["world_size"] = 8
            with self.assertRaisesRegex(ValueError, "replay identity"):
                p.run_rank("candidate", scratch, stream=True)
