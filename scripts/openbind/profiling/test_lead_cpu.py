"""Offline guards, fake 16×200 receipts and a tiny optional CPU IPC integration."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import lead_cpu as lead
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip16_probe import synthetic

PROBE = lead.HERE / "lead_cpu.sh"


class ClockTest(unittest.TestCase):
    def test_deadlines_ignore_misses(self):
        class Iterator:
            _rcvd_idx = 0

            def __next__(self):
                self._rcvd_idx += 1
                return next(ready), {}

        ready = iter([10, 245, 249, 301])
        pace = lead.Pace([100] * 4)
        pace.started, pace.iterator = 1, Iterator()
        # Deadline 110 is missed and the draw arrives at 245. Next deadline
        # stays at 210, so no sleep. The following request still targets 310.
        with (
            patch.object(
                lead,
                "perf_counter_ns",
                side_effect=[
                    3,
                    11,
                    20,
                    111,
                    246,
                    248,
                    250,
                    255,
                    310,
                    311,
                ],
            ),
            patch.object(lead, "sleep") as sleep,
        ):
            for i in range(4):
                self.assertEqual(pace.fetch(i), {})
        self.assertEqual(pace.startup, 9)
        self.assertEqual(
            pace.rows,
            [
                [100, 0, 0, 1],
                [100, 135, 1, 135],
                [100, 39, 38, 2],
                [100, -9, 0, 1],
            ],
        )
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list], [90e-9, 55e-9]
        )
        with self.assertRaisesRegex(ValueError, "order"):
            pace.fetch(2)

    def test_ipc_error_wakes_consumer(self):
        source, target = lead.Queue(), lead.Queue()
        source.put((1, {}))
        lead.Pace([1])._pump(source, target)
        index, failure = target.get_nowait()
        self.assertEqual(index, 0)
        self.assertIsInstance(failure, ValueError)

    def test_time_reference(self):
        reference = lead.schedule()
        self.assertEqual(len(reference), 16)
        self.assertEqual(
            sum(lag > 0 for rank in reference for _, lag, _ in rank[20:]), 16
        )
        for rank in reference:
            self.assertEqual(len(rank), 200)
            self.assertTrue(29e9 < rank[0][0] < 30e9)
            self.assertTrue(118e9 < sum(row[0] for row in rank[:20]) < 120e9)


class LeadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.tools = root / "tools"
        cls.tools.mkdir()
        proc = subprocess.run(
            ["bash", "-c", 'source "$1"; lead_cpu_stage "$2"', "_", PROBE, cls.tools],
            capture_output=True,
            text=True,
            check=True,
        )
        cls.manifest = lead.sha(cls.tools / "sha256sums")
        if cls.manifest not in proc.stdout:
            raise AssertionError("No pinned staging manifest")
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
            SLURM_JOB_ID="123",
            SLURM_NTASKS="16",
            SLURM_JOB_NUM_NODES="1",
            SLURM_CPUS_PER_TASK="4",
        )
        cls.scratch = root / "scratch"
        cls.scratch.mkdir()
        synthetic(cls.scratch)
        for side, depth in lead.DEPTHS.items():
            for r, reference in enumerate(lead.schedule()):
                path = cls.scratch / f"{side}-{r}.json"
                raw = json.loads(path.read_bytes())
                count, extra = divmod(lead.TENSORS, 3200)
                for i, token in enumerate(raw["draws"]):
                    token[1] = count + int(200 * r + i < extra)
                rows = [
                    [span, 0 if not i else -100, 0, 42]
                    for i, (span, _, _) in enumerate(reference)
                ]
                if side == "baseline" and r == 9:
                    rows[21][1] = 13
                raw.update(
                    depth=depth,
                    waits_s=[42e-9] * 200,
                    pace=dict(startup_ns=550, rows=rows, max_fds=3500, fd_limit=65536),
                )
                write(path, raw)

    def compare(self, **env):
        return subprocess.run(
            [
                sys.executable,
                "-BS",
                self.tools / "lead_cpu.py",
                "compare",
                self.scratch,
            ],
            capture_output=True,
            text=True,
            env=self.env | env,
        )

    def test_staging(self):
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "sha256sums"], cwd=self.tools, check=True
        )
        for bad in ("zip_stream.py", "zip_replay.py", "archive_cost.py"):
            self.assertFalse((self.tools / bad).exists())
        shell = (self.tools / "lead_cpu.sbatch").read_text()
        for arg in (
            "--nodes=1",
            "--ntasks=16",
            "--ntasks-per-node=16",
            "--cpus-per-task=4",
            "--time=01:00:00",
            "--mem=512G",
        ):
            self.assertIn(f"#SBATCH {arg}\n", shell)
        self.assertNotIn("--gres", shell)
        self.assertIn('env CUDA_VISIBLE_DEVICES=""', shell)
        self.assertIn("for side in baseline candidate", shell)
        self.assertIn('python -BS "$tools/lead_cpu.py" compare', shell)
        remote = PROBE.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        subprocess.run(["bash", "-n"], input=remote, check=True, text=True)
        self.assertLess(remote.rindex("-t idle"), remote.index("sbatch --parsable"))
        for args in (["dry"], ["other", "worker-1"], ["dry", "worker-1,worker-2"]):
            self.assertEqual(
                subprocess.run(["bash", PROBE, *args], capture_output=True).returncode,
                2,
            )

    def test_evidence(self):
        proc = self.compare()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        row = json.loads(proc.stdout)
        summary = lead.validate(row, job=123, manifest=self.manifest)
        self.assertEqual(row["matched_batches"], 3200)
        self.assertEqual(row["matched_generators"], 16)
        self.assertEqual(summary["baseline"]["timed"]["historical_hits"], 1)
        self.assertEqual(summary["candidate"]["timed"]["late"], 0)
        self.assertEqual(
            summary["candidate"]["timed"]["sum_step_max_wait_ns"], 180 * 42
        )
        for private in ("draws", "e" * 64, "a" * 64, str(self.scratch), "rank-15"):
            self.assertNotIn(private, proc.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.json"
            write(path, row)
            rechecked = subprocess.check_output(
                [
                    sys.executable,
                    "-BS",
                    lead.__file__,
                    path,
                    "--job",
                    "123",
                    "--manifest",
                    self.manifest,
                ]
            )
            self.assertEqual(json.loads(rechecked), summary)

    def test_wide_overlap_keeps_both_depths_fixed(self):
        from scripts.openbind.profiling.test_zip_overlap_worker import (
            synthetic as overlap_receipts,
        )

        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        tools, scratch = root / "tools", root / "scratch"
        tools.mkdir()
        scratch.mkdir()
        subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; lead_cpu_stage "$2" --overlap',
                "_",
                PROBE,
                tools,
            ],
            check=True,
            capture_output=True,
        )
        digest = lead.sha(tools / "sha256sums")
        self.assertNotEqual(digest, self.manifest)
        cmd = [sys.executable, "-BS", tools / "lead_cpu.py", "compare", scratch]
        env = self.env | {"PAIR_ROOT": str(tools / "snapshot")}
        for side in lead.DEPTHS:
            for rank in range(16):
                path = self.scratch / f"{side}-{rank}.json"
                write(
                    scratch / path.name, json.loads(path.read_bytes()) | {"depth": 12}
                )
        # Omitting the flag or the worker measurements must not pass.
        for args in (cmd, [*cmd, "--overlap"]):
            self.assertNotEqual(
                subprocess.run(args, env=env, capture_output=True).returncode, 0
            )
        overlap_receipts(scratch)
        row = json.loads(subprocess.check_output([*cmd, "--overlap"], env=env))
        summary = lead.validate(row, job=123, manifest=digest, overlap=True)
        self.assertIn("overlap", summary)
        with self.assertRaises(ValueError):
            lead.validate(row, job=123, manifest=digest)
        row["candidate"]["depth"] = 16
        with self.assertRaises(ValueError):
            lead.validate(row, job=123, manifest=digest, overlap=True)

    def test_reject_inputs(self):
        for name, bad in [
            ("SLURM_NTASKS", "8"),
            ("SLURM_JOB_NUM_NODES", "2"),
            ("RUNTIME", "8400"),
            ("CUDA_VISIBLE_DEVICES", "0"),
            ("SLURM_JOB_GPUS", "0"),
            ("PARENT", "parent-native-384-8051"),
            ("AUDIT_384", "audit-8047"),
            ("PYTHONHASHSEED", "43"),
        ]:
            with self.subTest(name=name):
                self.assertNotEqual(self.compare(**{name: bad}).returncode, 0)
        reader = (
            self.tools / "snapshot/candidate/src/openfold3/core/data/io/sequence/msa.py"
        )
        for path, old, new in [
            (reader, "_BoundedArchive", "Changed"),
            (self.tools / lead.TRACE, "9516", "9517"),
        ]:
            with replaced(path, old, new):
                self.assertNotEqual(self.compare().returncode, 0)

    def test_reject_nonidentical_or_inconsistent(self):
        path = self.scratch / "candidate-15.json"
        for old, new in [
            (f"{3199:064x}", "c" * 64),
            ("a" * 64, "b" * 64),
            ("e" * 64, "c" * 64),
            ('"depth": 16', '"depth": 12'),
            ('"startup_ns": 550', '"startup_ns": 0'),
            ('"max_fds": 3500', '"max_fds": 65536'),
        ]:
            with self.subTest(old=old), replaced(path, old, new):
                self.assertNotEqual(self.compare().returncode, 0)
        raw = json.loads(self.compare().stdout)
        seq = raw["candidate"]["ranks"][0]
        for i, k, x in [
            (1, 0, 42),
            (1, 1, 44),
            (2, 2, -1),
            (2, 3, False),
            (15, 1, -200_000_000_000),
        ]:
            previous = seq[i][k]
            seq[i][k] = x
            with self.assertRaises(ValueError):
                lead.validate(raw, job=123, manifest=self.manifest)
            seq[i][k] = previous
        for job, sha in [(123, "f" * 64), (124, self.manifest)]:
            with self.assertRaises(ValueError):
                lead.validate(raw, job=job, manifest=sha)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional torch CPU test")
    def test_synthetic_forkserver_order_and_generators(self):
        import torch

        spec = importlib.util.spec_from_file_location(
            "_paced", self.tools / "prefetch_parity.py"
        )
        p = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(p)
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
        replay = path.parent / "runs" / self.env["PARENT"] / "replay/epoch-00001"
        replay.mkdir(parents=True)
        state = dict(
            identity=dict(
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
            ),
            loader=torch.Generator().manual_seed(56).get_state(),
        )
        torch.save(state, replay / "rank-00015.pt")

        class Sampler:
            rank, num_replicas, epoch_len, seed = 15, 16, 3200, 42
            datasets = [
                SimpleNamespace(datapoint_cache=SimpleNamespace(iloc=range(200)))
            ]

            def set_epoch(self, epoch):
                if epoch != 1:
                    raise AssertionError("Wrong epoch")

            def __iter__(self):
                return iter((0, i) for i in range(200))

            def __len__(self):
                return 200

        def build_loader(stage, work, crop, rank, world):
            self.assertEqual((crop, rank, world), (384, 15, 16))
            return torch.utils.data.DataLoader(
                {(0, i): {"n": i} for i in range(200)},
                num_workers=1,
                prefetch_factor=12,
                multiprocessing_context="forkserver",
                generator=torch.Generator(),
                sampler=Sampler(),
                batch_size=1,
            )

        seen = []
        audit = SimpleNamespace(
            __file__=self.tools / "audit_loader.py",
            build_loader=build_loader,
            inspect_batch=lambda batch, index, crop: (
                seen.append(batch["n"].item()) or {}
            ),
        )
        framework = SimpleNamespace(
            data_module=SimpleNamespace(
                __file__=self.tools
                / "snapshot/candidate/src/openfold3/core/data/framework/data_module.py"
            )
        )
        with (
            patch.dict(
                sys.modules,
                {"audit_loader": audit, "openfold3.core.data.framework": framework},
            ),
            patch.dict(
                os.environ, self.env | dict(SLURM_PROCID="15", SLURM_LOCALID="15")
            ),
            tempfile.TemporaryDirectory() as tmp,
        ):
            for side in lead.DEPTHS:
                pace = lead.Pace([10_000] * 200)
                try:
                    p.run_rank(side, Path(tmp), pace)
                except PermissionError:
                    if pace.iterator is None:
                        self.skipTest("Local forkserver sockets unavailable")
                    raise
                finally:
                    pace.close()
                self.assertFalse(pace.thread.is_alive())
            rows = [
                json.loads((Path(tmp) / f"{s}-15.json").read_bytes())
                for s in lead.DEPTHS
            ]
            self.assertEqual([r["depth"] for r in rows], [12, 16])
            self.assertEqual(rows[0]["generator"], rows[1]["generator"])
            self.assertEqual(rows[0]["draws"], rows[1]["draws"])
            self.assertEqual(seen, list(range(200)) * 2)
