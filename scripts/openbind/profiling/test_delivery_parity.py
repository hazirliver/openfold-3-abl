"""Stage synthetic archived jobs, then exercise CPU-only queue delivery."""

import importlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import delivery_parity as probe
from scripts.openbind.profiling import prefetch_parity, rerun
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import (
    example,
    first,
    simulated_cuda,
    worker_init,
)
from scripts.openbind.profiling.test_zip_receive import arm
from scripts.openbind.summarize import load_run


class SyntheticArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        stage = base / "stage"
        root = cls.root = stage / "profiling/repeat-private1"
        root.mkdir(parents=True)
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("synthetic")
        parent = stage / "runs/parent-cueq-384-8051"
        (parent / "metrics").mkdir(parents=True)
        (parent / "replay/epoch-00001").mkdir(parents=True)
        (parent / "runner.yaml").write_text("data_seed: 42\n")
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        plan = rerun.prepare(
            root,
            "S01",
            rerun.BASE,
            1,
            zip_wide_12=True,
            zip_receiver_pair=True,
            turbo_runtime=8399,
        )
        write(root / "plan.json", plan | dict(nodes=1, per_node=8, train_seed=42))
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "candidate clean-1 9360\ncandidate clean-2 9361\n"
        )
        staged = cls.tools = base / "tools"
        staged.mkdir()
        for source in (
            rerun.HERE / "delivery_parity.py",
            rerun.HERE / "prefetch_parity.py",
            rerun.HERE.parent / "audit_loader.py",
        ):
            shutil.copy(source, staged)
        archived = {
            name: arm(root, f"clean-{i}", job, 4)
            for i, (name, job) in enumerate(probe.JOBS.items(), 1)
        }
        (stage / "audit-8047").mkdir()
        for rank in range(8):
            audit, replay = probe.paths(stage, rank)
            replay.write_text("synthetic")
            rows = [
                json.loads(s)
                for s in (archived["sync"][1] / "metrics" / audit.name)
                .read_text()
                .splitlines()
            ]
            for row in rows:
                row["step"] -= 200
                row["epoch"] = 0
            (parent / "metrics" / audit.name).write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            audit.write_text(
                "".join(
                    json.dumps(
                        dict(
                            rank=rank,
                            epoch=i // 200,
                            batch_idx=i % 200,
                            datapoint_index=8 * i + rank,
                            pdb_id=["example"],
                            preferred_chain_or_interface=["A"],
                            tokens=384,
                            valid_tokens=301,
                            crop_sha256="f" * 64,
                        )
                    )
                    + "\n"
                    for i in range(400)
                )
            )
        write(parent / "summary.json", load_run(parent)[0])
        cls.env = dict(
            os.environ,
            STAGE=str(stage),
            PAIR_ROOT=str(root),
            AUDIT_384="audit-8047",
            PARENT=parent.name,
            OF3_AUDIT_RANKS="8",
            PYTHONHASHSEED="42",
            OF3_TRAIN_SEED="42",
            RUNTIME="8399",
            SLURM_JOB_ID="99999",
            PYTHONPATH=os.pathsep.join((str(root / "candidate/src"), str(staged))),
        )
        cls.scratch = base / "scratch"
        cls.scratch.mkdir()
        initial = cls.execute("preflight")
        if initial.returncode:
            raise AssertionError(initial.stderr)
        stamp = json.loads((cls.scratch / "preflight.json").read_bytes())
        for mode, side in probe.SIDES.items():
            for folder in ("zip-stream", "zip-rss"):
                shutil.copytree(
                    archived[mode][0] / folder,
                    cls.scratch / mode / folder,
                    dirs_exist_ok=True,
                )
            for rank in range(8):
                audit, replay = stamp["files"][rank]
                write(
                    cls.scratch / f"{side}-{rank}.json",
                    dict(
                        rank=rank,
                        depth=12,
                        draws=[[f"{i + 1:064x}", 4] for i in range(200)],
                        audit=audit,
                        replay=replay,
                        generator="b" * 64,
                        main_rng_unchanged=True,
                        deliveries=None
                        if mode == "sync"
                        else dict(example(200), prefetch=12),
                        rank_peak_kib=200,
                        worker_peak_kib=100,
                        min_shm_free_bytes=1000,
                    ),
                )

    @classmethod
    def execute(cls, mode="compare"):
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                cls.tools / "delivery_parity.py",
                mode,
                cls.scratch,
            ],
            cwd=cls.scratch,
            env=cls.env,
            text=True,
            capture_output=True,
        )

    def test_anonymous_parity(self):
        status = self.execute()
        self.assertEqual(status.returncode, 0, status.stderr)
        data = json.loads(status.stdout)
        self.assertEqual(data["matched_batches"], 1600)
        self.assertEqual(data["different_batches"], 0)
        self.assertEqual(data["tensors_per_arm"], 6400)
        self.assertEqual(data["matched_loader_generators"], 8)
        self.assertEqual(data["matched_worker_windows_per_arm"], 24)
        for forbidden in ("private", "example", "sha256", str(self.root), "b" * 64):
            self.assertNotIn(forbidden, status.stdout)

    def test_changed_rank_evidence(self):
        last = self.scratch / "candidate-7.json"
        for old, new in (
            (f"{200:064x}", "c" * 64),
            ("b" * 64, "d" * 64),
            ('"ordinal": 200', '"ordinal": 199'),
            ('"cpu_unpinned": 4', '"cpu_unpinned": 3'),
            ('"main_rng_unchanged": true', '"main_rng_unchanged": false'),
        ):
            with self.subTest(change=new), replaced(last, old, new):
                status = self.execute()
                self.assertNotEqual(status.returncode, 0)
                self.assertFalse(status.stdout)
                self.assertNotIn(str(self.root), status.stderr)

    def test_reject_changed_sources_or_wrong_job(self):
        for file, old, new in (
            (self.root / "submission/ids", "9360", "9337"),
            (self.tools / "audit_loader.py", "import yaml", "import wrong"),
            (
                self.root / "candidate/src/scripts/openbind/profiling/queue_thread.py",
                "prefetch=12",
                "prefetch=8",
            ),
        ):
            with self.subTest(file=file.name), replaced(file, old, new):
                self.assertNotEqual(self.execute().returncode, 0)

    def test_wrong_worker_order(self):
        base = self.scratch / "receive/zip-stream"
        first_path, second = (
            base / "candidate-1-200.json",
            base / "candidate-7-200.json",
        )
        a, b = (json.loads(p.read_bytes()) for p in (first_path, second))
        key = "native_output_bytes"
        with (
            replaced(first_path, str(a[key]), str(a[key] - 1)),
            replaced(second, str(b[key]), str(b[key] + 1)),
        ):
            self.assertNotEqual(self.execute().returncode, 0)


class Tiny:
    def __len__(self):
        return 200

    def __getitem__(self, index):
        import numpy as np
        import torch

        x = torch.rand(4)
        return dict(
            token_mask=torch.ones((1, 384)),
            nested=[x, x[:2], torch.tensor(index)],
            draw=(random.random(), float(np.random.random())),
        )


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
    "Requires PyTorch and NumPy",
)
class DeliveryTest(unittest.TestCase):
    def test_forkserver_with_real_receiver_on_cpu(self):
        import numpy as np
        import torch

        if not str(torch.__version__).startswith(
            "2.10."
        ) or not sys.platform.startswith("linux"):
            self.skipTest("Linux PyTorch 2.10 only")
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        shutil.copy(rerun.HERE / "queue_thread.py", tmp)
        subprocess.run(
            ["git", "apply", rerun.HERE / "receiver-384.patch"], cwd=tmp, check=True
        )
        self.assertEqual(probe.sha(tmp / "queue_thread.py"), rerun.ZIP_RECEIVER_SHA256)
        self.enterContext(patch.object(sys, "path", [str(tmp), *sys.path]))
        patched = importlib.import_module("queue_thread")
        self.addCleanup(sys.modules.pop, "queue_thread")
        self.enterContext(patch.object(probe, "queue_thread", patched))
        alg, keys, pos, cached, value = np.random.get_state()
        with (
            simulated_cuda() as (rng, device, pin),
            patch.object(torch.cuda, "set_rng_state"),
        ):
            state = dict(
                python=random.getstate(),
                numpy=(alg, keys.tolist(), pos, cached, value),
                cpu=torch.get_rng_state(),
                cuda=rng,
                loader=torch.Generator().manual_seed(42).get_state(),
            )
            saved = []
            final = None
            for threaded in (False, True):
                loader = torch.utils.data.DataLoader(
                    Tiny(),
                    batch_size=1,
                    num_workers=1,
                    prefetch_factor=12,
                    collate_fn=first,
                    worker_init_fn=worker_init,
                    generator=torch.Generator().set_state(state["loader"]),
                    multiprocessing_context="forkserver",
                    timeout=30,
                )
                fingerprints = []

                def visit(i, batch, count, fingerprints=fingerprints):
                    self.assertEqual(i, len(fingerprints))
                    self.assertEqual(count, 4)
                    fingerprints.append(prefetch_parity.fingerprint(batch))

                result = probe.consume(loader, state, threaded, visit)
                if threaded:
                    patched.validate(result, 200)
                    self.assertEqual(fingerprints, saved)
                    self.assertTrue(torch.equal(loader.generator.get_state(), final))
                else:
                    self.assertIsNone(result)
                    saved = fingerprints
                    final = loader.generator.get_state()
            device.assert_called_once_with(0)
            pin.assert_not_called()
