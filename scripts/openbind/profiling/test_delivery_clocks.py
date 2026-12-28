"""Check worker timing, ordering and reader isolation without accelerator access."""

import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import delivery_probe as probe
from scripts.openbind.profiling import delivery_stage as stage
from scripts.openbind.profiling import queue_thread


class Draws:
    def __len__(self):
        return 200

    def __getitem__(self, index):
        return self.structure(index)

    def structure(self, index):
        return index


def collate(samples):
    return {"item": samples[0]}


def begin(worker_id, *, folder):
    if worker_id:
        raise ValueError("Expected one worker")
    observer = probe.Producer(lambda: dict(native_ns=0))
    Draws.structure = observer.timed(Draws.structure, "structure")
    Draws.__getitem__ = observer.getitem(Draws.__getitem__)
    wrapper = queue_thread._Collate
    wrapper.__call__ = observer.collate(
        wrapper.__call__, lambda rows: probe._write(folder / "rows.json", rows)
    )


class Clocks(unittest.TestCase):
    def test_features_include_retries(self):
        counters = dict(native_ns=0)
        observer = probe.Producer(counters.copy)

        def read(ok):
            counters["native_ns"] += 1
            if not ok:
                raise LookupError
            return 5

        step = observer.timed(read, "msa")

        def draw():
            with self.assertRaises(LookupError):
                step(False)
            return step(True)

        result = observer.getitem(draw)()
        batch = observer.collate(queue_thread._Collate(collate), self.fail)
        self.assertEqual(batch([result]).data, {"item": 5})
        (row,) = observer.rows
        self.assertEqual(row["msa_calls"], 2)
        self.assertEqual(row["archive"], {"native_ns": 2})
        self.assertLessEqual(row["msa_ns"], row["sampled"] - row["start"])
        self.assertGreater(row["before"]["affinity"], 0)
        with self.assertRaises(ValueError):
            batch([result])

    def test_report_uses_actual_ready_timestamp_and_defers_events(self):
        wait = []
        event = SimpleNamespace(
            synchronize=lambda: wait.append(1), elapsed_time=lambda other: 0.5
        )
        c = probe.Consumer()
        c.ready = [(1, 12), (2, 25)]
        c.requests = [
            dict(ordinal=1, wait_ns=1, ready_minus_request_ns=-2, cpu_unpinned=3),
            dict(ordinal=2, wait_ns=6, ready_minus_request_ns=5, cpu_unpinned=4),
        ]
        c.transfers = [(16, 17), (27, 29)]
        c.sent = [(1, 2), (3, 4)]
        c.events = [(event, event)] * 2
        with patch.object(probe, "STEPS", 2):
            self.assertFalse(wait)
            rows = c.report()
            self.assertEqual([r["request"] for r in rows], [14, 20])
            self.assertEqual([r["received"] for r in rows], [15, 26])
            self.assertEqual(wait, [1, 1])
            c.ready.reverse()
            with self.assertRaises(ValueError):
                c.report()
            c.sent.pop()
            with self.assertRaises(ValueError):
                c.report()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires torch")
    def test_real_depth_12_forkserver(self):
        from functools import partial

        from torch.utils.data import DataLoader
        from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter as Iter

        c = probe.Consumer()
        with tempfile.TemporaryDirectory() as tmp:
            loader = DataLoader(
                Draws(),
                batch_size=1,
                num_workers=1,
                prefetch_factor=12,
                multiprocessing_context="forkserver",
                collate_fn=queue_thread._Collate(collate),
                worker_init_fn=partial(begin, folder=Path(tmp)),
            )
            with patch.object(Iter, "_try_put_index", c.submit(Iter._try_put_index)):
                iterator = iter(loader)
                self.assertEqual(len(c.sent), 12)
                received = [v.data["item"] for v in iterator]
            self.assertEqual(received, list(range(200)))
            self.assertEqual(len(c.sent), 200)
            rows = json.loads((Path(tmp) / "rows.json").read_bytes())
            self.assertEqual([r["ordinal"] for r in rows], list(range(1, 201)))
            for row, sent in zip(rows, c.sent, strict=True):
                self.assertLessEqual(sent[0], row["start"])
                self.assertLessEqual(row["start"], row["sampled"])
                self.assertLessEqual(row["sampled"], row["collate"])
                self.assertLessEqual(row["collate"], row["done"])
                self.assertEqual(row["structure_calls"], 1)


class Rehearsal(unittest.TestCase):
    def test_private_sources_and_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with patch.object(stage.retained, "adapt", stage.adapt):
                plan = stage.retained.prepare(root)
            self.assertEqual(plan["delivery_probe_sha256"], stage.PROBE)
            self.assertEqual(plan["manifests"]["candidate/core"], stage.retained.CORE)
            result = subprocess.run(
                ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            jobs = (root / "submission/ids").read_text().splitlines()
            self.assertEqual(jobs, ["baseline clean-1 100", "candidate clean-1 101"])
            source = root / "candidate/src" / stage.retained.reuse.TOOLS / stage.NAME
            source.write_text("# changed")
            with self.assertRaises(ValueError):
                stage.retained.zip_suffix.graph.sources(root, plan)
