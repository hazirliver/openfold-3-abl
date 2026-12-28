"""Local scratch and dependency-free tests of the save timing boundaries."""

import io
import json
import os
import stat
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from importlib.util import find_spec
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from scripts.openbind.profiling import rank_clock as rc
from scripts.openbind.profiling import rank_clock_save as rs
from scripts.openbind.profiling.test_rank_clock import example as fit


def example(clock=None, size=4096):
    if clock is None:
        clock = fit(stop=10)
    details = clock["details_ns"]
    write_end = 5 + details["write"]
    return rs.validate(
        dict(
            version=1,
            bytes=size,
            same_device=0,
            serialize_start_ns=1,
            serialize_end_ns=2,
            serialize_ns=1,
            write_start_ns=3,
            write_end_ns=write_end,
            stat_start_ns=write_end + 1,
            stat_end_ns=write_end + 2,
            commit_start_ns=write_end + 3,
            commit_end_ns=write_end + 5 + details["commit"],
            write_ns=details["write"],
            commit_ns=details["commit"],
            save_ns=clock["phases_ns"]["save"],
        ),
        clock,
    )


@contextmanager
def scope(opener, trainer):
    # Mirror the existing timer hooks, so both real and fake strategies
    # exercise the dump anchor and the unmodified inner detail timers.
    with ExitStack() as stack:
        clock = rc._Clock(stack, 0, 10)
        clock.hook(trainer.strategy, "barrier", "save", "save_barrier")
        clock.hook(trainer._checkpoint_connector, "dump_checkpoint", after="dump")
        for method in rc.DETAILS["save"]:
            clock.hook(opener, method, detail=method)
        with rs.observe(clock, opener) as probe:
            yield probe, clock


def receipt(clock):
    row = fit(stop=10)
    row["phases_ns"].update(clock.phases)
    row["details_ns"].update(clock.details)
    row["elapsed_ns"] = sum(row["phases_ns"].values())
    return row


def driver(calls):
    return SimpleNamespace(
        strategy=SimpleNamespace(barrier=lambda *a: calls.append("barrier")),
        _checkpoint_connector=SimpleNamespace(
            dump_checkpoint=lambda *a: {"private": 10}
        ),
        profiler=SimpleNamespace(profile=lambda *a: nullcontext()),
        model=object(),
    )


class SaveTests(unittest.TestCase):
    def observe_fake(self, fault=None):
        calls = []
        trainer = driver(calls)
        obj = b"private payload"

        def serialize(state, f):
            calls.append("serialize")
            f.write(obj)

        class File:
            path = "private/step.ckpt"
            temp = "scratch/private"

            def write(self, data):
                calls.append("write")
                return len(data) - int(fault == "short")

            def commit(self):
                calls.append("commit")
                if fault == "commit":
                    raise OSError("original error")

        torch = SimpleNamespace(save=serialize)
        original = File.write, File.commit, torch.save
        tmp = SimpleNamespace(st_dev=97, st_mode=stat.S_IFREG, st_size=len(obj))
        dest = SimpleNamespace(st_dev=933, st_mode=stat.S_IFDIR)
        if fault == "size":
            tmp.st_size += 1
        if fault == "same":
            dest.st_dev = tmp.st_dev
        metadata = Mock(side_effect=OSError if fault == "stat" else [tmp, dest])
        try:
            with (
                patch.dict(sys.modules, torch=torch),
                patch.object(rs, "os", SimpleNamespace(path=os.path, stat=metadata)),
                patch.object(rc, "perf_counter_ns", side_effect=count(10**15, 7)),
                scope(File, trainer) as (probe, clock),
            ):
                state = trainer._checkpoint_connector.dump_checkpoint()
                f = io.BytesIO()
                torch.save(state, f)
                if fault == "duplicate":
                    torch.save(state, io.BytesIO())
                file = File()
                file.write(f.getvalue())
                if fault != "missing":
                    (File() if fault == "other" else file).commit()
                trainer.strategy.barrier()
        finally:
            self.assertEqual((File.write, File.commit, torch.save), original)
        if fault not in ("stat", "missing"):
            self.assertEqual(
                metadata.call_args_list, [call(File.temp), call("private")]
            )
        self.assertEqual(calls[-1], "barrier")
        return probe.receipt, receipt(clock), calls

    def test_exact_offsets_and_inner_details(self):
        for fault, device in ((None, 0), ("same", 1)):
            row, clock, calls = self.observe_fake(fault)
            self.assertEqual(calls, ["serialize", "write", "commit", "barrier"])
            self.assertIs(rs.validate(row, clock), row)
            self.assertEqual(row["same_device"], device)
            self.assertEqual(row["bytes"], len(b"private payload"))
            self.assertEqual(
                [row[name] for name in rs.BOUNDARIES],
                [7, 14, 21, 42, 49, 56, 63, 84],
            )
            self.assertEqual(row["save_ns"], 91)
            self.assertEqual(row["write_ns"], 7)
            self.assertEqual(row["commit_ns"], 7)
            self.assertNotIn("private", json.dumps(row))
            self.assertTrue(all(type(n) is int and n < 100 for n in row.values()))

    def test_evidence_failure_does_not_skip_barrier(self):
        for failure in ("stat", "short", "size", "missing", "duplicate", "other"):
            with self.subTest(failure=failure):
                row, clock, calls = self.observe_fake(failure)
                self.assertIsNone(row)
                self.assertEqual(calls.count("commit"), int(failure != "missing"))
                with self.assertRaises(ValueError):
                    rs.validate(row, clock)

    def test_original_error_and_cleanup(self):
        with self.assertRaisesRegex(OSError, "original error"):
            self.observe_fake("commit")

    def test_strict_boundaries_and_clock_binding(self):
        for stop in (10, 400):
            clock = fit(stop=stop)
            row = example(clock)
            with self.assertRaises(ValueError):
                rs.validate(row, fit(rank=1, stop=stop))
            for change in (
                dict(version=True),
                dict(extra=1),
                dict(bytes=0),
                dict(bytes="private"),
                dict(same_device=False),
                dict(same_device=2),
                dict(serialize_start_ns=-1),
                dict(serialize_ns=2),
                dict(write_ns=row["write_ns"] - 1),
                dict(write_end_ns=row["write_end_ns"] - 3),
                dict(stat_start_ns=row["write_end_ns"] - 1),
                dict(stat_end_ns=row["commit_start_ns"] + 1),
                dict(commit_ns=row["commit_ns"] - 1),
                dict(commit_end_ns=row["save_ns"] + 1),
                dict(save_ns=row["save_ns"] + 1),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    rs.validate({**row, **change}, clock)
            for field in row:
                with self.assertRaises(ValueError):
                    rs.validate({k: v for k, v in row.items() if k != field}, clock)

    @unittest.skipUnless(find_spec("pytorch_lightning"), "optional Lightning runtime")
    def test_installed_lightning_save(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, XDG_CACHE_HOME=tmp, MPLCONFIGDIR=tmp),
            patch.object(tempfile, "tempdir", tmp),
        ):
            import torch
            from fsspec.implementations.local import LocalFileOpener
            from lightning_fabric.plugins.io.torch_io import TorchCheckpointIO
            from pytorch_lightning import Trainer, __version__

            self.assertEqual(__version__, "2.6.1")
            target = Path(tmp) / "private" / "synthetic.ckpt"
            calls = []
            trainer = driver(calls)
            trainer.strategy.save_checkpoint = TorchCheckpointIO().save_checkpoint
            original = torch.save, LocalFileOpener.write, LocalFileOpener.commit
            with scope(LocalFileOpener, trainer) as (probe, clock):
                Trainer.save_checkpoint(trainer, str(target))
            row = rs.validate(probe.receipt, receipt(clock))
            self.assertEqual(
                original, (torch.save, LocalFileOpener.write, LocalFileOpener.commit)
            )
            self.assertEqual(calls, ["barrier"])
            self.assertEqual(row["bytes"], target.stat().st_size)
            self.assertEqual(row["same_device"], 1)
            self.assertNotIn("private", json.dumps(row))
            self.assertEqual(torch.load(target, weights_only=True), {"private": 10})


if __name__ == "__main__":
    unittest.main()
