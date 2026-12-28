"""Portable synthetic checks of the serial interpreter protocol and reader."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import check_compile_restart as probe


def example():
    """Successful, synthetic receipt for offline roundtrips with no Torch install."""
    runs = []
    for i, (arm, root) in enumerate(probe.ORDER):
        warm = arm == "reuse"
        counts = probe.counts({})
        if warm:
            counts.update(fx_hit=2, aot_hit=1)
        else:
            counts.update(fx_miss=2, aot_miss=1, aot_saved=1)
        first = (400.0 if warm else 58300.0) + i
        checks = [
            dict(
                atoms=n,
                masked=n == 73,
                calls=32,
                graphs=1,
                within_tolerance=True,
                rng_equal=True,
                stock_exact=True,
                loss_l2=0.0,
                loss_max_abs=0.0,
                grad_l2=0.0 if n == 73 else 1e-6,
                grad_max_abs=0.0,
            )
            for n in (4401, 4401, 4364, 73)
        ]
        runs.append(
            dict(
                arm=arm,
                root=root,
                files_before=int(warm),
                files_after=1,
                first_counts=counts,
                later_counts=probe.counts({}),
                process_ms=first + 8000.0,
                setup_ms=5432.0,
                bind_ms=31.0,
                first=dict(
                    forward_ms=first - 50,
                    backward_ms=50.0,
                    wall_ms=first,
                    extra_peak_mib=2048.0,
                ),
                repeat=dict(
                    forward_ms=16.0,
                    backward_ms=38.0,
                    wall_ms=54.0,
                    extra_peak_mib=2048.0,
                ),
                checks=checks,
            )
        )
    return dict(**probe.metadata(), runs=runs, summary=probe.summary(runs))


class RestartReader(unittest.TestCase):
    def test_roundtrip(self):
        row = probe.validate(json.loads(json.dumps(example())))
        self.assertEqual(row["summary"]["cache_result"], "confirmed")
        self.assertEqual(row["summary"]["mean_excess_saved_ms"], 57900.0)
        self.assertEqual(
            [p["first_saved_ms"] for p in row["summary"]["pairs"]],
            [57899.0, 57901.0],
        )

    def test_promote_only_full_hits_with_matching_cold_misses(self):
        for run, phase, changes in (
            (0, "first_counts", dict(aot_saved=0)),
            (1, "first_counts", dict(fx_miss=1)),
            (2, "first_counts", dict(aot_hit=0, aot_guard_miss=1)),
            (3, "first_counts", dict(fx_hit=1, fx_miss=1)),
            (3, "later_counts", dict(fx_miss=1)),
            (4, "first_counts", dict(fx_bypass=1)),
        ):
            row = example()
            row["runs"][run][phase].update(changes)
            with self.assertRaises(ValueError):
                probe.validate(row)
            row["summary"] = probe.summary(row["runs"])
            self.assertEqual(probe.validate(row)["summary"]["cache_result"], "mixed")

    def test_miss_unsupported_bypass(self):
        for changes, verdict in (
            (dict(fx_miss=2), "miss"),
            ({}, "unsupported"),
            (dict(aot_bypass=1, fx_bypass=1), "unsupported"),
        ):
            row = example()
            for r in row["runs"]:
                r["first_counts"] = dict(probe.counts({}), **changes)
            row["summary"] = probe.summary(row["runs"])
            self.assertEqual(probe.validate(row)["summary"]["cache_result"], verdict)

    def test_bad_evidence(self):
        for change in (
            lambda r: r.update(root="C"),
            lambda r: r.update(files_before=0),
            lambda r: r.update(files_after=2),
            lambda r: r.update(process_ms=1.0),
            lambda r: r.update(pid=44),
            lambda r: r["first_counts"].update(fx_hit=True),
            lambda r: r["later_counts"].update(aot_hit=-1),
            lambda r: r["first"].update(wall_ms=1.0),
            lambda r: r["repeat"].update(extra_peak_mib=float("nan")),
            lambda r: r["checks"][0].update(calls=31),
            lambda r: r["checks"][1].update(graphs=True),
            lambda r: r["checks"][1].update(grad_l2=2e-5),
            lambda r: r["checks"][1].update(stock_exact=False),
            lambda r: r["checks"][2].update(atoms=4401),
            lambda r: r["checks"][2].update(rng_equal=False),
            lambda r: r["checks"][3].update(loss_max_abs=1e-10),
        ):
            row = example()
            change(row["runs"][2])
            with self.assertRaises(ValueError):
                probe.validate(row)

    def test_order_summary_and_schema(self):
        for mutate in (
            lambda r: r["runs"].pop(),
            lambda r: r["runs"].reverse(),
            lambda r: r.update(version=True),
            lambda r: r.update(same_gpu=False),
            lambda r: r["summary"].update(mean_excess_saved_ms=123.0),
            lambda r: r["summary"]["pairs"][0].update(repeat_saved_ms=1.0),
        ):
            row = example()
            mutate(row)
            with self.assertRaises(ValueError):
                probe.validate(row)

    def test_counter_names_and_deltas(self):
        before = probe.counts({"aot_autograd": {"autograd_cache_hit": 2}})
        after = probe.counts(
            {
                "aot_autograd": {
                    "autograd_cache_hit": 3,
                    "autograd_cache_guard_miss": 1,
                },
                "inductor": {"fxgraph_cache_hit": 2, "unrelated": 9},
            }
        )
        self.assertEqual(
            probe.difference(before, after),
            dict(probe.counts({}), aot_hit=1, aot_guard_miss=1, fx_hit=2),
        )


class RestartRunner(unittest.TestCase):
    def fake(self, command, *, env, cwd, **kwargs):
        i = len(self.cache)
        self.assertEqual(command[-4:], ["--hopper", "--atoms", "4401", "--child"])
        self.assertTrue(kwargs["check"])
        self.assertEqual(kwargs["stdout"], subprocess.PIPE)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(env["PYTHONHASHSEED"], "42")
        self.assertEqual(env["TORCHINDUCTOR_COMPILE_THREADS"], "2")
        self.assertEqual(env["TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE"], "0")
        self.assertEqual(env["CUDA_CACHE_DISABLE"], "1")
        self.assertNotIn("TRITON_CACHE_MANAGER", env)
        self.assertNotIn("TRITON_REMOTE_CACHE_BACKEND", env)
        self.assertNotIn("TORCHINDUCTOR_FORCE_DISABLE_CACHES", env)
        self.assertNotIn("OUTSIDE", repr(env))
        self.assertTrue(cwd.is_relative_to(self.scratch))
        self.assertEqual(str(cwd), env["HOME"])
        self.assertEqual(str(cwd), env["TMPDIR"])
        compiler = Path(env["TORCHINDUCTOR_CACHE_DIR"])
        triton = Path(env["TRITON_CACHE_DIR"])
        self.assertEqual(compiler.parent, triton.parent)
        self.assertEqual(compiler.parent.parent, cwd.parent)
        self.cache.append(compiler)
        compiler.mkdir(exist_ok=True)
        (compiler / "stub").touch()
        result = self.rows[i]
        for k in ("arm", "root", "files_before", "files_after", "process_ms"):
            result.pop(k)
        result.update(pid=i + 10, gpu="same", fixture="same")
        if self.drift and i == 2:
            result[self.drift] = 10 if self.drift == "pid" else "different"
        return SimpleNamespace(stdout=json.dumps(result))

    def run_mock(self, scratch, drift=None):
        self.drift, self.scratch, self.cache = drift, Path(scratch), []
        self.rows = example()["runs"]
        env = dict(
            TMPDIR=scratch,
            CUDA_VISIBLE_DEVICES="2",
            TRITON_CACHE_MANAGER="OUTSIDE",
            TRITON_REMOTE_CACHE_BACKEND="OUTSIDE",
            TORCHINDUCTOR_CACHE_DIR="OUTSIDE",
            TORCHINDUCTOR_FORCE_DISABLE_CACHES="1",
            PYTHONPATH="OUTSIDE",
        )
        with (
            patch.dict(os.environ, env),
            patch.object(subprocess, "run", side_effect=self.fake),
            patch.object(
                probe, "perf_counter", side_effect=map(float, range(0, 1000, 100))
            ),
        ):
            return probe.measure()

    def test_isolated_seed_empty_reuse_order_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = self.run_mock(tmp)
            self.assertEqual(row["summary"]["cache_result"], "confirmed")
            seed, left, first, second, right = self.cache
            self.assertEqual(seed, first)
            self.assertEqual(first, second)
            self.assertEqual(len({seed, left, right}), 3)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            self.assertNotIn(tmp, json.dumps(row))

    def test_reject_changed_device_input_or_interpreter_and_clean_up(self):
        for key in ("gpu", "fixture", "pid"):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    self.run_mock(tmp, key)
                self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
