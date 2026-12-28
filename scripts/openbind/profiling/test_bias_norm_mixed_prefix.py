"""Exercise the one-H100 gate and all original live replay checks offline."""

import json
import tempfile
import unittest
from pathlib import Path
from textwrap import indent
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import bias_norm_mixed_prefix as prefix
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_bias_norm_live as detached
from scripts.openbind.profiling import test_bias_norm_prefix as original
from scripts.openbind.profiling.test_bias_norm_probe import example


class Replay(original.Prefix):
    @classmethod
    def setUpClass(cls):
        # Re-use the eight-rank simulation, including changed-source,
        # gradient, draw, compile and numerical rejection cases.
        adapter = SimpleNamespace(
            stage=prefix.stage,
            emit=prefix.emit,
            collect=prefix.collect,
            live=prefix.base.live,
            LIVE=prefix.LIVE,
            PINS=prefix.base.PINS,
        )
        cls.enterClassContext(patch.object(original, "prefix", adapter))
        super().setUpClass()

    def test_private_copy(self):
        source = (self.src / "bias_norm_live.py").read_text()
        self.assertIn(indent(prefix.function().rstrip(), "    "), source)
        self.assertIn("return mixed_norm(x, w, b, 1e-5)", source)
        self.assertIn('getattr(fn.backward, "_pair_grad_observer", False)', source)
        self.assertNotIn("Detached", source)
        self.assertEqual(rerun.sha(Path(prefix.base.__file__)), prefix.PREFIX)
        self.assertEqual(rerun.sha(Path(prefix.base.live.__file__)), prefix.base.LIVE)
        self.assertIn(prefix.DETACHED, Path(prefix.base.live.__file__).read_text())
        self.assertIn(prefix.base.LIVE, prefix.base.emit())
        self.assertNotIn(prefix.LIVE, prefix.base.emit())
        self.assertEqual(rerun.sha(self.src / "rerun.py"), prefix.RUNNER)
        data = self.read()
        with self.assertRaises(ValueError):
            prefix.base.collect(data, original.JOB)
        with self.assertRaises(ValueError):
            prefix.collect(dict(data, observer_sha256=prefix.base.LIVE), original.JOB)

    def test_launch_requires_screen(self):
        for action in ("check", "submit"):
            for pin in (None, "a" * 64):
                with (
                    patch.object(prefix, "SCREEN_SHA", pin),
                    patch.object(prefix, "SCREEN", self.src / "rerun.py"),
                    patch.object(prefix, "_reader") as reader,
                    self.assertRaises(ValueError),
                ):
                    prefix.launch(self.src, "worker-3", action)
                reader.assert_not_called()

    def test_accepted_screen_checks_arguments(self):
        data = probe()
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "screen.json"
            file.write_text(json.dumps(data))
            with (
                patch.object(prefix, "SCREEN", file),
                patch.object(prefix, "SCREEN_SHA", rerun.sha(file)),
                patch.object(prefix, "_reader") as reader,
            ):
                for action in ("check", "submit"):
                    prefix.launch(self.src, "worker-3", action)
                    reader.return_value.launch.assert_called_with(
                        self.src, "worker-3", action
                    )
                file.write_text(json.dumps(data) + "\n")
                with self.assertRaises(ValueError):
                    prefix.launch(self.src, "worker-3", "check")
                self.assertEqual(reader.call_count, 2)


def probe(delta=1.0):
    return dict(
        example(delta),
        experiment=prefix.mixed.NAME,
        manifest_sha256=prefix.mixed.MANIFEST,
    )


class Screen(unittest.TestCase):
    def setUp(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = temp / "screen.json"
        self.enterContext(patch.object(prefix, "SCREEN", self.path))

    def check(self, data):
        self.path.write_text(json.dumps(data, allow_nan=False))
        with patch.object(prefix, "SCREEN_SHA", rerun.sha(self.path)):
            return prefix.screen()

    def test_pinned_but_failed_or_wrong_screen(self):
        data = probe()
        self.assertEqual(self.check(data), data["job_id"])
        failed = probe(0.0)
        self.assertFalse(failed["records"][0]["screen_passed"])
        for bad in (failed, example(), data | dict(job_id=9690), data | dict(crop=384)):
            with self.assertRaises(ValueError):
                self.check(bad)
        failed["records"][0]["screen_passed"] = True
        with self.assertRaises(ValueError):
            self.check(failed)

    def test_reject_function_change(self):
        def changed(x, weight, bias, eps):
            return x

        with (
            patch.object(prefix.mixed, "mixed_norm", changed),
            self.assertRaises(ValueError),
        ):
            self.check(probe())

    @unittest.skipUnless(detached.torch, "requires CPU PyTorch")
    def test_checkpointed_upstream(self):
        def candidate(x, w, b):
            return prefix.mixed.mixed_norm(x, w, b, 1e-5)

        for n in (0, 3):
            result = detached.Graph().run_probe(candidate, n)
            self.assertEqual(result["recompute"], 2)
            self.assertEqual(result["backward"], 2)
            self.assertEqual(result["no_grad"], n * 2)
            self.assertEqual(result["different"]["bias"], 0)


if __name__ == "__main__":
    unittest.main()
