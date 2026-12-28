"""Composition and optional device-only compile tests for the SR replay."""

import ctypes as ct
import hashlib
import itertools
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_tpf_dkv_variant as offline
from scripts.openbind.profiling import tpf_dkv_stats as joint
from scripts.openbind.profiling import tpf_dkv_variant as dkv
from scripts.openbind.profiling import tpf_tune_stats as stats


class Contract(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(joint.STOCK, stats.sr.STOCK)
        self.assertEqual(joint.STOCK, dkv.STOCK)
        self.assertEqual(joint.STATS, stats.STATS)
        self.assertEqual(joint.DKV, dkv.VARIANT)
        pins = {joint.STOCK, joint.STATS, joint.DKV, joint.VARIANT}
        self.assertEqual(len(pins), 4)
        for digest in pins:
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
        for data in (b"", bytearray(b"stock"), None, "code", b"other"):
            with self.assertRaisesRegex(ValueError, "digest"):
                joint.transform(data)
        with (
            patch.object(joint, "_generate", return_value=b"drift"),
            self.assertRaisesRegex(ValueError, "digest"),
        ):
            joint.transform(b"")

    def test_single_definition(self):
        for data in (b"", b"void k(){}\nvoid k(){}\n", b"void k(){\n}\n"):
            with self.assertRaises(ValueError):
                joint._stage(data, b"k")


@unittest.skipUnless(offline._FILE.is_file(), "Pinned TPF package unavailable")
class Pinned(unittest.TestCase):
    def setUp(self):
        self.stock = offline._FILE.read_bytes()
        self.staged = stats.transform(self.stock)
        self.products = dkv.transform(self.stock)
        self.trial = joint.transform(self.stock)

    def test_source_and_launch(self):
        self.assertEqual(hashlib.sha256(self.trial).hexdigest(), joint.VARIANT)
        self.assertEqual(self.trial.splitlines()[0], self.stock.splitlines()[0])
        # Restore 9420 by removing the helper and swapping back only stage G.
        before = joint._stage(self.stock, stats._LEAF)
        after = joint._stage(self.products, stats._LEAF)
        self.assertEqual(joint._stage(self.trial, stats._LEAF), before)
        self.assertEqual(joint._stage(self.trial, stats._VARIANT), after)
        self.assertEqual(self.trial.count(after), 1)
        restored = self.trial.replace(after, before)
        for insert in (dkv._NOTICE, dkv._helper()):
            self.assertEqual(restored.count(insert), 1)
            restored = restored.replace(insert, b"")
        self.assertTrue(restored == self.staged)
        # Keep original kernel definitions byte-for-byte, with no new
        # launch alternative in this exact-shape replay.
        start = self.stock.index(b"#include")
        stop = (
            self.stock.index(b"\n}\n", self.stock.index(b"void " + stats._LEAF + b"("))
            + 3
        )
        self.assertEqual(self.trial.count(self.stock[start:stop]), 1)
        for guard in (stats._GUARD, stats._WAVE, stats._STAGE, stats.banks.PADDED):
            self.assertEqual(self.trial.count(guard), 1)
        self.assertIn(stats._VARIANT + b"<32, true, true>\n      <<<", self.trial)
        self.assertIn(b"TORCH_CHECK(stats_waves == 4);", self.trial)
        self.assertNotIn(
            b"select_sr_leaf_launcher",
            self.trial[
                self.trial.index(b"void launch_sr(") : self.trial.index(
                    b"\n}\n", self.trial.index(b"void launch_sr(")
                )
            ],
        )

    def test_reject_modified_inputs(self):
        for data in (self.stock[:-1], self.staged, self.products, self.trial):
            with self.assertRaisesRegex(ValueError, "digest"):
                joint.transform(data)
        for helper in (stats, dkv):
            with (
                patch.object(helper, "transform", return_value=self.stock),
                self.assertRaisesRegex(ValueError, "digest"),
            ):
                joint.transform(self.stock)

    @unittest.skipUnless(
        all(
            f.is_file()
            for f in (
                offline._RTC,
                offline._INC / "cuda_bf16.h",
                offline._BIN / "ptxas",
                offline._BIN / "cuobjdump",
            )
        ),
        "Requires SM90a toolkit",
    )
    def test_offline(self):
        nv = ct.CDLL(str(offline._RTC))
        targets = [
            ",".join(t)
            for t in itertools.product(
                ("16", "32", "64"), ("true", "false"), ("true", "false")
            )
        ]
        baseline, restored = (
            offline._compile(nv, s, targets) for s in (self.stock, self.trial)
        )
        self.assertEqual(baseline.count(b".entry "), 12)
        self.assertTrue(baseline == restored, "Original SR specialization changed")

        # Reuse the same NVRTC harness. Select the extra leaf with its
        # actual symbol, keeping the source and all compiler options intact.
        register = nv.nvrtcAddNameExpression
        target = stats._VARIANT + b"<32,true,true>"

        def select(handle, name):
            self.assertEqual(name, stats._LEAF + b"<32,true,true>")
            return register(handle, target)

        with (
            patch.object(nv, "nvrtcAddNameExpression", select),
            tempfile.TemporaryDirectory() as tmp,
        ):
            ptx = Path(tmp) / "joint.ptx"
            cubin = ptx.with_suffix(".cubin")
            text = offline._compile(nv, self.trial, [offline._TARGET])
            self.assertEqual(text.count(b".entry "), 1)
            self.assertIn(stats._VARIANT + b"ILi32ELb1ELb1EE", text)
            ptx.write_bytes(text)
            result = subprocess.run(
                [offline._BIN / "ptxas", "-arch=sm_90a", "-v", ptx, "-o", cubin],
                text=True,
                capture_output=True,
                check=True,
                timeout=30,
            )
            self.assertNotIn("warning", result.stderr.lower())
            self.assertIn("2048 bytes smem", result.stderr)
            self.assertLessEqual(
                int(re.search(r"Used (\d+) registers", result.stderr)[1]), 128
            )
            sass = subprocess.check_output(
                [offline._BIN / "cuobjdump", "--dump-sass", cubin],
                text=True,
                timeout=30,
            )
            self.assertEqual(sass.count("HGMMA.64x32x16.F32.BF16"), 16)
            self.assertEqual(sass.count("HMMA.16816.F32.BF16"), 16)
            self.assertEqual(sass.count("LDSM.16.MT88.2"), 16)
            self.assertEqual(sass.count("LDSM.16.M88.4"), 4)
            groups = re.findall(
                r"WARPGROUP.ARRIVE(.*?)WARPGROUP.DEPBAR.LE \w+, 0x0", sass, re.S
            )
            self.assertEqual([g.count("HGMMA") for g in groups], [4] * 4)
            self.assertEqual([g.count(".tnspB") for g in groups], [0, 4, 0, 4])
