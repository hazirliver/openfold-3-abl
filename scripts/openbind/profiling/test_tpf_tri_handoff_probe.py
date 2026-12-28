"""Exercise the handoff snapshot, including all 80 isolated CPU workers."""

import json
import os
import subprocess
import tempfile
import unittest
from contextlib import chdir
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.openbind import profiling
from scripts.openbind.profiling import test_tpf_tri_restore as local
from scripts.openbind.profiling import test_tpf_tri_restore_probe as old
from scripts.openbind.profiling import test_tpf_trimul_probe as base
from scripts.openbind.profiling import tpf_tri_handoff_probe as probe


def synthetic():
    row = old.synthetic()
    size = sum(row["file_bytes"].values())
    t = row["trials"]
    t.insert(2, deepcopy(t[1]) | dict(trial=3))
    t[3]["trial"] = 4
    return row | dict(
        version=2,
        stage_s=4 * row["stage_s"],
        transfers=[
            dict(write_s=0.1, read_s=row["stage_s"], bytes=size) for _ in range(4)
        ],
        execution=deepcopy(row["trials"][-1]["load"]),
        checks=[probe.adapter.COUNTS.copy() for _ in range(8)],
    )


class Handoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.object(base, "probe", probe._runner),
            patch.object(base, "example", synthetic),
        ):
            base.Probe.setUpClass.__func__(cls)
        (cls.snapshot / "selection").write_text(f"{probe.NAME} 768 worker-2\n")
        log = cls.snapshot / "job.log"
        log.write_text(log.read_text() * 8)

    read = base.Probe.read

    def setUp(self):
        cold = local.load(self.folder / "tpf_build_restore.py")
        with patch.object(profiling, "tpf_build_restore", cold, create=True):
            self.payload = local.load(self.folder / "tpf_parallel_restore.py")

    def test_report(self):
        p = self.read()
        self.assertEqual(p.returncode, 0, p.stderr)
        data = json.loads(p.stdout)
        self.assertEqual(data["manifest_sha256"], self.pin)
        self.assertNotEqual(self.pin, probe.PRIOR)
        script = (self.folder / "hopper.sbatch").read_text()
        self.assertIn("--time=00:20:00", script)
        self.assertIn("--gres=gpu:nvidia_h100_80gb_hbm3:8", script)
        self.assertIn('available "$4"', self.script)
        self.assertFalse(any(self.snapshot.rglob("*.so")))
        self.assertFalse(any(self.snapshot.rglob("*.pt")))
        report = probe.report(self.folder, data, 9991)
        for required in (
            "4/4 fit",
            "0.340 s",
            "32 outputs",
            "672 saved-state slots",
            "176 gradients",
            "0/2 full library hashes",
            "page cache",
            "| 42 | 2296 | 2266.34 | +1.31% | 212 | 8 |",
            "| 43 | 2334 | 2312.34 | +0.94% | 214 | 10 |",
        ):
            self.assertIn(required, report)

    def test_no_margin(self):
        rows = list(probe.estimates([30, 22], 22.0))
        self.assertIn("| +0.00% | 214 | never |", rows[1])
        with self.assertRaises(ValueError):
            list(probe.estimates([31, 22], 2.0))

    def test_invalid_receipts(self):
        for keys, new in (
            (("version",), 1),
            (("stage_s",), 0.21),
            (("transfers", 0, "write_s"), 0.0),
            (("transfers", 1, "bytes"), 0),
            (("transfers", 2, "read_s"), 0.2001),
            (("transfers", 3, "write_s"), 1139.0),
            (("trials", 2, "order"), ["init", "load"]),
            (("checks",), [probe.adapter.COUNTS] * 7),
            (("checks", 4, "gradients"), 21),
            (("checks", 2, "forward"), 4.0),
            (("execution", "workers", 3, "load_s"), 0.0),
            (("trials", 1, "load", "workers", 1, "check"), probe.adapter.COUNTS),
        ):
            with self.subTest(keys=keys, new=new), self.assertRaises(ValueError):
                row = parent = synthetic()
                for key in keys[:-1]:
                    parent = parent[key]
                parent[keys[-1]] = new
                self.payload.validate(row)

    def test_workers(self):
        p = self.payload
        c = p.cold
        seen = []
        proof = """
def fake_check(torch, builder, modules):
    assert builder is b and tuple(m.__name__ for m in modules)==tuple(b.NAMES.values())
    assert torch is sys.modules['torch']
    return p.COUNTS.copy()
p.check_loaded = fake_check
"""

        def spawn(command, **kw):
            seen.append(kw["env"]["CUDA_VISIBLE_DEVICES"])
            child = local.CHILD.replace("_worker()", proof + "\n_worker()")
            code = command[-1].removesuffix("; _worker()") + child
            return local.Popen([*command[:-1], code], **kw)

        def build(folder, expected, end):
            self.assertIsNone(expected)
            blobs = {k: k.encode() for k in p.PINS}
            receipt = c.builder._receipt(p.PINS, dict(input=0, output=0), True)
            blobs["manifest"] = json.dumps(
                dict(receipt=receipt, binary_sha256=c._digest(blobs))
            ).encode()
            for k, blob in blobs.items():
                path = folder / c.FILES[k]
                path.write_bytes(blob)
                path.chmod(0o400)
            return dict(file_sha256=c._digest(blobs)), 1.0

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp")))
        scratch = tmp / "scratch"
        scratch.mkdir(mode=0o700)
        out = self.folder.parents[2] / ("results-" + local.ENV["SLURM_JOB_ID"])
        out.mkdir(mode=0o700)
        with (
            patch.dict(
                os.environ, local.ENV, TMPDIR=str(tmp), OF3_TPF_RESTORE=str(scratch)
            ),
            patch.object(c, "_process", build),
            patch.object(subprocess, "Popen", spawn),
            patch.object(c, "_inspect") as inspect,
            chdir(tmp),
        ):
            with self.assertRaises(ValueError):
                p.run()
            self.assertEqual(seen, [])
            with chdir(out):
                data = p.run()
            self.assertEqual(inspect.call_count, 5)
            self.assertEqual(data["checks"], [probe.adapter.COUNTS] * 8)
            self.assertEqual(seen, list(local.DEVICES) * 10)
            self.assertNotIn(str(tmp), json.dumps(data))
            self.assertEqual(list(out.iterdir()), [])
            self.assertEqual(list(scratch.iterdir()), [])
            self.assertEqual(len(data["trials"]), 4)
