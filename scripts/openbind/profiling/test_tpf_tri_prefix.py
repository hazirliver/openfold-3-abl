"""Use the actual private launcher with synthetic per-rank receipts."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_bias_norm_prefix as smoke
from scripts.openbind.profiling import tpf_tri_prefix as prefix


def synthetic(n):
    return dict(
        version=1,
        crop=768,
        recycles=n,
        joint=0,
        shadow=1,
        **prefix.route._counts(n, "shadow"),
    )


class TrianglePrefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        pins = prefix.pins()
        cls.enterClassContext(patch.object(prefix, "pins", return_value=pins))
        with (
            patch.object(smoke, "prefix", prefix),
            patch.object(smoke, "fixture", synthetic),
            patch.object(
                smoke,
                "PREPARE",
                smoke.PREPARE.replace("gate_check=True", "tpf_joint_check=True"),
            ),
        ):
            cls.campaign, cls.attempt, cls.run_dir = smoke.snapshot(root)
        cls.folder = root / "trial/scripts/openbind/profiling"
        cls.src = cls.campaign / "candidate/src/scripts/openbind/profiling"
        for rank in range(8):
            place = cls.attempt / f"rank-{rank}"
            (place / "bias-norm-checks.json").rename(place / "joint-checks.json")
        smoke.write(
            cls.attempt / "joint-build.json",
            prefix.builder._receipt(pins, dict(input=0, output=0), True),
        )

    def read(self, valid=True):
        with patch.object(smoke, "prefix", prefix):
            return smoke.Prefix.read(self, valid)

    def test_rehearse(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            prefix.launch(self.folder, "worker-0", "dry")
        plan, _ = json.JSONDecoder().raw_decode(out.getvalue())
        self.assertEqual(plan["manifests"]["baseline/helpers"], prefix.HELPERS)
        self.assertEqual(plan["tpf_joint_text"], prefix.pins())
        for name in ("tpf_joint_timing.py", "stack_joint_pair_rank.py"):
            self.assertFalse((self.src / name).exists())
        for name in ("trace_rank.py", "prefix.py", "suite.py", "launch.sh"):
            self.assertEqual(
                (self.src / name).read_bytes(), (prefix.rerun.HERE / name).read_bytes()
            )
        for worker in ("worker-11", "worker-0 -x", ""):
            with self.assertRaises(ValueError):
                prefix.launch(self.folder, worker, "submit")

    def test_positive(self):
        result = prefix.collect(self.read(), smoke.JOB)
        sums = result["totals"]
        self.assertEqual(sums["checked_forward"], 14976)
        self.assertEqual(sums["saved_tensors"], 314496)
        self.assertEqual(sums["input_tensors"], 179712)
        self.assertEqual(sums["stock64_backward"], 640)
        self.assertEqual(sums["joint_forward"], 0)

    def test_reject_source_and_proof_changes(self):
        for path, fn in [
            ("joint-build.json", lambda x: x.update(pinned=0)),
            ("rank-2/joint-checks.json", lambda x: x[0]["proof"].update(shadow=0)),
            (
                "rank-5/joint-checks.json",
                lambda x: x[1]["proof"].update(saved_tensors=0),
            ),
            ("rank-3/joint-checks.json", lambda x: x[3].update(proof=synthetic(1))),
            ("prefix.json", lambda x: x.update(matched=39)),
        ]:
            with self.subTest(path=path), smoke.change(self.attempt / path, fn):
                self.read(False)
        src = self.src / "tpf_joint_route.py"
        original = src.read_bytes()
        try:
            src.write_bytes(original + b"\n")
            self.read(False)
        finally:
            src.write_bytes(original)

    def test_local_gate(self):
        row = self.read()
        for bad in (
            dict(row, compiled_calls=True),
            dict(row, job=smoke.JOB + 1),
            dict(row, per_rank_update=row["per_rank_update"][:-1]),
            dict(row, build=dict(row["build"], pinned=False)),
            dict(row, extra="no"),
        ):
            with self.assertRaises(ValueError):
                prefix.collect(bad, smoke.JOB)
        row["per_rank_update"][0]["rng_checks"] = 0
        with self.assertRaises(ValueError):
            prefix.collect(row, smoke.JOB)

    def test_shims(self):
        with patch.dict("os.environ", OF3_TPF_JOINT="/private/triangle"):
            ns = {}
            exec(prefix.ADAPTERS["tpf_joint_build.py"], ns)
            pins = prefix.pins()
            with patch.object(prefix.builder, "build") as build:
                ns["build"](expected=pins)
                build.assert_called_once_with(folder="/private/triangle", expected=pins)
            ns = {}
            exec(prefix.ADAPTERS["tpf_joint_route.py"], ns)
            with (
                patch.object(ns["rerun"], "TPF_JOINT_TEXT", pins),
                patch.object(prefix.builder, "load", return_value=(1, 2)) as load,
                patch.object(prefix.route, "install") as install,
            ):
                for _ in range(5):
                    ns["install"](3, crop=768)
                load.assert_called_once_with(folder="/private/triangle", expected=pins)
                install.assert_called_with(3, 1, 2, crop=768, mode="shadow")
                self.assertEqual(install.call_count, 5)
