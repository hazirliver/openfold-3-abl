"""Rehearse the combined live check in a private snapshot using prior receipts."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_bias_norm_prefix as smoke
from scripts.openbind.profiling import tpf_dual_prefix as prefix


def prior():
    folder = prefix.rerun.ROOT / "docs/research/profiling/hopper-20261225"
    a, m = [
        json.loads((folder / f"tpf-{s}.json").read_bytes())
        for s in ("joint-768-live", "tri-live-768")
    ]
    return (
        dict(attention=a["build"], multiplication=m["build"]),
        [
            dict(attention=x, multiplication=y, recycles=y["recycles"])
            for x, y in zip(a["per_rank_update"], m["per_rank_update"], strict=True)
        ],
    )


class DualPrefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.enterClassContext(patch.object(prefix, "pins", return_value=prefix.pins()))
        build, calls = prior()
        rows = iter(calls)
        with (
            patch.object(smoke, "prefix", prefix),
            patch.object(smoke, "fixture", lambda _: next(rows)),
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
        smoke.write(cls.attempt / "joint-build.json", build)

    def read(self, valid=True):
        with patch.object(smoke, "prefix", prefix):
            return smoke.Prefix.read(self, valid)

    def test_plan(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            prefix.launch(self.folder, "worker-2", "dry")
        plan, _ = json.JSONDecoder().raw_decode(out.getvalue())
        self.assertEqual(plan["manifests"]["baseline/helpers"], prefix.HELPERS)
        self.assertEqual(plan["tpf_joint_text"], prefix.pins())
        for name in ("tpf_joint_timing.py", "stack_joint_pair_rank.py"):
            self.assertFalse((self.src / name).exists())
        for name in (
            "trace_rank.py",
            "prefix.py",
            "suite.py",
            "launch.sh",
            "tpf_joint_route.py",
            "tpf_joint_build.py",
            "tpf_tri_build.py",
            "tpf_tri_route.py",
        ):
            self.assertEqual(
                (self.src / name.replace("tpf_joint_", "tpf_attn_")).read_bytes(),
                (prefix.rerun.HERE / name).read_bytes(),
            )
        for worker in ("worker-11", "worker-0 -x", ""):
            with self.assertRaises(ValueError):
                prefix.launch(self.folder, worker, "submit")

    def test_positive(self):
        result = prefix.collect(self.read(), smoke.JOB)
        sums = result["totals"]
        self.assertEqual(sums["attention"]["checked_backward"], 4160)
        self.assertEqual(sums["attention"]["forward_tensors"], 44928)
        self.assertEqual(sums["multiplication"]["saved_tensors"], 314496)
        self.assertEqual(sums["multiplication"]["joint_forward"], 0)
        self.assertEqual(result["build_job"], dict(attention=9556, multiplication=9711))

    def test_reject_changed_proofs(self):
        for path, fn in [
            ("joint-build.json", lambda x: x["attention"].update(pinned=0)),
            (
                "joint-build.json",
                lambda x: x["multiplication"]["text_sha256"].update(input="0" * 64),
            ),
            (
                "rank-3/joint-checks.json",
                lambda x: x[3]["proof"]["attention"].update(checked_backward=0),
            ),
            (
                "rank-4/joint-checks.json",
                lambda x: x[4]["proof"]["multiplication"].update(saved_tensors=0),
            ),
            ("rank-5/joint-checks.json", lambda x: x[1].update(proof=x[0]["proof"])),
            ("rank-7/joint-checks.json", lambda x: x[2].update(rank=6)),
            ("prefix.json", lambda x: x.update(matched=39)),
        ]:
            with self.subTest(path=path), smoke.change(self.attempt / path, fn):
                self.read(False)
        src = self.src / "tpf_attn_route.py"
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
            dict(row, build_job=dict(prefix.CAL, attention=9556.0)),
            dict(row, per_rank_update=row["per_rank_update"][:-1]),
            dict(row, build=dict(row["build"], pinned=False)),
            dict(row, extra="no"),
        ):
            with self.assertRaises(ValueError):
                prefix.collect(bad, smoke.JOB)
        row["per_rank_update"][0]["attention"]["rng_checks"] = 0
        with self.assertRaises(ValueError):
            prefix.collect(row, smoke.JOB)
