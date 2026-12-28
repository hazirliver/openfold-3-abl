"""CPU tests for the private trainer and the two offline import paths."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.openbind.profiling import tpf_tri_prefix as prefix
from scripts.openbind.profiling import tpf_tri_timing as timing
from scripts.openbind.profiling.hopper_flops import SCHEDULES
from scripts.openbind.profiling.test_tpf_tri_route import example


def run(root, script):
    subprocess.run(
        [sys.executable, "-BS", "-"],
        cwd=root,
        input=script,
        env={"OF3_TPF_JOINT": "scratch"},
        text=True,
        check=True,
    )


class Timing(unittest.TestCase):
    def stage(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        tools = root / "scripts/openbind/profiling"
        tools.mkdir(parents=True)
        for name in (
            *prefix.FILES,
            "stack_joint_pair_rank.py",
            "rerun.py",
            "nsys_panel.py",
            "nsys_report.py",
        ):
            copyfile(prefix.rerun.HERE / name, tools / name)
        for name, source in prefix.ADAPTERS.items():
            (tools / name).write_text(source)
        copyfile(timing.__file__, tools / "tpf_joint_timing.py")
        return root, tools

    def test_receipts_and_scope(self):
        for joint in (False, True):
            proof = example(mode="joint" if joint else "original")
            self.assertIs(timing.validate(proof, joint=joint), proof)
            for bad in (
                example(),
                proof | dict(rng_checks=1),
                proof | dict(shadow=False),
            ):
                with self.assertRaises(ValueError):
                    timing.validate(bad, joint=joint)
            with self.assertRaises(ValueError):
                timing.validate(proof, joint=not joint)
            with self.assertRaisesRegex(ValueError, "staged projection"):
                timing.install(object(), joint=joint)
        with patch.object(timing, "_bridge") as bridge:
            for crop, flag in ((384, True), (768.0, True), (768, 1), (768, None)):
                with self.assertRaises(ValueError):
                    timing.install(object(), crop, joint=flag)
                with self.assertRaises(ValueError):
                    timing.validate(example(mode="joint"), crop, joint=flag)
            with self.assertRaises(ValueError):
                timing.install(None, joint=False)
            bridge.assert_not_called()

    def test_staged_rank(self):
        root, tools = self.stage()
        run(
            root,
            """
from unittest.mock import patch, sentinel
from scripts.openbind.profiling import stack_joint_pair_rank as worker
from scripts.openbind.profiling import rerun, tpf_tri_build, tpf_tri_route
rerun.TPF_JOINT_TEXT = {"input": "a" * 64, "output": "b" * 64}
pair = (sentinel.input, sentinel.output)
with patch.object(tpf_tri_build, "load", return_value=pair) as load, \
     patch.object(tpf_tri_route, "install", return_value=sentinel.tracker) as setup:
    for joint, mode in ((False, "original"), (True, "joint")):
        tracker = worker.timing.install(sentinel.model, joint=joint)
        assert tracker is sentinel.tracker
        setup.assert_called_with(sentinel.model, *pair, crop=768, mode=mode)
    load.assert_called_once_with(folder="scratch", expected=rerun.TPF_JOINT_TEXT)
""",
        )
        (tools / "tpf_joint_route.py").write_text(
            "raise AssertionError('wrong adapter')"
        )
        run(
            root,
            """
from scripts.openbind.profiling import stack_joint_pair_rank as worker
for joint in (False, True):
    try:
        worker.timing.install(object(), joint=joint)
    except ValueError as error:
        assert "staged projection" in str(error)
    else:
        raise AssertionError("accepted changed adapter")
""",
        )

    def test_rank_totals_without_loader(self):
        root, tools = self.stage()
        (tools / "tpf_joint_route.py").unlink()
        fixtures = {
            arm: [example(r, mode) for r in range(4)]
            for arm, mode in (("original", "original"), ("tiles", "joint"))
        }
        script = f"""
import sys
worker.FIELDS = ("recycles", *worker.timing.route._counts(0, "joint"))
for arm, proofs in {json.dumps(fixtures)}.items():
    rows = [dict(rank=3, step=i, proof=proofs[int(r)])
            for i, r in enumerate({SCHEDULES[42]!r}, 201)]
    totals = worker.validate(rows, 3, arm)
    assert totals["recycles"] == 287
    assert totals["forward"] == 71448 and totals["stock64_forward"] == 10992
    assert totals["backward"] == 20800 and totals["stock64_backward"] == 3200
    assert totals["joint_forward"] == (71448 if arm == "tiles" else 0)
    assert totals["rng_checks"] == totals["checked_forward"] == 0
assert "torch" not in sys.modules
"""
        run(
            root,
            "from scripts.openbind.profiling import stack_joint_pair_rank as worker\n"
            + script,
        )
        run(tools, "import stack_joint_pair_rank as worker\n" + script)
