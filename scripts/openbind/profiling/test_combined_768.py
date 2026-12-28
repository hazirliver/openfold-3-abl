"""Rehearse both real job scripts against a synthetic eight-rank campaign."""

import json
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import combined_768 as trial
from scripts.openbind.profiling import test_tpf_overlap_pair as baseline
from scripts.openbind.profiling.test_adds_fast import example
from scripts.openbind.profiling.test_graph_depth import write

dual = baseline.prior


def stage(root):
    return trial.stage.stage(root), trial.overlap.PREBUILD


class Combined(baseline.OverlapPair):
    @classmethod
    def setUpClass(cls):
        setup = dual.tri.PREPARE.replace(
            "receiver_pair=not probe,",
            "receiver_pair=not probe, receiver_loop=not probe,",
        )
        with (
            patch.object(baseline, "trial", SimpleNamespace(stage=stage)),
            patch.object(dual.tri, "PREPARE", setup),
        ):
            super().setUpClass()
        for attempt, run in cls.arms:
            path = run / "dispatch.json"
            calls = json.loads(path.read_bytes())
            calls.update(
                {
                    trial.rerun.INDEX_CALL: 8,
                    trial.stage.optimizer.rank.BATCH_CALL: 4,
                    trial.rerun.CLIP_CALL: 1,
                }
            )
            write(path, calls)
            for rank in range(8):
                write(
                    attempt / f"rank-{rank}/adds-counts.json",
                    [
                        dict(step=step, rank=rank, proof=example("fused"))
                        for step in range(201, 401)
                    ],
                )

    def test_scripts(self):
        with patch.multiple(baseline.trial, PLAN=trial.PLAN, HELPERS=trial.HELPERS):
            super().test_scripts()
        trial.prepare(self.tools, "worker-6")

    def test_rank_roles(self):
        with patch.object(dual, "JOBS", baseline.JOBS):
            dual.DualPair.test_staged_rank_bindings(self)

    def test_reject_dispatch_and_fusion_drift(self):
        for i, (folder, run) in enumerate(self.arms):
            key = dual.stock.pair.KEYS[i]
            for name in (
                trial.rerun.CLIP_CALL,
                trial.rerun.INDEX_CALL,
                trial.stage.optimizer.rank.BATCH_CALL,
            ):
                with (
                    self.subTest(key=key, call=name),
                    dual.change(
                        run / "dispatch.json", lambda calls, key=name: calls.pop(key)
                    ),
                ):
                    self.assertNotEqual(self.postcheck(i, key).returncode, 0)
            with dual.change(
                folder / "rank-3/adds-counts.json",
                lambda rows: rows[105]["proof"].update(recompute=23),
            ):
                self.assertNotEqual(self.postcheck(i, key).returncode, 0)
