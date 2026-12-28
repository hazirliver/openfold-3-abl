"""Offline rehearsal of both staged retention roles with scheduled collection."""

import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun, zip_suffix
from scripts.openbind.profiling.test_graph_depth import replaced, write


def exercise():
    """Drive the real metric wrappers with a stub pilot, receiver and collector."""
    import os
    import sys
    from contextlib import nullcontext
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    from scripts.openbind.profiling import zip_suffix_gc_rank as entry
    from scripts.openbind.profiling import zip_worker

    path = Path(sys.argv[1])
    mode = sys.argv[2]
    clean = entry.zip_gc_clean_rank
    attempt = Path(os.environ["ATTEMPT"])
    rank = int(os.environ["SLURM_PROCID"])
    side = Path(os.environ["C"]).name
    decoder = zip_worker._config
    trainer = SimpleNamespace(
        global_step=200, world_size=8, global_rank=rank, local_rank=rank
    )
    attached, events = [], []

    class Metrics:
        observer = object()
        warmup = 20
        step = 200

        def on_fit_start(self, *args):
            pass

        def on_train_start(self, *args):
            pass

        def on_train_batch_end(self, t, *args):
            self.step += 1
            assert self.step == t.global_step
            events.append(("end", self.step))

    metrics = SimpleNamespace(UpdateMetrics=Metrics)

    def main(target):
        assert path == target and decoder(target) == (attempt, side, rank)
        assert zip_worker._config(target) == (attempt, "candidate", rank)
        callback = metrics.UpdateMetrics()
        callback.on_fit_start(trainer, None)
        callback.on_train_start(trainer, None)
        assert attached == [trainer]
        for i in range(200):
            trainer.global_step += 1
            callback.on_train_batch_end(trainer, None, None, None, i)
            if i == 31 and mode == "abort":
                raise InterruptedError

    def collect(gen):
        assert gen == 2
        events.append(("collect", trainer.global_step))
        return 0

    collector = SimpleNamespace(
        collect=collect,
        isenabled=lambda: True,
        get_threshold=lambda: (2000, 10, 10),
        garbage=[],
        get_stats=lambda: [
            {},
            {},
            {"collections": sum(k == "collect" for k, _ in events)},
        ],
    )
    receiver = SimpleNamespace(
        attach=attached.append, receipt=lambda: dict(complete=200)
    )
    with (
        patch.object(clean, "gc", collector),
        patch.object(
            clean.queue_thread, "training_prefix", return_value=nullcontext(receiver)
        ) as opened,
        patch.object(clean.queue_thread, "usage", lambda s: dict(step=s)),
        patch.object(clean.queue_thread, "check_record") as checked,
    ):
        try:
            entry.run(path, SimpleNamespace(main=main), zip_worker, metrics)
        except ValueError:
            assert mode == "reject" and not events
            opened.assert_not_called()
        except InterruptedError:
            assert mode == "abort" and events[-1] == ("end", 232)
            checked.assert_not_called()
        else:
            assert mode == "success"
            opened.assert_called_once_with(rank, count=200)
            checked.assert_called_once()
            expected = []
            for step in range(201, 401):
                if step in range(220, 401, 12):
                    expected.append(("collect", step))
                if step == 400:
                    expected.append(("collect", step))
                expected.append(("end", step))
            assert events == expected
        finally:
            assert zip_worker._config is decoder and metrics.UpdateMetrics is Metrics


class ScheduledRetention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = root = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        plan = rerun.prepare(
            root,
            "S01",
            rerun.BASE,
            1,
            zip_wide_12=True,
            zip_suffix_pair=True,
            zip_suffix_receiver=True,
            zip_suffix_gc=True,
            turbo_runtime=8399,
        )
        plan.update(nodes=1, per_node=8, train_seed=42)
        write(root / "plan.json", plan)
        for side in zip_suffix.SIDES:
            campaign = root / side
            attempt = campaign / "cueq-384-off.abcdefgh"
            attempt.mkdir()
            run = campaign / "runs/compare-cueq-384-95001"
            run.mkdir(parents=True)
            (campaign / "plan").mkdir(exist_ok=True)
            (campaign / "plan/clean-1").write_text(str(attempt))
            (attempt / "run").write_text(str(run))
            (attempt / "config").write_text("cueq 384 off 232 238 400 0")

    def invoke(self, side, mode, rank, **changes):
        campaign = self.root / side
        attempt = campaign / "cueq-384-off.abcdefgh"
        env = dict(
            os.environ,
            PYTHONPATH=str(campaign / "src"),
            PAIR_ROOT=str(self.root),
            C=str(campaign),
            RUN_KEY="clean-1",
            ATTEMPT=str(attempt),
            SLURM_JOB_ID="95001",
            SLURM_PROCID=str(rank),
            SLURM_LOCALID=str(rank),
            SLURM_NTASKS="8",
            SLURM_JOB_NUM_NODES="1",
            OF3_TRIANGLE_BACKEND="cueq",
            OF3_SHARED_GRAPH_LOOP="1",
            OF3_TRAIN_SEED="42",
            MODE="off",
            STOP="400",
            RUNTIME="8399",
            OF3_OBSERVE=str(self.root / f"observations/{side}-clean-1"),
        )
        path = campaign / "runs/compare-cueq-384-95001/runner.yaml"
        result = subprocess.run(
            [sys.executable, "-BS", "-", str(path), mode],
            cwd=self.root,
            env=env | changes,
            input=inspect.getsource(exercise) + "\nexercise()\n",
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        folder = attempt / f"rank-{rank}"
        if mode != "success":
            self.assertFalse(list(folder.glob("*.json")))
        return folder

    def test_same_clean_schedule_and_decoder(self):
        for side in zip_suffix.SIDES:
            with self.subTest(side=side):
                folder = self.invoke(side, "success", 5)
                counts = json.loads((folder / "gc-counts.json").read_bytes())
                self.assertIs(counts["scheduled"], True)
                self.assertEqual(counts["rank"], 5)
                self.assertEqual(counts["counts"][-1], [400, 17, 0, 0])
                proof = json.loads((folder / "receiver.json").read_bytes())
                self.assertEqual(proof["deliveries"], dict(complete=200))
                self.assertEqual(
                    [s["step"] for s in proof["resources"]], [201, 220, 400]
                )
                self.assertEqual(
                    json.loads((folder / "resource-check.json").read_bytes()),
                    proof["resources"],
                )

    def test_abort_restores_wrappers(self):
        self.invoke("baseline", "abort", 3)

    def test_role_and_module_guards(self):
        self.invoke("baseline", "reject", 1, OF3_OBSERVE="wrong")
        self.invoke(
            "candidate", "reject", 1, PYTHONPATH=str(self.root / "baseline/src")
        )
        self.invoke("candidate", "reject", 1, SLURM_LOCALID="0")

    def test_changed_sources(self):
        tools = self.root / "candidate/src/scripts/openbind/profiling"
        for name in (
            "zip_suffix_gc_rank.py",
            "zip_gc_clean_rank.py",
            "zip_suffix_receiver_rank.py",
            "receive_rank.py",
        ):
            path = tools / name
            self.assertFalse(path.is_symlink())
            with self.subTest(name=name), replaced(path, '"""', '\n"""'):
                self.invoke("candidate", "reject", 2)
