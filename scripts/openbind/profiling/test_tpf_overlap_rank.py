"""Exercise the staged entrypoints without starting a compiler or scheduler."""

import inspect
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import tpf_overlap_rank as rank
from scripts.openbind.profiling.test_tpf_concurrent_build import ENV
from scripts.openbind.profiling.test_tpf_dual_timing import example


def _entrypoints():
    import os
    import sys
    import unittest
    from pathlib import Path
    from unittest.mock import patch

    from scripts.openbind.profiling import stack_joint_pair as pair
    from scripts.openbind.profiling import tpf_concurrent_gate as gate

    build = gate.build
    assert build._payload().__name__.endswith("tpf_concurrent_payload")
    assert "torch" not in sys.modules and gate.BUILD_LIMIT == 360
    pilot = Path("scripts/openbind/pilot.sbatch").read_text()
    body = pilot.split("/bin/bash -ec '")[1].split("' ob0")[0]
    assert body.replace("pilot_rank.py", "profiling/" + pair.ENTRY) == gate.BODY
    config = str(Path(os.environ["C"]) / "runs/compare-turbo-768-10041/runner.yaml")
    command = [*gate.ARGS, gate.BODY, "ob0", config]
    reject = unittest.TestCase().assertRaises
    with (
        patch.object(pair, "validate_plan") as validate,
        patch.object(gate, "coordinate") as coordinate,
        patch.object(build, "run") as run,
    ):
        for module, args in [(build, []), (gate, ["concurrent", *command])]:
            sys.argv = ["module", *args]
            module.main()
            for change in (
                dict(RUN_KEY="candidate-smoke"),
                dict(RUN_KEY="candidate-joint-original"),
                dict(STOP="205"),
                dict(MODE="markers"),
                dict(OF3_TRAIN_SEED="43"),
            ):
                with patch.dict(os.environ, change), reject(ValueError):
                    module.main()
        sys.argv[-3] = 'exec bash "$ATTEMPT/tools/rank.sh" "$1"'
        with reject(ValueError):
            gate.main()
        run.assert_called_once()
        coordinate.assert_called_once()
        assert validate.call_count == 2
        assert coordinate.call_args.args[:3] == ("concurrent", command, 10041)
        assert gate.MODES == ("concurrent",)


def _callbacks():
    import json
    import os
    import runpy
    import sys
    import time
    from pathlib import Path
    from types import SimpleNamespace as Obj
    from unittest.mock import patch

    from scripts import openbind
    from scripts.openbind.profiling import receive_rank, stack_joint_pair
    from scripts.openbind.profiling import tpf_concurrent_gate as gate
    from scripts.openbind.profiling import tpf_joint_timing as timing

    attempt = Path(os.environ["ATTEMPT"])
    proof = json.loads(sys.argv[1])
    config = sys.argv[1] = str(Path((attempt / "run").read_text()) / "runner.yaml")
    events = []
    stamps = []
    now = time.monotonic_ns

    def stamp():
        stamps.append(len(events))
        return now()

    class Metrics:
        def on_train_epoch_start(self, trainer, module):
            events.append("epoch")

        def on_train_batch_start(self, trainer, module, batch, i):
            self.microbatches = [dict(batch_idx=i, tokens=768, recycles=1)]

        def on_train_batch_end(self, trainer, module, outputs, batch, i):
            self.step = trainer.global_step

    def receive(path, rank, key, directory, metrics, pilot, queue):
        assert str(path) == config and rank == 2 and key == "candidate-receive"
        directory.mkdir()
        assert not (attempt / "joint-build.json").exists()
        if os.environ["RUN_KEY"] == "candidate-joint-original":
            assert metrics.UpdateMetrics is Metrics
            return
        trainer = Obj(
            world_size=8,
            global_rank=rank,
            global_step=200,
            strategy=Obj(barrier=lambda: events.append("barrier")),
        )
        module = Obj(model=object())
        callback = metrics.UpdateMetrics()
        gate._signal(os.environ["SIGNAL"]).touch()
        callback.on_train_epoch_start(trainer, module)
        for i in range(200):
            callback.on_train_batch_start(trainer, module, None, i)
            trainer.global_step += 1
            callback.on_train_batch_end(trainer, module, None, None, i)

    def install(*args, **kwargs):
        events.append("install")
        return Obj(close=lambda: proof, remove=lambda: None)

    metrics = Obj(UpdateMetrics=Metrics)
    with (
        patch.multiple(openbind, metrics=metrics, pilot_rank=None, create=True),
        patch.object(stack_joint_pair, "validate_plan"),
        patch.object(receive_rank, "run", receive),
        patch.object(time, "monotonic_ns", stamp),
        patch.object(os, "sched_getaffinity", return_value=set(range(8))),
        patch.object(gate, "_verify", lambda: events.append("verify")),
        patch.object(timing, "install", install),
    ):
        try:
            runpy.run_module(
                "scripts.openbind.profiling.stack_joint_pair_rank", run_name="__main__"
            )
        except ValueError:
            assert os.environ["SIGNAL"] == "failed" and not events
            assert stamps == [0] and gate._signal("failed").is_file()
        else:
            assert os.environ["SIGNAL"] == "ready"
            if os.environ["RUN_KEY"] == "candidate-joint-tiles":
                assert events == ["verify", "barrier", "epoch"] + ["install"] * 200
                assert stamps == [0, 3, 4]
            else:
                assert not events and not stamps
        assert metrics.UpdateMetrics is Metrics


class OverlapRank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.base = cls.root / "candidate"
        cls.base.mkdir()
        cls.folder, _ = rank.dual.stage(cls.base / "src")
        cls.files = rank.adapt(cls.folder)
        (cls.base / "plan").mkdir()
        (cls.root / "plan.json").write_text(
            json.dumps(
                dict(
                    case="stack-joint-pair",
                    joint_rank_sha256=rank.rerun.sha(cls.folder / rank.dual.pair.ENTRY),
                    joint_timing_sha256=rank.rerun.sha(cls.folder / rank.dual.TIMING),
                    expected_calls=[rank.rerun.PREP_CALL, rank.rerun.CHUNK_CALL],
                    receiver_sha256=rank.rerun.RECEIVER_SHA256,
                    tpf_joint_sha256=rank.dual.prefix.BUNDLE,
                    tpf_joint_text=rank.dual.prefix.pins(),
                )
            )
        )

    def test_private_only(self):
        self.assertEqual(self.files, rank.FILES)
        for path in (rank.rerun.HERE, self.folder):
            with self.assertRaises(ValueError):
                rank.adapt(path)

    def check(self, function, arm="tiles", signal="ready"):
        attempt = Path(self.enterContext(tempfile.TemporaryDirectory(dir=self.base)))
        run = self.base / "runs/compare-turbo-768-10041"
        key = "candidate-joint-" + arm
        (self.base / "plan" / key).write_text(str(attempt))
        (attempt / "run").write_text(str(run))
        env = dict(
            ENV,
            PAIR_ROOT=str(self.root),
            C=str(self.base),
            ATTEMPT=str(attempt),
            RUN_KEY=key,
            MODE="off",
            STOP="400",
            ARM="turbo",
            OF3_TRAIN_SEED="42",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_NODES="1",
            OF3_PER_NODE="8",
            OF3_AUDIT_RANKS="8",
            RUNTIME="8399",
            PARENT="parent-cueq-384-8051",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            SLURM_JOB_ID="10041",
            SLURM_LOCALID="2",
            SLURM_PROCID="2",
            OF3_OBSERVE=str(self.root / "observations" / key),
            TMPDIR=str(attempt),
            SIGNAL=signal,
        )
        if arm == "tiles":
            env["OF3_TPF_JOINT"] = str(attempt / "joint.local")
        code = inspect.getsource(function) + "\n" + function.__name__ + "()\n"
        subprocess.run(
            [sys.executable, "-BS", "-", json.dumps(example())],
            input=code,
            cwd=self.base / "src",
            env=env,
            text=True,
            check=True,
            timeout=15,
        )
        return attempt / "rank-2"

    def test_entrypoints(self):
        self.check(_entrypoints)

    def test_trial(self):
        folder = self.check(_callbacks)
        records = json.loads((folder / "joint-counts.json").read_bytes())
        self.assertEqual([r["step"] for r in records], list(range(201, 401)))
        clock = json.loads((folder / "startup.json").read_bytes())
        self.assertEqual((clock["job"], clock["rank"]), (10041, 2))
        stamps = [
            clock[k]
            for k in (
                "entry",
                "arrival",
                "observed",
                "verified",
                "release",
                "install",
                "installed",
            )
        ]
        self.assertEqual(stamps, sorted(set(stamps)))

    def test_control(self):
        self.assertEqual(list(self.check(_callbacks, "original").iterdir()), [])

    def test_failure(self):
        self.assertEqual(list(self.check(_callbacks, signal="failed").iterdir()), [])
