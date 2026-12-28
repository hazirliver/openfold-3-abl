"""CPU-only tests for the anonymous eight-process restore benchmark."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from time import perf_counter
from unittest.mock import MagicMock, patch

from scripts.openbind.profiling import tpf_parallel_restore as probe
from scripts.openbind.profiling.test_tpf_build_restore import example as serial
from scripts.openbind.profiling.test_tpf_joint_build import example as receipt

DEVICES = ("17", "19", "11", "15", "14", "16", "12", "13")
ENV = dict(
    SLURM_JOB_ID="12345",
    SLURM_NTASKS="1",
    SLURM_JOB_NUM_NODES="1",
    SLURM_GPUS_ON_NODE="8",
    CUDA_VISIBLE_DEVICES=",".join(DEVICES),
)
Popen = subprocess.Popen


def example():
    def arm(load):
        return dict(
            wall_s=4.0,
            workers=[
                dict(
                    start_s=0.10 + i * 0.001,
                    init_s=2.0,
                    wait_s=0.1,
                    verify_s=0.01 if load else 0.0,
                    load_s=0.03 if load else 0.0,
                )
                for i in range(8)
            ],
        )

    row = serial()
    del row["restores"]
    row.update(
        stage_s=0.2,
        trials=[
            dict(trial=i, order=list(order), init=arm(False), load=arm(True))
            for i, order in enumerate(probe.ORDERS, 1)
        ],
    )
    return row


class Evidence(unittest.TestCase):
    def test_schedule(self):
        row = example()
        self.assertIs(probe.validate(row), row)
        self.assertEqual(
            [t["order"] for t in row["trials"]],
            [["init", "load"], ["load", "init"], ["init", "load"]],
        )
        self.assertEqual(
            probe.FROZEN,
            probe.hashlib.sha256(Path(probe.cold.__file__).read_bytes()).hexdigest(),
        )

    def test_reject(self):
        for path, x in (
            (("private",), "path"),
            (("crop",), 768.0),
            (("stage_s",), float("inf")),
            (("file_bytes", "forward"), 0),
            (("text_sha256", "backward"), "a" * 64),
            (("file_sha256", "manifest"), "x" * 64),
            (("cold_build_s",), 721.0),
            (("cold_verify_s",), 1000.0),
            (("trials",), example()["trials"][:2]),
            (("trials", 0, "trial"), True),
            (("trials", 1, "order"), ["init", "load"]),
            (("trials", 2, "load", "workers"), []),
            (("trials", 0, "init", "workers", 4, "load_s"), 0.01),
            (("trials", 1, "init", "workers", 2, "verify_s"), False),
            (("trials", 0, "load", "workers", 2, "id"), "bad"),
            (("trials", 0, "load", "workers", 2, "start_s"), float("nan")),
            (("trials", 2, "load", "workers", 7, "load_s"), 0.0),
            (("trials", 0, "load", "workers", 7, "init_s"), 2.3),
            (("trials", 0, "load", "workers", 7, "wait_s"), 0.5),
            (("trials", 0, "load", "wall_s"), 2.0),
            (("trials", 0, "init", "wall_s"), 61.0),
        ):
            row = example()
            target = row
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = x
            with self.subTest(path=path), self.assertRaises(ValueError):
                probe.validate(row)

    def test_devices(self):
        self.enterContext(patch.dict(os.environ, ENV))
        self.assertEqual(probe._devices(), DEVICES)
        uuids = tuple(f"GPU-abcdef12-3456-7890-1234-{i:012x}" for i in range(8))
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(uuids)):
            self.assertEqual(probe._devices(), uuids)
        for change in [
            dict(SLURM_JOB_ID=""),
            dict(SLURM_NTASKS="8"),
            dict(SLURM_JOB_NUM_NODES="2"),
            dict(SLURM_GPUS_ON_NODE="1"),
            *(
                dict(CUDA_VISIBLE_DEVICES=x)
                for x in (
                    "",
                    "0,1,2,3,4,5,6",
                    "0,1,2,3,4,5,6,7,8",
                    "0,1,2,3,4,5,6,0",
                    "00,1,2,3,4,5,6,7",
                    "0,1,2,3,4,5,6,-1",
                    "0,1,2,3,4,5,6, " + uuids[0],
                    ",".join((*uuids[:7], uuids[0].upper())),
                )
            ),
        ]:
            with (
                self.subTest(change=change),
                patch.dict(os.environ, change),
                self.assertRaises(ValueError),
            ):
                probe._devices()

    def test_timeout_cleanup(self):
        children = [MagicMock() for _ in DEVICES]
        for i, child in enumerate(children):
            child.__enter__.return_value = child
            child.pid = i + 10
            child.poll.return_value = None
        with (
            patch.object(probe, "_spawn", side_effect=children),
            patch.object(probe, "_receive", side_effect=TimeoutError),
            patch.object(os, "killpg") as kill,
            self.assertRaises(TimeoutError),
        ):
            probe._wave(None, DEVICES, None, None, perf_counter() + 5)
        self.assertEqual(
            [c.args for c in kill.call_args_list],
            [(c.pid, signal.SIGKILL) for c in children],
        )


# Run the real isolated worker protocol, substituting only a CPU fixture for
# CUDA and the native extension entry points. No Torch installation is needed.
FIXTURE = """
import os, time
from types import SimpleNamespace as NS
from scripts.openbind.profiling import tpf_parallel_restore as p
builder=p.cold.builder
device=int(os.environ["CUDA_VISIBLE_DEVICES"])
if os.environ.get("PROBE_TEST_DUPLICATE"):
    device=0
cuda=NS(
    device_count=lambda:1,set_device=lambda n:None,synchronize=lambda:None,
    get_device_properties=lambda n:NS(uuid=f"12345678-1234-1234-1234-{device:012x}"),
    get_device_name=lambda:builder.joint.PROTOCOL["gpu"],
    get_device_capability=lambda:(9,0),
)
sys.modules["torch"]=NS(
    cuda=cuda,__version__=builder.joint.PROTOCOL["torch"],
    empty=lambda *a,**kw:time.sleep(.35)
)
def load(*,folder,require_pinned):
    assert require_pinned is True and folder.name=="shared"
    time.sleep(.08)
    return tuple(NS(__name__=n) for n in builder.NAMES.values())
builder.load=load
_worker()
"""


class Protocol(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp")))
        self.root = base / "restore"
        self.root.mkdir(mode=0o700)
        self.enterContext(
            patch.dict(
                os.environ, ENV, TMPDIR=str(base), OF3_TPF_RESTORE=str(self.root)
            )
        )
        self.enterContext(patch.object(probe.cold, "_process", self.build))
        self.inspect = self.enterContext(patch.object(probe.cold, "_inspect"))
        self.enterContext(patch.object(subprocess, "Popen", self.child))
        self.built = []
        self.children = []

    def build(self, folder, expected, end):
        self.assertIsNone(expected)
        self.assertGreater(end, perf_counter())
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], DEVICES[0])
        self.built.append(folder)
        proof = receipt(True)
        proof.update(text_sha256=probe.PINS, replica_sha256=probe.PINS)
        files = {k: k.encode() for k in probe.PINS}
        manifest = dict(receipt=proof, binary_sha256=probe.cold._digest(files))
        files["manifest"] = json.dumps(manifest).encode()
        for k, body in files.items():
            path = folder / probe.cold.FILES[k]
            path.write_bytes(body)
            path.chmod(0o400)
        return dict(file_sha256=probe.cold._digest(files)), 1.0

    def child(self, command, **kw):
        self.assertEqual(command[:4], [sys.executable, "-I", "-B", "-c"])
        self.assertTrue(kw["start_new_session"])
        self.assertEqual(kw["stderr"], subprocess.DEVNULL)
        self.assertTrue(command[-1].endswith("; _worker()"))
        code = command[-1].removesuffix("; _worker()") + FIXTURE
        env = kw["env"]
        self.children.append((kw["cwd"], env["CUDA_VISIBLE_DEVICES"]))
        self.assertEqual(Path(env["CUDA_CACHE_PATH"]).parent, kw["cwd"].parent)
        return Popen([*command[:-1], code], **kw)

    def test_all_six_waves(self):
        row = probe.run()
        self.assertEqual(len(self.built), 1)
        self.assertEqual(self.inspect.call_count, 2)
        self.assertEqual(
            {folder for folder, _ in self.children}, {self.built[0].parent / "shared"}
        )
        self.assertEqual([d for _, d in self.children], list(DEVICES) * 6)
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], ",".join(DEVICES))
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertNotIn(str(self.root), json.dumps(row))
        for trial in row["trials"]:
            self.assertTrue(all(w["load_s"] >= 0.07 for w in trial["load"]["workers"]))
        self.assertEqual(probe.validate(json.loads(json.dumps(row))), row)

    def test_duplicate_actual_device(self):
        with (
            patch.dict(os.environ, PROBE_TEST_DUPLICATE="1"),
            self.assertRaises(ValueError),
        ):
            probe.run()
        self.assertEqual(len(self.children), 8)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_no_import_after_tampering(self):
        stage = probe.cold._stage

        def damage(src, dst, *a):
            stage(src, dst, *a)
            file = dst / probe.cold.FILES["forward"]
            file.chmod(0o600)
            file.write_bytes(b"modified")
            file.chmod(0o400)

        with patch.object(probe.cold, "_stage", damage), self.assertRaises(ValueError):
            probe.run()
        self.assertEqual(len(self.children), 16)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_empty_root(self):
        (self.root / "prior").touch()
        with self.assertRaises(ValueError):
            probe.run()
        self.assertFalse(self.built)
