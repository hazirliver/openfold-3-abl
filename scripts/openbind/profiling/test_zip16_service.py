"""Exercise the private bounded service snapshot with 16 synthetic ranks."""

import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import test_zip16_probe, test_zip_overlap_worker
from scripts.openbind.profiling import zip16_service as service


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        work = cls.work = tmp / "tools"
        scratch = cls.scratch = tmp / "scratch"
        work.mkdir()
        scratch.mkdir()
        subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; lead_cpu_stage "$2" --overlap',
                "test",
                service.lead_cpu.HERE / "lead_cpu.sh",
                work,
            ],
            capture_output=True,
            check=True,
        )
        cls.pin = service.stage(work)
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "sha256sums"], cwd=work, check=True
        )
        cls.clock, payload = service.reference()
        if (work / service.TRACE).read_bytes() != payload:
            raise AssertionError("Wrong schedule")
        test_zip16_probe.synthetic(scratch)
        test_zip_overlap_worker.synthetic(scratch)
        for file in (scratch / "overlap").glob("*.json"):
            row = json.loads(file.read_bytes())
            for key in service.NATIVE:
                row[key.replace("native_", "fallback_")] += row[key]
                row[key] = 0
            file.write_text(json.dumps(row))
        count, extra = divmod(service.lead_cpu.TENSORS, 3200)
        for side in service.DEPTHS:
            for r, times in enumerate(cls.clock):
                file = scratch / f"{side}-{r}.json"
                row = json.loads(file.read_bytes())
                for i, t in enumerate(row["draws"]):
                    t[1] = count + int(r * 200 + i < extra)
                spans = [
                    [s, -100 if i else 0, 0, 42] for i, (s, _, _) in enumerate(times)
                ]
                row.update(
                    depth=16,
                    waits_s=[42e-9] * 200,
                    pace=dict(startup_ns=10, rows=spans, max_fds=1234, fd_limit=65536),
                )
                file.write_text(json.dumps(row))
        cls.env = dict(
            PAIR_ROOT=str(work / "snapshot"),
            STAGE=str(tmp),
            AUDIT_384="audit-8431",
            PARENT="parent-native-384-8433",
            OF3_TRAIN_SEED="42",
            OF3_AUDIT_RANKS="16",
            RUNTIME="8399",
            PYTHONHASHSEED="42",
            CUDA_VISIBLE_DEVICES="",
            SLURM_JOB_ID="9800",
            SLURM_NTASKS="16",
            SLURM_JOB_NUM_NODES="1",
            SLURM_CPUS_PER_TASK="4",
        )
        cls.cmd = [
            sys.executable,
            "-BS",
            work / "lead_cpu.py",
            "compare",
            scratch,
            "--overlap",
        ]
        result = subprocess.run(cls.cmd, capture_output=True, text=True, env=cls.env)
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.data = json.loads(result.stdout)

    def test_clock(self):
        ranks = service.zip16_pace.inputs(service.card.ROOT)["depth16"]["ranks"]
        for records, spans in zip(ranks, self.clock, strict=True):
            deadline = records[0][1]
            for i in range(199):
                deadline += spans[i][0]
                self.assertEqual(deadline, records[i + 1][0])
            self.assertEqual(spans[-1][0], 0)
        self.assertNotEqual(self.pin, service.BASE)
        with self.assertRaises(ValueError):
            service.stage(self.work)

    def test_history(self):
        summary = service.validate(self.data, 9800, self.pin)
        previous = deepcopy(summary["overlap"])
        rows = service.measurements(self.data, summary, previous)
        self.assertEqual(rows["candidate"]["staged"], 2880)
        self.assertEqual(rows["baseline"]["selected_blocking_s"], 42 * 8 / 1e9)
        self.assertEqual(rows["candidate"]["slip_s"], 0)
        self.assertEqual(len(rows["baseline"]["worker_ms"]), 16)
        previous["221_400"]["candidate"]["total"]["members"] -= 1
        with self.assertRaises(ValueError):
            service.measurements(self.data, summary, previous)
        with self.assertRaises(ValueError):
            service.report(self.data, 9800, self.pin)

    def test_checked(self):
        summary = service.validate(self.data, 9800, self.pin)
        self.assertEqual(summary["candidate"]["timed"]["late"], 0)
        self.assertEqual(self.data["matched_batches"], 3200)
        self.assertEqual(self.data["matched_generators"], 16)
        self.assertEqual(
            summary["overlap"]["201_400"]["baseline"]["total"]["fallback_members"], 9600
        )
        cmd = [
            sys.executable,
            "-BS",
            self.work / "lead_cpu.py",
            "-",
            "--overlap",
            "--job",
            "9800",
            "--manifest",
            self.pin,
        ]
        out = subprocess.check_output(cmd, input=json.dumps(self.data), text=True)
        self.assertEqual(json.loads(out), summary)

    def test_reject(self):
        for modify in (
            lambda x: x.update(bounded_overlap=1),
            lambda x: x.update(reference_job=9516),
            lambda x: x.update(schedule_sha256="0" * 64),
            lambda x: x.update(matched_generators=15),
            lambda x: x["baseline"].update(depth=12),
            lambda x: x["candidate"]["ranks"][9][20].__setitem__(0, 1),
            lambda x: x["overlap"]["201_400"]["baseline"]["total"].update(native_ns=1),
        ):
            data = deepcopy(self.data)
            modify(data)
            with self.assertRaises(ValueError):
                service.validate(data, 9800, self.pin)
        for cmd, env in (
            (self.cmd[:-1], self.env),
            (self.cmd, self.env | dict(SLURM_JOB_GPUS="1")),
        ):
            result = subprocess.run(cmd, capture_output=True, env=env)
            self.assertNotEqual(result.returncode, 0)
