"""Exercise both endpoint checks on a local snapshot and protocol-2 ZIPs."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_plain_replay as reader
from scripts.openbind.profiling.test_stack_seed_audit import metadata, replaced, write

STATE = dict(
    bit_generator="PCG64",
    state=dict(
        state=281539088747577789272179073088654029716,
        inc=25065611243303971628957076795638243391,
    ),
    has_uint32=0,
    uinteger=3620676296,
)


@patch("zipfile.time.time", new=lambda: 1700000000)
def checkpoint(run, *, reverse=False, rank=0, state=STATE, extra=0):
    folder = run / "replay/epoch-00002"
    folder.mkdir(parents=True, exist_ok=True)
    hashes = []
    for i in range(8):
        path = folder / f"rank-{i:05d}.pt"
        metadata(
            path,
            identity=dict(
                format=1,
                rank=i or rank,
                world_size=8,
                epoch=2,
                step=400,
                data_seed=43,
                workers=1,
                batch_size=1,
                epoch_len=1600,
                device="cuda",
            ),
            recycles=state,
            opaque=[i, extra],
        )
        hashes.append(audit._digest(path))
    if reverse:
        hashes.reverse()
    path = run / "checkpoints/epoch=1-step=400.ckpt"
    path.parent.mkdir(exist_ok=True)
    metadata(path, arm=run.name, openbind_replay_sha256=hashes)
    link = path.with_name("last.ckpt")
    if not link.exists():
        link.symlink_to(path.name)
    write(
        run / "verified.json",
        dict(
            global_step=400,
            next_epoch=2,
            model_entries=4890,
            ema_entries=4890,
            adam_slots=4147,
            lr=0.0003,
            sha256=audit._digest(path),
        ),
    )


class Endpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        power = reader.power
        temp = cls.enterClassContext(tempfile.TemporaryDirectory())
        root = cls.root = Path(temp).resolve() / power.CAMPAIGN
        root.mkdir()
        power.trial.build(root)
        base = root / "candidate"
        (base / "plan").mkdir(exist_ok=True)
        (root / "submission").mkdir(exist_ok=True)
        lines, cls.runs = [], []
        for key, job in zip(power.trial.reader.KEYS, power.SPEC.jobs, strict=True):
            attempt = base / f"turbo-768-off.{job}"
            attempt.mkdir()
            run = base / "runs" / f"compare-turbo-768-{job}"
            (base / "plan" / key).write_text(f"{attempt}\n")
            (attempt / "run").write_text(f"{run}\n")
            (attempt / "id").write_text(f"{job}\n")
            (attempt / "verified").touch()
            lines.append(f"candidate {key} {job}\n")
            cls.runs.append(run)
        (root / "submission/ids").write_text("".join(lines))

    def setUp(self):
        for run in self.runs:
            checkpoint(run)

    def private(self, ok=False):
        result = subprocess.run(
            [sys.executable, "-BS", "-"],
            cwd=self.root,
            env={"PYTHONPATH": "candidate/src"},
            input=reader.emit(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), reader.TOTALS)
            self.assertFalse(result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertRegex(result.stderr, r"^Replay check failed in \w+ at \d+\n$")

    def test_receipt_and_sources(self):
        self.private(ok=True)
        for path, old in (
            (self.root / "plan.json", "{"),
            (self.root / "submission/ids", "9939"),
            (self.root / "candidate/src" / reader.power.trial.reader.TOOL, "import"),
            (self.root / "candidate/preflight/helpers", "  "),
            (self.runs[1] / "verified.json", "400"),
        ):
            with self.subTest(path=path), replaced(path, old, old + "0"):
                self.private()

    def test_binding(self):
        first, second = self.runs
        for run in self.runs:
            checkpoint(run, reverse=True)
        self.private()  # Equal sidecars on both arms, wrong embedded order on both.
        checkpoint(first)
        checkpoint(second, extra=1)
        self.private()  # Each list matches its sidecars, but the two lists differ.
        checkpoint(second)
        with (first / "checkpoints/last.ckpt").open("ab") as stream:
            stream.write(b"changed")
        self.private()

    def test_identity(self):
        for change in (dict(rank=1), dict(state=STATE | {"uinteger": 0})):
            for run in self.runs:
                checkpoint(run, **change)
            self.private()

    def test_counts(self):
        for data in (
            json.dumps(reader.TOTALS),
            json.dumps(reader.TOTALS | {"matched_sidecars": 15}),
            json.dumps(reader.TOTALS | {"private": 1}),
            '{"verified_checkpoints": 2,' + json.dumps(reader.TOTALS)[1:],
        ):
            with (
                patch.object(sys, "argv", ["endpoint", "--check"]),
                patch.object(sys, "stdin", io.StringIO(data)),
                redirect_stdout(io.StringIO()) as output,
            ):
                if data == json.dumps(reader.TOTALS):
                    reader.main()
                    self.assertEqual(json.loads(output.getvalue()), reader.TOTALS)
                else:
                    with self.assertRaises(ValueError):
                        reader.main()
                    self.assertFalse(output.getvalue())
