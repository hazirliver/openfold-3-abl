"""Cold-start shadow rehearsal on a disposable CPU snapshot, without Slurm."""

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_bias_norm_prefix as smoke
from scripts.openbind.profiling import test_tpf_concurrent_build as builder
from scripts.openbind.profiling import test_tpf_dual_prefix as old
from scripts.openbind.profiling import tpf_concurrent_prefix as prefix

JOB = 10015
NS = 10**9


def fixture(attempt, mode):
    row, _ = builder.example()
    row["job_id"] = JOB
    launch = row["start_ns"] - NS
    srun = launch + (111 if mode == "serial" else 1) * NS
    ready = launch + 110 * NS
    smoke.write(attempt / "concurrent-build.json", row)
    smoke.write(
        attempt / "joint-build.json",
        {k: row["pipeline"][k] for k in prefix.build.dual.BUILDERS},
    )
    smoke.write(
        attempt / "startup.json",
        dict(
            mode=mode,
            wrapper_ns=250_000_000,
            job=JOB,
            launch=launch,
            srun=srun,
            ready=ready,
            exit=launch + 420 * NS,
            mask=list(range(64)),
            selected=list(range(0, 64, 4)),
        ),
    )
    for i in range(8):
        pre = srun + (93 + i / 10) * NS
        post = int(max(ready, pre) + 0.01 * NS)
        release = int(max(ready, srun + 94 * NS) + NS)
        smoke.write(
            attempt / f"rank-{i}/startup.json",
            dict(
                rank=i,
                job=JOB,
                threads=list(range(i * 8, i * 8 + 8)),
                entry=srun + NS,
                arrival=int(pre),
                observed=post,
                verified=post + 1,
                release=release + i,
                install=release + NS,
                installed=release + 2 * NS,
            ),
        )


class ConcurrentPrefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.enterClassContext(
            patch.object(prefix.prior, "pins", return_value=prefix.prior.pins())
        )
        cls.enterClassContext(patch.object(smoke, "JOB", JOB))
        calls = iter(old.prior()[1])
        with (
            patch.object(smoke, "prefix", prefix),
            patch.object(smoke, "fixture", lambda _: next(calls)),
            patch.object(
                smoke,
                "PREPARE",
                smoke.PREPARE.replace("gate_check=True", "tpf_joint_check=True"),
            ),
            patch.object(
                prefix,
                "stage",
                side_effect=lambda p, fn=prefix.stage: fn(p, "concurrent"),
            ),
        ):
            cls.campaign, cls.attempt, cls.run_dir = smoke.snapshot(root)
        cls.folder = root / "trial/scripts/openbind/profiling"
        for i in range(8):
            place = cls.attempt / f"rank-{i}"
            (place / "bias-norm-checks.json").rename(place / "joint-checks.json")
        fixture(cls.attempt, "concurrent")

    def read(self, valid=True):
        code = prefix.emit("concurrent")
        with (
            patch.object(smoke, "prefix", prefix),
            patch.object(prefix, "emit", return_value=code),
        ):
            return smoke.Prefix.read(self, valid)

    def test_receipts(self):
        row = self.read()
        result = prefix.collect(row, JOB, "concurrent")
        self.assertEqual(result["matched_draws"], 40)
        self.assertEqual(result["totals"]["multiplication"]["checked_forward"], 14976)
        self.assertEqual(result["timing"]["exposed_build_s"], 15.3)
        self.assertAlmostEqual(result["timing"]["cold_to_release_s"], 111.25, places=6)
        self.assertEqual(result["timing"]["slowest_install_s"], 1.0)
        self.assertEqual(result["startup"]["master"]["launch"], 0)
        self.assertEqual(result["startup"]["builder"]["start_ns"], NS)
        self.assertNotIn("mask", result["startup"]["master"])
        with self.assertRaises(ValueError):
            prefix.collect(row, JOB, "serial")

    def test_clock_evidence(self):
        row = self.read()
        for bad in (
            lambda s: s["builder"].update(job_id=JOB + 1),
            lambda s: s["builder"].update(published_ns=s["master"]["ready"] + 1),
            lambda s: s["master"].update(mode="serial"),
            lambda s: s["ranks"][1].update(install=0),
            lambda s: s["ranks"][3].update(shared_threads=3),
            lambda s: s["ranks"][5].update(observed=s["master"]["ready"] - 1),
            lambda s: s["ranks"][6].update(verified=s["ranks"][0]["release"] + 1),
            lambda s: s["ranks"].pop(),
        ):
            amended = deepcopy(row["startup"])
            bad(amended)
            with self.assertRaises(ValueError):
                prefix.timing(amended, "concurrent", JOB, row["build"])

    def test_corruption_before_export(self):
        for path, change in (
            ("rank-1/startup.json", lambda d: d.update(rank=2)),
            ("rank-0/startup.json", lambda d: d.update(threads=list(range(8, 16)))),
            ("concurrent-build.json", lambda d: d.update(extra="invalid")),
            ("startup.json", lambda d: d.update(mode="serial")),
            ("prefix.json", lambda d: d.update(matched=39)),
        ):
            with self.subTest(path=path), smoke.change(self.attempt / path, change):
                self.read(False)

    def test_serial(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            for i in range(8):
                (attempt / f"rank-{i}").mkdir()
            fixture(attempt, "serial")
            data = prefix.gate.export(attempt, JOB)
            receipt = prefix.build._read(attempt / "joint-build.json")
            result = prefix.timing(data, "serial", JOB, receipt)
            self.assertEqual(result["exposed_build_s"], 0)
            self.assertAlmostEqual(result["from_srun_s"], 95, places=6)
            data["master"]["srun"] = NS
            with self.assertRaises(ValueError):
                prefix.timing(data, "serial", JOB, receipt)

    def test_dry(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            prefix.launch(self.folder, "worker-3", "concurrent", "dry")
        plan, _ = json.JSONDecoder().raw_decode(out.getvalue())
        self.assertEqual(plan["stop"], 205)
        self.assertEqual(plan["tpf_joint_sha256"], prefix.BUNDLE)
        with self.assertRaises(ValueError):
            prefix.launch(self.folder, "worker-3", "serial", "dry")

    def test_worker_argv(self):
        # Exercise the launcher via a local shell function, never a scheduler.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "candidate"
            base.mkdir()
            (base / "src").symlink_to(self.folder.parents[2])
            env = dict(
                PATH="/usr/bin:/bin",
                C=str(base),
                PAIR_ROOT=str(root),
                RUNTIME="8399",
                PARENT="reference",
                STAGE=str(root),
                RUN_KEY="candidate-smoke",
                OF3_TRAIN_SEED="42",
                OF3_NODES="1",
                OF3_PER_NODE="8",
                OF3_AUDIT_RANKS="8",
                STOP="205",
                FIRST="202",
                LAST="204",
                TORCHINDUCTOR_COMPILE_THREADS="2",
            )
            script = """sbatch() {
                printf '%s\\n' "$@" > "$C/opts"
                echo 10015
            }
            export -f sbatch
            exec /bin/bash "$1" turbo 768 markers worker-3
            """
            subprocess.run(
                ["/bin/bash", "-ec", script, "_", str(self.folder / "launch.sh")],
                env=env,
                check=True,
                stdout=subprocess.PIPE,
            )
            self.assertIn("00:20:00", (base / "opts").read_text().splitlines())
            attempt = Path((base / "plan/candidate-smoke").read_text().strip())
            job = (attempt / "job").read_text()
            self.assertNotIn(
                "tpf_joint_build.build", (attempt / "tools/prebuild.sh").read_text()
            )
            body = job[
                job.index(
                    "python -B -m scripts.openbind.profiling.tpf_concurrent_gate "
                ) :
            ]
            command = body[
                : body.index('ob0 "$run/runner.yaml"') + len('ob0 "$run/runner.yaml"')
            ]
            result = subprocess.check_output(
                ["/bin/bash", "-ec", "python() { printf '%s\\0' \"$@\"; }\n" + command],
                env=dict(
                    nodes="1",
                    SLURM_NTASKS="8",
                    SLURM_CPUS_PER_TASK="8",
                    n="8",
                    run="output",
                ),
            )
            self.assertEqual(
                result.decode().split("\0")[:-1],
                [
                    "-B",
                    "-m",
                    prefix.gate.__name__,
                    "concurrent",
                    *prefix.gate.ARGS,
                    prefix.gate.BODY,
                    "ob0",
                    "output/runner.yaml",
                ],
            )


if __name__ == "__main__":
    unittest.main()
