"""Exercise both clock orders with two synthetic jobs and a local sacct stub."""

import hashlib
import json
import subprocess
import sys
import unittest
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.openbind.profiling import test_job_overhead as mock
from scripts.openbind.profiling import test_tpf_dual_seed as seeded
from scripts.openbind.profiling import tpf_dual_clock as clock
from scripts.openbind.profiling import tpf_dual_pair as pair
from scripts.openbind.profiling import tpf_dual_seed as seed
from scripts.openbind.profiling.test_tpf_dual_build import receipts

CAMPAIGN = "repeat-Test1234"
IDS = (9902, 9901)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ClockFixture(unittest.TestCase):
    seed43 = False

    def setUp(self):
        base = self.base = Path(self.enterContext(TemporaryDirectory())).resolve()
        root = self.root = base / CAMPAIGN
        root.mkdir()
        ids = self.ids = seeded.JOBS if self.seed43 else IDS
        routes = (
            ("candidate", "candidate-joint-original", ids[0]),
            ("candidate", "candidate-joint-tiles", ids[1]),
        )
        if not self.seed43:
            routes = routes[::-1]
        folders, runs, _ = mock.fixture(root, routes, "stack-joint-pair")
        self.original, self.trial = folders if self.seed43 else folders[::-1]
        proof = self.proof = receipts()
        text = {k: v for row in proof.values() for k, v in row["text_sha256"].items()}
        helpers = self.helpers = root / "candidate/preflight/helpers"
        helpers.parent.mkdir()
        helpers.write_text("fake manifest\n")
        plan = self.plan = root / "plan.json"
        mock.write(
            plan,
            json.loads(plan.read_bytes())
            | dict(manifests={"candidate/helpers": sha(helpers)}, tpf_joint_text=text),
        )
        marker = "date -u +%FT%TZ\n"
        source = 'source "$ATTEMPT/tools/prebuild.sh"\n'
        for folder in folders:
            (folder / "tools").mkdir()
            command = (
                marker * 2
                + (source if folder == self.trial else "")
                + "srun -N1\n"
                + marker * 2
            )
            (folder / "job").write_text(command)
        self.script = self.trial / "tools/prebuild.sh"
        self.script.write_text("echo synthetic build\n")
        self.timer = self.trial / "joint-seconds.json"
        self.build = self.trial / "joint-build.json"
        mock.write(self.timer, 89.5)
        mock.write(self.build, proof)
        self.binding = dict(
            plan=sha(plan), helpers=sha(helpers), text=text, prebuild=sha(self.script)
        )
        if self.seed43:

            def stage(path):
                tools = path / "candidate/src/scripts/openbind/profiling"
                tools.mkdir(parents=True)
                (tools / "launch.sh").write_text(
                    "cat <<'JOINT'\n" + self.script.read_text() + "JOINT\n"
                )
                return json.loads(plan.read_bytes())

            self.enterContext(patch.object(seed, "build", side_effect=stage))
            self.enterContext(patch.object(seed, "PLAN", sha(plan)))
            self.enterContext(patch.object(clock, "PREBUILD43", sha(self.script)))
        else:
            self.snapshot = self.enterContext(
                patch.object(pair, "snapshot", return_value=self.binding)
            )
        self.reader = clock.emit(CAMPAIGN, ids, seed43=self.seed43)
        # Shift the trial's final markers by 72 s. Its 90 s startup interval
        # includes the 89.5 s build. The eight-task step saves 18 s.
        allocations, steps = [], []
        timing = (
            seeded.fixture()
            if self.seed43
            else dict(
                reference_job=9310,
                smoke_job=pair.SMOKE,
                depth=8,
                crop=768,
                world_size=8,
                updates=200,
                timed_updates=180,
                comparison=dict(
                    matched_samples=1600,
                    matched_rank_heights=1600,
                    compiled_calls_per_run=51200,
                    graphs_per_rank=1,
                    matched_replay_ranks=8,
                    lr_updates=200,
                ),
            )
        )
        for i, ((_, _, job), run) in enumerate(zip(routes, runs, strict=True)):
            base_time = datetime(2026, 12, 25, 23, 58) + timedelta(hours=i)

            def stamp(seconds, start=base_time):
                return (start + timedelta(seconds=seconds)).isoformat()

            trial = job == ids[1]
            offset = 72 if trial else 0
            start, end = 151 if trial else 61, 2220 + offset
            allocations.append(
                f"{job}|COMPLETED|0:0|{stamp(0)}|{stamp(2300 + offset)}|{2300 + offset}"
            )
            steps.append(
                f"{job}.0|COMPLETED|0:0|{stamp(start)}|{stamp(end)}|{end - start}|8|1"
            )
            if trial:
                log = self.trial / "job.log"
                log.write_text(
                    log.read_text()
                    .replace(stamp(2220), stamp(2292))
                    .replace(stamp(2280), stamp(2352))
                )
            summary = run / "summary.json"
            data = json.loads(summary.read_bytes())
            role = "tiles" if trial else "original"
            if self.seed43:
                for key in (
                    "warmup_seconds",
                    "all_updates_seconds",
                    "timed_seconds",
                    "seconds_per_update",
                ):
                    data[key] = timing[role][key]
                mock.write(summary, data)
                continue
            if trial:
                data.update(
                    all_updates_seconds=1992.02,
                    timed_seconds=1782,
                    seconds_per_update=9.9,
                )
                mock.write(summary, data)
            coverage = (
                pair.counts(200, 287) if trial else dict(custom_build=0, custom_hooks=0)
            )
            timing[role] = dict(
                job=job,
                coverage=dict(ranks=8, updates=200, rank_updates=1600, **coverage),
                receiver=dict(warmup=dict(deliveries=160), timed=dict(deliveries=1440)),
                timed_valid_tokens=810930,
                all_updates_seconds=data["all_updates_seconds"],
                timed_seconds=data["timed_seconds"],
            )
        stem = clock.STEM43 if self.seed43 else clock.STEM
        self.timing = base / (stem + "-pair.json")
        mock.write(self.timing, timing)
        self.account = base / "sacct"
        self.account.write_text(
            "#!/bin/sh\n"
            f'[ "$3" = "{ids[0]},{ids[1]}" ] || exit 7\n'
            'case "$1" in\n'
            f"-nXP) printf '%s\\n' '{allocations[0]}' '{allocations[1]}' ;;\n"
            f"-nP) printf '%s\\n' '{steps[0]}' '{steps[1]}' ;;\n"
            "*) exit 8 ;;\nesac\n"
        )
        self.account.chmod(0o700)

    def collect(self, *, fail=False):
        result = subprocess.run(
            [sys.executable, "-BS", "-"],
            input=self.reader,
            text=True,
            capture_output=True,
            cwd=self.base,
            env={"PATH": str(self.base)},
            timeout=10,
        )
        self.assertNotIn(str(self.base), result.stdout + result.stderr)
        if fail:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn("Clock check failed", result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("repeat-", result.stdout)
        return json.loads(result.stdout)

    def update(self, raw, **changes):
        row = raw | changes
        row.pop("binding_sha256")
        row["binding_sha256"] = clock.digest([CAMPAIGN, self.ids, self.binding, row])
        return row


class DualClock(ClockFixture):
    def test_end_to_end(self):
        rows = self.collect()
        self.assertEqual([r["job"] for r in rows], list(IDS))
        self.assertEqual([r["build_s"] for r in rows], [0.0, 89.5])
        self.assertIs(clock.validate(rows, CAMPAIGN, IDS, self.base), rows)
        report = clock.report(rows, CAMPAIGN, IDS, self.base)
        for text in (
            "| 9902 | 2300 | 61 | 0 | 0.00 | 2159 | 2010.02 | 80 |",
            "| 9901 | 2372 | 61 | 90 | 89.50 | 2141 | 1992.02 | 80 |",
            "+1.01% throughput",
            "+100.00 ms saved",
            "2300 → 2372 s (-3.04% throughput)",
            "2300 → 2282.50 s (+0.77% throughput)",
            "895 updates",
            "920 total updates",
        ):
            self.assertIn(text, report)
        self.assertNotIn(CAMPAIGN, report)

    def test_invalid_requests(self):
        for campaign, ids in (
            ("../" + CAMPAIGN, IDS),
            ("repeat-1234", IDS),
            (CAMPAIGN, IDS[::-1]),
            (CAMPAIGN, (9902, 9902)),
            (CAMPAIGN, (9902, True)),
            (CAMPAIGN, (9902, 9901.0)),
        ):
            with (
                self.subTest(campaign=campaign, ids=ids),
                self.assertRaises(ValueError),
            ):
                clock.emit(campaign, ids)
        self.snapshot.return_value = self.binding | dict(prebuild="bad")
        with self.assertRaises(ValueError):
            clock.emit(CAMPAIGN, IDS)

    def test_reject_bad_clocks(self):
        for value in (0.0, 1, True, -1.0, 91.01, 720.0, [89.5], float("nan")):
            with self.subTest(value=value):
                mock.write(self.timer, value)
                self.collect(fail=True)
        mock.write(self.timer, 91.0)
        self.collect()
        for path in (self.timer, self.build, self.script):
            with self.subTest(path=path.name):
                copy = self.original / path.relative_to(self.trial)
                copy.symlink_to(path)
                self.collect(fail=True)
                copy.unlink()
                tmp = self.base / path.name
                path.rename(tmp)
                self.collect(fail=True)
                path.symlink_to(tmp)
                self.collect(fail=True)
                path.unlink()
                tmp.rename(path)

    def test_receipts(self):
        for role, key in (("attention", "backward"), ("multiplication", "output")):
            bad = deepcopy(self.proof)
            for field in ("text_sha256", "replica_sha256"):
                bad[role][field][key] = "b" * 64
            for update in (bad[role], dict(extra=True), dict(pinned=True)):
                mock.write(self.build, self.proof | {role: self.proof[role] | update})
                self.collect(fail=True)
        other = deepcopy(self.proof)
        other["attention"]["matching_9553_elf"]["backward"] = 2
        mock.write(self.build, other)
        self.collect()
        self.build.write_text('{"attention": {},' + self.build.read_text()[1:])
        self.collect(fail=True)

    def test_changed_inputs(self):
        ledger = self.root / "submission/ids"
        for path, old, new in (
            (ledger, "9902", "9901"),
            (self.helpers, "fake", "changed"),
            (self.script, "synthetic", "other"),
            (
                self.original / "job",
                "srun",
                'source "$ATTEMPT/tools/prebuild.sh"\nsrun',
            ),
            (self.trial / "job", "prebuild.sh", "other.sh"),
            (self.account, "|8|1", "|7|1"),
            (self.account, "|COMPLETED", "|FAILED"),
            (self.plan, "stack-joint-pair", "other"),
        ):
            with self.subTest(file=path.name):
                text = path.read_text()
                self.assertIn(old, text)
                path.write_text(text.replace(old, new))
                self.collect(fail=True)
                path.write_text(text)
        path = self.original / "verified"
        path.unlink()
        self.collect(fail=True)

    def test_local_rejections(self):
        a, b = self.collect()
        for data in (
            [b, a],
            [a, b | dict(build_s=89.6)],
            [self.update(a, build_s=0.1), b],
            [a, self.update(b, build_s=89)],
            [a, self.update(b, build_s=91.1)],
            [a, self.update(b, prebuild=0)],
            [a, self.update(b, allocation_s=2373)],
            [a, self.update(b, timed_s=1782.2)],
            [a, self.update(b, step_s=1950, after_step_s=191)],
        ):
            with (
                self.subTest(jobs=[r["job"] for r in data]),
                self.assertRaises(ValueError),
            ):
                clock.validate(data, CAMPAIGN, IDS, self.base)
        with self.assertRaises(ValueError):
            clock.validate([a, b], "repeat-abcdefgh", IDS, self.base)
        timing = json.loads(self.timing.read_bytes())
        timing["original"]["coverage"]["custom_build"] = 1
        mock.write(self.timing, timing)
        with self.assertRaises(ValueError):
            clock.validate([a, b], CAMPAIGN, IDS, self.base)
        self.timing.unlink()
        with self.assertRaises(ValueError):
            clock.validate([a, b], CAMPAIGN, IDS, self.base)

    def test_no_steady_gain(self):
        a, b = self.collect()
        timing = json.loads(self.timing.read_bytes())
        for seconds in (1800, 1818):
            timing["tiles"]["timed_seconds"] = seconds
            mock.write(self.timing, timing)
            rows = [a, self.update(b, timed_s=seconds)]
            report = clock.report(rows, CAMPAIGN, IDS, self.base)
            self.assertIn("no positive steady saving", report)
            self.assertNotIn("break-even", report)


class Seed43Clock(ClockFixture):
    seed43 = True

    def test_control_first(self):
        rows = self.collect()
        self.assertEqual([row["job"] for row in rows], list(seeded.JOBS))
        self.assertEqual([row["build_s"] for row in rows], [0.0, 89.5])
        report = clock.report(rows, CAMPAIGN, seeded.JOBS, self.base, seed43=True)
        for text in (
            "training seed 43",
            "The installed control ran first",
            "tpf-dual-seed43-768-clock.json",
            "tpf-dual-seed43-768-pair.json",
            "| 9900 | 2300 | 61 | 0 | 0.00 | 2159 | 2063.47 | 80 |",
            "| 9901 | 2372 | 61 | 90 | 89.50 | 2141 | 2019.78 | 80 |",
            "+2.26% throughput",
        ):
            self.assertIn(text, report)
        self.assertNotIn(CAMPAIGN, report)

    def test_order_and_prebuild(self):
        for jobs, seed43 in (
            (seeded.JOBS, False),
            (seeded.JOBS[::-1], True),
            ((9835, 9901), True),
        ):
            with self.assertRaises(ValueError):
                clock.emit(CAMPAIGN, jobs, seed43=seed43)
        ledger = self.root / "submission/ids"
        original = ledger.read_text()
        ledger.write_text("".join(reversed(original.splitlines(keepends=True))))
        self.collect(fail=True)
        ledger.write_text(original)
        self.script.write_text("echo changed prebuild\n")
        self.collect(fail=True)
        with self.assertRaises(ValueError):
            clock.emit(CAMPAIGN, seeded.JOBS, seed43=True)

    def test_reject_wrong_seed_and_role(self):
        a, b = self.collect()
        for rows in (
            [b, a],
            [self.update(a, prebuild=1), b],
            [a, self.update(b, prebuild=0)],
            [a, self.update(b, timed_s=1782)],
        ):
            with self.assertRaises(ValueError):
                clock.validate(rows, CAMPAIGN, seeded.JOBS, self.base, seed43=True)
        for key, value in (
            ("reference_job", 9310),
            ("parent_job", 8051),
            ("train_seed", 42),
        ):
            mock.write(self.timing, seeded.fixture() | {key: value})
            with self.assertRaises(ValueError):
                clock.validate([a, b], CAMPAIGN, seeded.JOBS, self.base, seed43=True)


if __name__ == "__main__":
    unittest.main()
