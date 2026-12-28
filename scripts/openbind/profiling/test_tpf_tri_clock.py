"""Check the projection build clock with synthetic jobs and no scheduler."""

import ast
import hashlib
import json
import math
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.openbind.profiling import test_job_overhead as mock
from scripts.openbind.profiling import test_tpf_tri_seed as seed
from scripts.openbind.profiling import tpf_tri_clock as tri

clock = tri.clock
TEXT = dict(
    input="702421ec70ce5674798e28ed4257ca18c549e22851f5acdb36ece24fe5790ce7",
    output="45ceaaf5a1b03b878c4fe7d1c571a45c6600b4484e00e9f855897dd83414dc94",
)
PINS = dict(
    plan="326d8f55cbe13c1c38a454d135a5ac073135c0b8b1607310cf9242efd517f3c9",
    helpers="eb981ded252977e1a37090e614405498f68272019b2d7aeea3ca4d2e8357660c",
    text=TEXT,
)


class Binding(unittest.TestCase):
    def test_emitted_pins(self):
        # Inspect the generated collector without running its accounting commands.
        with patch.object(tri.quality, "snapshot", return_value=PINS) as snapshot:
            source = tri.emit()
            snapshot.assert_called_once_with(tri.pair)
            for key in ("plan", "helpers"):
                snapshot.return_value = PINS | {key: "a" * 64}
                with self.assertRaises(ValueError):
                    tri.emit()
        values = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in ast.parse(source).body
            if isinstance(node, ast.Assign)
            and node.targets[0].id in ("roster", "binding")
        }
        self.assertEqual(values["binding"], PINS)
        self.assertEqual(
            values["roster"],
            [
                (
                    job,
                    "P5bY4DEf",
                    "candidate",
                    "candidate-joint-" + role,
                    "stack-joint-pair",
                    True,
                )
                for job, role in ((9714, "original"), (9715, "tiles"))
            ],
        )

    def test_exact_bindings(self):
        home = Path(self.enterContext(TemporaryDirectory())).resolve()
        job, campaign, side, key = (
            9714,
            "test0000",
            "candidate",
            "candidate-joint-original",
        )
        case = "stack-joint-pair"
        root = home / ("repeat-" + campaign)
        root.mkdir()
        (folder,), _, _ = mock.fixture(root, [(side, key, job)], case)
        plan_path = root / "plan.json"
        plan = json.loads(plan_path.read_bytes()) | dict(
            manifests={"candidate/helpers": PINS["helpers"]},
            tpf_joint_text=TEXT,
        )
        mock.write(plan_path, plan)
        binding = PINS | {"plan": hashlib.sha256(plan_path.read_bytes()).hexdigest()}
        stamp = "date -u +%FT%TZ\n"
        (folder / "job").write_text(
            stamp * 2 + 'source "$ATTEMPT/tools/prebuild.sh"\nsrun -N1\n' + stamp * 2
        )
        (folder / "tools").mkdir()
        prebuild = folder / "tools/prebuild.sh"
        launcher = Path(__file__).with_name("launch.sh").read_text()
        prebuild.write_text(
            launcher.split("<<'JOINT'\n")[1].split("\nJOINT\n")[0] + "\n"
        )
        receipt = folder / "joint-build.json"
        proof = tri.pair.prefix.builder._receipt(TEXT, dict(input=0, output=0), True)
        mock.write(receipt, proof)
        t = datetime(2026, 12, 25, 23, 58)

        def read(pins=binding):
            return clock.measure_one(
                home,
                (job, campaign, side, key, case, True),
                (t, t + timedelta(seconds=2300)),
                (t + timedelta(seconds=161), t + timedelta(seconds=2220)),
                pins,
            )

        self.assertEqual(read()["before_step_s"], 100)
        changed = TEXT | {"input": "0" * 64}
        for updates in (
            dict(pinned=0),
            dict(pinned=True),
            dict(pinned=1.0),
            dict(replica_sha256=changed),
            dict(text_sha256=changed, replica_sha256=changed),
        ):
            mock.write(receipt, proof | updates)
            with self.assertRaises(ValueError):
                read()
        mock.write(receipt, proof)
        for updates in (
            dict(plan="0" * 64),
            dict(helpers="0" * 64),
            dict(text=changed),
        ):
            with self.assertRaises(ValueError):
                read(binding | updates)
        # Even an equivalent reserialization changes the approved plan.
        plan_path.write_text(plan_path.read_text() + "\n")
        with self.assertRaises(ValueError):
            read()
        # Verify the helper digest and CUDA pins independently of the plan hash.
        for updates in (
            dict(manifests={"candidate/helpers": "b" * 64}),
            dict(tpf_joint_text=changed),
        ):
            mock.write(plan_path, plan | updates)
            digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                read(binding | {"plan": digest})
        mock.write(plan_path, plan)
        prebuild.write_text(prebuild.read_text() + "# changed\n")
        with self.assertRaises(ValueError):
            read()


class Report(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.timing = self.root / "tpf-tri-768-pair.json"
        self.cost = self.root / "scorecard-allocations.json"

    def fixture(self, saved=18, step_saved=None):
        """Control takes 2300 s. The trial's extra 20 s of setup can erase its gain."""
        comparison = dict(
            matched_samples=1600,
            matched_rank_heights=1600,
            compiled_calls_per_run=51200,
            graphs_per_rank=1,
            matched_replay_ranks=8,
            lr_updates=200,
        )
        timing = dict(
            reference_job=9310,
            smoke_job=9712,
            depth=8,
            crop=768,
            world_size=8,
            updates=200,
            timed_updates=180,
            comparison=comparison,
        )
        rows, costs = [], []
        for i, role in enumerate(("original", "tiles")):
            step = 2059 - i * (saved if step_saved is None else step_saved)
            before = 100 + 20 * i
            total, timed = 2010.02 - i * saved, 1800 - i * saved
            job = 9714 + i
            seconds = 61 + before + step + 80
            rows.append(
                dict(
                    job=job,
                    prebuild=1,
                    allocation_s=seconds,
                    setup_s=54,
                    launch_s=7,
                    before_step_s=before,
                    step_s=step,
                    after_step_s=0,
                    validation_s=60,
                    postcheck_s=20,
                    all_updates_s=total,
                    timed_s=timed,
                )
            )
            costs.append(dict(job=job, ranks=8, elapsed_s=seconds))
            timing[role] = dict(
                job=job,
                timed_valid_tokens=810930,
                timed_seconds=timed,
                all_updates_seconds=total,
                coverage=dict(
                    ranks=8,
                    updates=200,
                    rank_updates=1600,
                    **tri.quality.dispatch_counts(200, 287, role),
                ),
            )
        mock.write(self.timing, timing)
        mock.write(self.cost, dict(version=1, jobs=costs))
        return rows

    def test_report(self):
        rows = self.fixture()
        self.assertIs(tri.validate(rows, self.root), rows)
        text = tri.report(rows, self.root)
        for fragment in (
            "| 9714 | 2300 | 61 | 100 | 2059 | 2010.02 | 80 |",
            "| 9715 | 2302 | 61 | 120 | 2041 | 1992.02 | 80 |",
            "+100.00 ms/update",
            "-0.09%",
            "2200 → 2302 s",
            "1,200 updates",
            "2200 → 2182 s",
            "budget of 18 s",
        ):
            self.assertIn(fragment, text)
        self.assertNotIn("repeat-", text)

    def test_no_recovery(self):
        for saved, rate in ((0, "+0.00"), (-18, "-100.00")):
            text = tri.report(self.fixture(saved), self.root)
            self.assertIn(rate + " ms/update", text)
            self.assertIn("no positive steady saving", text)
            self.assertIn("no margin for extra setup", text)
            self.assertNotIn("takes about", text)
        # Steady saving and the warm-launch budget are independent.
        text = tri.report(self.fixture(saved=18, step_saved=0), self.root)
        self.assertIn("1,200 updates", text)
        self.assertIn("no margin for extra setup", text)

    def test_clock_rows(self):
        a, b = self.fixture()
        for updates in (
            dict(job=9715),
            dict(prebuild=0),
            dict(before_step_s=0, step_s=2159),
            dict(step_s=2000, after_step_s=59),
            dict(launch_s=8),
            dict(timed_s=1799),
            dict(all_updates_s=2010),
            dict(extra=0),
        ):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                tri.validate([a | updates, b], self.root)
        for rows in ([a], [b, a], [a, a]):
            with self.assertRaises(ValueError):
                tri.validate(rows, self.root)

    def test_evidence(self):
        rows = self.fixture()
        pair = json.loads(self.timing.read_bytes())
        arm = pair["tiles"]
        for data in (
            dict(smoke_job=9571),
            dict(tiles=arm | {"timed_valid_tokens": 810929}),
            dict(tiles=arm | {"coverage": pair["original"]["coverage"]}),
            dict(comparison=pair["comparison"] | {"matched_replay_ranks": 7}),
        ):
            mock.write(self.timing, pair | data)
            with self.assertRaises(ValueError):
                tri.validate(rows, self.root)
        # The archived timing and clock can agree on an impossible interval.
        for timed in (0, arm["all_updates_seconds"]):
            changed = arm | dict(timed_seconds=timed)
            mock.write(self.timing, pair | dict(tiles=changed))
            with self.assertRaises(ValueError):
                tri.validate([rows[0], rows[1] | dict(timed_s=timed)], self.root)
        mock.write(self.timing, pair)
        a, b = json.loads(self.cost.read_bytes())["jobs"]
        for version, jobs in (
            (2, [a, b]),
            (True, [a, b]),
            (1.0, [a, b]),
            (1, [a]),
            (1, [a, b, b]),
            (1, [a | dict(job=9714.0), b]),
            (1, [a, b | dict(ranks=8.0)]),
            (1, [a, b | dict(ranks=16)]),
            (1, [a | dict(elapsed_s=2300.0), b]),
            (1, [a | dict(elapsed_s=2301), b]),
        ):
            mock.write(self.cost, dict(version=version, jobs=jobs))
            with self.assertRaises(ValueError):
                tri.validate(rows, self.root)


class Seed43(unittest.TestCase):
    def test_prebuild_and_bindings(self):
        launch = Path(__file__).with_name("launch.sh").read_text()
        changed = launch.replace(
            "import stack_joint_pair\n",
            "import stack_tri_seed_pair as stack_joint_pair\n",
        )
        helpers = "350aad04442320b58fa3d71b5e46f7d5a34965be7215b0cbfdbd464fbccd727f"

        def setup(root):
            tools = root / "candidate/src/scripts/openbind/profiling"
            tools.mkdir(parents=True)
            (tools / "launch.sh").write_text(changed)
            return dict(manifests={"candidate/helpers": helpers}, tpf_joint_text=TEXT)

        # Only the synthetic launcher is read. No scheduler commands run.
        with patch.object(seed.probe, "build", side_effect=setup):
            script = tri.emit(seed43=True)
            changed = launch
            with self.assertRaises(ValueError):
                tri.emit(seed43=True)
        values = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse(script).body
            if isinstance(n, ast.Assign)
            and n.targets[0].id in ("roster", "binding", "PREBUILD")
        }
        self.assertEqual(values["PREBUILD"], tri.PREBUILD43)
        self.assertNotEqual(values["PREBUILD"], clock.PREBUILD)
        self.assertEqual(
            values["binding"], dict(plan=seed.probe.PLAN, helpers=helpers, text=TEXT)
        )
        self.assertEqual(
            values["roster"],
            [
                (
                    job,
                    "qRiZgYvv",
                    "candidate",
                    "candidate-joint-" + role,
                    "stack-joint-pair",
                    True,
                )
                for job, role in ((9729, "original"), (9730, "tiles"))
            ],
        )

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.timing = self.root / "tpf-tri-seed43-768-pair.json"
        self.cost = self.root / "scorecard-allocations.json"
        self.record = seed.fixture()
        self.rows, self.ledger = [], []
        for role in ("original", "tiles"):
            arm = self.record[role]
            step = math.ceil(arm["all_updates_seconds"]) + 100
            row = dict(
                job=arm["job"],
                prebuild=1,
                allocation_s=step + 300,
                setup_s=44,
                launch_s=6,
                before_step_s=210,
                step_s=step,
                after_step_s=1,
                validation_s=29,
                postcheck_s=10,
                all_updates_s=arm["all_updates_seconds"],
                timed_s=arm["timed_seconds"],
            )
            self.rows.append(row)
            self.ledger.append(dict(job=arm["job"], ranks=8, elapsed_s=step + 300))
        mock.write(self.timing, self.record)
        mock.write(self.cost, dict(version=1, jobs=self.ledger))

    def test_seed_report(self):
        text = tri.report(self.rows, self.root, seed43=True)
        self.assertIn("training seed 43", text)
        self.assertIn("training seed 42", text)
        self.assertIn("tpf-tri-seed43-768-pair.json", text)
        self.assertIn("tpf-tri-seed43-768-clock.json", text)
        self.assertNotIn("tpf-tri-768-", text)
        for job in (9729, 9730):
            self.assertIn(f"| {job} |", text)

    def test_missing_and_changed_evidence(self):
        for path in (self.timing, self.cost):
            body = path.read_bytes()
            path.unlink()
            for fn in (tri.validate, tri.report):
                with self.assertRaises(ValueError):
                    fn(self.rows, self.root, seed43=True)
            path.write_bytes(body)
        for changes in (
            dict(parent_job=8051),
            dict(reference_job=9310),
            dict(dispatch_reference=9729),
        ):
            mock.write(self.timing, self.record | changes)
            with self.assertRaises(ValueError):
                tri.validate(self.rows, self.root, seed43=True)
        mock.write(self.timing, self.record)
        a, b = self.ledger
        for jobs in ([a], [a, b, b], [a, b | dict(job=9715)], [a | dict(ranks=1), b]):
            mock.write(self.cost, dict(version=1, jobs=jobs))
            with self.assertRaises(ValueError):
                tri.validate(self.rows, self.root, seed43=True)

    def test_bad_seed_rows(self):
        a, b = self.rows
        for changed in (
            dict(job=9714),
            dict(prebuild=0),
            dict(before_step_s=0, launch_s=216),
            dict(step_s=a["step_s"] - 1),
            dict(all_updates_s=1200),
            dict(timed_s=1),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                tri.validate([a | changed, b], self.root, seed43=True)
