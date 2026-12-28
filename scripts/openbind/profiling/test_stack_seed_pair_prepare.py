"""Exercise the seed-43 comparison launcher through a local-only transport."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun, stack_seed_pair
from scripts.openbind.profiling import stack_seed_pair_prepare as prep
from scripts.openbind.profiling import stack_seed_quality as quality
from scripts.openbind.profiling import test_stack_seed_stage as scheduler
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack_adds_pair import smoke
from scripts.openbind.profiling.test_stack_placement_reader import campaign
from scripts.openbind.profiling.test_stack_seed_evidence import calls
from scripts.openbind.profiling.test_stack_seed_replay import KEYS, PARENT, seed_inputs

WORKER = "worker-10"
SCRIPT = rerun.HERE / "stack_seed_compare.sh"
REMOTE = SCRIPT.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]

# Simulate a previously exported parent report. For both staged preflights,
# substitute the trust anchors of the synthetic files in the child interpreter.
PYTHON = """
if [[ $* == "-BS - 9634 9635 $PILOT_JOB" ]]; then
    [[ $PWD == "$FIXTURE" && $PYTHONPATH == "$FIXTURE/profiling/seed-sou8c36i/src" ]]
    cmp - "$READER"
    cat "$FIXTURE/approved"
elif [[ $PWD == "$FIXTURE"/profiling/repeat-* && $1 == -BS && $2 == -c ]]; then
    [[ $3 == *s.preflight* && $PYTHONPATH == candidate/src ]]
    { cat "$FIXTURE/header"; echo "$3"; } | "$PYTHON" -BS -
elif [[ $PWD == "$FIXTURE"/profiling/repeat-* && $1 == - ]]; then
    cat "$FIXTURE/header" - | PYTHONPATH=candidate/src "$PYTHON" -BS -
else
    exec "$PYTHON" "$@"
fi
"""

SUBMIT = """
[[ -z ${!SBATCH_@} && $STAGE == "$FIXTURE" && $PARENT == parent-cueq-384-"$PILOT_JOB" ]]
[[ $OF3_TRAIN_SEED == 43 && $OF3_AUDIT_RANKS == 8 && $RUNTIME == 8399 ]]
[[ $AUDIT_768 == audit-9635 && $AUDIT_384 == audit-9634 ]]
[[ $MODE == off && $STOP == 400 && $ARM == turbo ]]
[[ $OF3_OBSERVE == "$PAIR_ROOT/observations/$RUN_KEY" ]]
echo "$RUN_KEY $*" >> "$STAGE/submissions"
case "$RUN_KEY" in
    candidate-adds-original) echo 9800 ;;
    candidate-adds-fused) echo 9801 ;;
    *) exit 2 ;;
esac
"""


class Prepare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the seed-pilot test's allowlisted binary directory. It has
        # a local transport and scheduler stubs, no SSH or Slurm executables.
        mock = cls.mock = scheduler.SeedStage()
        cls.addClassCleanup(mock.doCleanups)
        mock.setUp()
        stage = cls.stage = mock.stage
        cls.bin = Path(mock.env["PATH"])
        for name in ("awk", "cp", "flock", "realpath", "sed", "tail", "touch", "wc"):
            (cls.bin / name).symlink_to(shutil.which(name))
        for name, source in {
            "python3": PYTHON,
            "sbatch": SUBMIT,
            "scontrol": """
                [[ $1 == show && $2 == hostnames && $3 != worker-bad ]]
                if [[ $3 == 'worker-[9-10]' ]]; then echo worker-9; echo worker-10
                else echo "$3"; fi
            """,
            "squeue": """
                [[ $* == '-ah -t PENDING -o %n' ]]
                if [[ $PWD == "$FIXTURE"/profiling/repeat-* ]]; then
                    echo "${LATE_PENDING:-}"
                else echo "${PENDING:-}"; fi
            """,
        }.items():
            (cls.bin / name).write_text("#!/bin/bash\nset -eu\n" + source)
        mock.env.update(PILOT_JOB=str(PARENT), SBATCH_GPUS="32")
        pilot = cls.pilot = mock.parent()
        (pilot / "parent.id").write_text(f"{PARENT}\n")
        (stage / f"{PARENT}.acct").write_text(f"{PARENT}|{scheduler.PARENT}\n")
        pins, _, digest = seed_inputs(stage)
        audit = stack_seed_pair.audit
        from unittest.mock import patch

        with patch.multiple(audit, **pins):
            write(pilot / "audits.json", audit.extract(stage, 9634, 9635))
            row = audit.extract(stage, 9634, 9635, PARENT)
        assert audit._hash(row, canonical=True) == digest
        cls.receipt = mock.root / "receipt.json"
        write(cls.receipt, row)
        write(stage / "approved", row)
        (stage / "header").write_text(
            "from scripts.openbind.profiling import stack_seed_audit as a\n"
            f"for k,v in {pins!r}.items(): setattr(a,k,v)\n"
        )
        (stage / "pilot.env").write_text('STAGE="$PWD"\n')
        (stage / "env/runtime-8399.tar").write_text("synthetic")
        ref = stage / rerun.PHASE_PROBE_REFERENCE
        campaign(ref.parents[2], 9310, 5)
        write(ref / "dispatch.json", calls(reference=True))
        smoke(stage)

    def setUp(self):
        self.mock.submissions.unlink(missing_ok=True)

    def launch(self, action, *, ok=True, **env):
        return self.mock.launch("compare", action, WORKER, self.receipt, ok=ok, **env)

    def test_invalid_request(self):
        for args in (
            ("submit", WORKER),
            ("submit", "worker-11", self.receipt),
            ("dry", "worker-2,worker-3"),
            ("check", WORKER, "missing"),
            ("resume", WORKER),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    self.mock.launch("compare", *args, ok=False).returncode, 2
                )
        for field, replacement in (
            ("seed", "42"),
            ("audit768", "9635.0"),
            ("matched_parent_samples", "1599"),
            ("parent_job", "9635"),
            ("replay_ranks", "7"),
            ("heights_sha256", '"bad"'),
        ):
            row = json.loads(self.receipt.read_bytes())
            with (
                self.subTest(field=field),
                replaced(
                    self.receipt,
                    f'"{field}": {json.dumps(row[field])}',
                    f'"{field}": {replacement}',
                ),
            ):
                self.launch("submit", ok=False)
        self.assertFalse(self.mock.submissions.exists())

    def test_dry_and_check(self):
        before = set(self.mock.profiling.iterdir())
        dry = self.mock.launch("compare", "dry", WORKER, OF3_HOST="")
        self.assertEqual(
            dry.stdout.splitlines()[:2],
            [
                "candidate candidate-adds-original 100",
                "candidate candidate-adds-fused 101",
            ],
        )
        result = self.launch("check", PENDING="worker-1")
        self.assertEqual(
            result.stdout.strip(), f"Verified seed-43 parent {PARENT} and idle worker"
        )
        self.assertFalse(self.mock.submissions.exists())
        self.assertEqual(set(self.mock.profiling.iterdir()), before)

    def test_recheck_parent(self):
        before = set(self.mock.profiling.iterdir())
        old = json.loads(self.receipt.read_bytes())["checkpoint_sha256"]
        with replaced(self.receipt, old, "1" * 64):
            changed = self.launch("submit", ok=False)
        self.assertIn("Parent differs from the approved pilot", changed.stderr)
        self.assertFalse(self.mock.submissions.exists())
        self.assertEqual(set(self.mock.profiling.iterdir()), before)

    def test_placement_and_prerequisites(self):
        # Rehearse repeated failures in the exact remote payload without
        # preparing another full archive or invoking the transport each time.
        def reject(phase, **env):
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    REMOTE,
                    "bash",
                    self.stage,
                    "submit",
                    WORKER,
                    str(PARENT),
                ],
                env=self.mock.env | env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(
                result.stderr.strip(), f"Seed-43 comparison failed during {phase}"
            )
            self.assertFalse(result.stdout)

        before = set(self.mock.profiling.iterdir())
        for conflict in ("worker-10", "worker-[9-10]", "worker-bad"):
            reject("placement", PENDING=conflict)
        for info in (
            scheduler.H100.replace("idle", "mix"),
            scheduler.H100.replace(":8(", ":4("),
        ):
            reject("placement", INFO=info)
        with replaced(self.pilot / "parent.id", str(PARENT), "9999"):
            reject("inputs")
        path = self.stage / "audit-9635/rank-00007.jsonl"
        with replaced(path, path.read_text(), ""):
            reject("inputs")
        self.assertEqual(set(self.mock.profiling.iterdir()), before)
        self.assertFalse(self.mock.submissions.exists())

    def test_late_reservation(self):
        failed = self.launch("submit", ok=False, LATE_PENDING="worker-[9-10]")
        self.assertIn("failed during placement", failed.stderr)
        root = self.mock.profiling / failed.stdout.strip()
        self.assertTrue((root / "plan.json").is_file())
        self.assertFalse((root / "submission").exists())
        self.assertFalse(self.mock.submissions.exists())

    def test_submit(self):
        result = self.launch("submit")
        folder, first, second = result.stdout.splitlines()
        self.assertRegex(folder, r"^repeat-[A-Za-z0-9]{8}$")
        root = self.mock.profiling / folder
        self.assertEqual(
            (first, second),
            (
                "candidate candidate-adds-original 9800",
                "candidate candidate-adds-fused 9801",
            ),
        )
        self.assertEqual(
            (root / "submission/ids").read_text().splitlines(), [first, second]
        )
        self.assertFalse((root / "submission/profiles").exists())
        self.assertFalse((root / "baseline/plan").exists())
        plan = json.loads((root / "plan.json").read_bytes())
        stack_seed_pair.stage(root, plan)
        self.assertEqual(quality.snapshot(root), quality.SNAPSHOT)
        self.assertEqual(
            plan["seed_receipt_sha256"],
            stack_seed_pair.audit._hash(
                json.loads(self.receipt.read_bytes()), canonical=True
            ),
        )
        attempts = self.mock.submissions.read_text().splitlines()
        for key, args in zip(KEYS, attempts, strict=True):
            self.assertTrue(args.startswith(f"{key} --parsable "))
            self.assertIn("-N1 -n8 --ntasks-per-node=8", args)
            self.assertIn(
                "--gres=gpu:nvidia_h100_80gb_hbm3:8 -t 01:00:00 -w worker-10", args
            )
            self.assertTrue(
                args.endswith(f" compare turbo 768 parent-cueq-384-{PARENT} high")
            )
            job = (compare_runs.attempt(root, "candidate", key) / "job").read_text()
            self.assertIn("stack_seed_pair.postcheck(", job)
            self.assertEqual(
                job.count(
                    "exec python scripts/openbind/profiling/stack_adds_pair_rank.py"
                ),
                1,
            )
        self.assertNotIn("--dependency=", attempts[0])
        self.assertIn(
            "--dependency=afterok:9800 --kill-on-invalid-dep=yes", attempts[1]
        )

    def test_reject_changed_edits(self):
        with self.assertRaises(ValueError):
            prep.build(self.stage, PARENT, "a" * 64)
        path = self.mock.root / "changed.py"
        for text in ("", "key = 0\nkey = 0\n"):
            path.write_text(text)
            with self.assertRaises(ValueError):
                prep.rewrite(path, {"key = 0": "key = 1"})
            self.assertEqual(path.read_text(), text)
