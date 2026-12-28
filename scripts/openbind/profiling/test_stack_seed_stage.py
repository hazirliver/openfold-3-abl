"""Exercise seed 43 staging and both launchers with local-only Slurm fixtures."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import stack_seed_stage as builder

HERE = Path(__file__).resolve().parent
MANIFEST = "ac18ac6085cc5907fb0e1ae4986d3cfb8cc355185cfc1d873cab16c5a8a74f5a"
AUDIT = "COMPLETED|0:0|32|1|75|256G|cpu=32"
PARENT = "COMPLETED|0:0|64|1|60|512G|cpu=64,gres/gpu=8"
H100 = "worker-10 idle gpu:nvidia_h100_80gb_hbm3:8(S:0-1)"
NODES = ("worker-0", "worker-10")

# Transport only accepts the two scripts' encoded shell, mapped into a tempdir.
TRANSPORT = """
import os, shlex, sys
args = shlex.split(sys.argv[-1])
assert sys.argv[-2] == "local-test"
assert args[:2] == ["bash", "-c"] and args[3:5] == ["bash", "/data/fixture"]
args[4] = os.environ["FIXTURE"]
os.execvp("bash", args)
"""

# The real reader's numerical checks have separate fixtures. Here, verify its
# exact stdin and arguments before emulating just its two successful outputs.
PYTHON = """
if [[ $* == '-BS - 9634 9635'* && -z ${REAL_READER:-} ]]; then
    [[ $PWD == "$FIXTURE" && $PYTHONPATH == "$FIXTURE/profiling/seed-sou8c36i/src" ]]
    cmp - "$READER"
    case "$*" in
        '-BS - 9634 9635') echo '{"seed":43,"ranks":8}' ;;
        '-BS - 9634 9635 9700') echo '{"seed":43,"ranks":8,"parent_job":9700}' ;;
        *) exit 2 ;;
    esac
else
    exec "$PYTHON" "$@"
fi
"""
SUBMIT = """
echo "$*" >> "$STAGE/submissions"
[[ -z ${FAIL_SUBMIT:-} ]]
case "$*" in
    *' audit.sbatch '*)
        [[ -z ${SBATCH_GRES:-} && -z ${SBATCH_GPUS:-} && -z ${SBATCH_GPUS_PER_NODE:-} ]]
        [[ ${!#} == 384 ]] && echo 9634 || echo 9635 ;;
    *' parent.sbatch parent cueq 384') echo 9700 ;;
    *) exit 2 ;;
esac
"""


class SeedStage(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.stage = self.root / "stage"
        self.profiling = self.stage / "profiling"
        self.profiling.mkdir(parents=True)
        self.submissions = self.stage / "submissions"
        # No inherited environment, transport, scheduler or GPU executable.
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        for name in [
            "bash",
            "cat",
            "cmp",
            "cut",
            "dirname",
            "git",
            "grep",
            "gzip",
            "mkdir",
            "mktemp",
            "sha256sum",
            "tar",
            "tee",
        ]:
            (bin_dir / name).symlink_to(shutil.which(name))
        for name, body in {
            "ssh": TRANSPORT,
            "python3": PYTHON,
            "sinfo": 'echo "$INFO"',
            "squeue": 'echo "${PENDING:-}"',
            "scontrol": (
                '[[ $1 == show && $2 == hostnames && $3 != worker-bad ]]; echo "$3"'
            ),
            "sbatch": SUBMIT,
            "sacct": '[[ $1 == -nXP && $2 == -j ]]; cat "$STAGE/$3.acct"',
        }.items():
            path = bin_dir / name
            shebang = (
                f"#!{sys.executable} -BS" if name == "ssh" else "#!/bin/bash\nset -eu"
            )
            path.write_text(shebang + "\n" + body + "\n")
            path.chmod(0o700)
        self.env = dict(
            PATH=str(bin_dir),
            HOME=str(self.root),
            TMPDIR=str(self.root),
            FIXTURE=str(self.stage),
            OF3_STAGE="/data/fixture",
            OF3_HOST="local-test",
            INFO=H100,
            PYTHON=sys.executable,
            READER=str(HERE / "stack_seed_audit.py"),
        )

    def launch(self, script, *args, ok=True, **env):
        proc = subprocess.run(
            ["bash", HERE / f"stack_seed_{script}.sh", *args],
            cwd=self.root,
            env=self.env | env,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=40,
        )
        self.assertEqual(proc.returncode == 0, ok, proc.stdout + proc.stderr)
        return proc

    def test_dry_and_arguments(self):
        for script, args, expected in (
            ("parent", ["worker-10"], "384 tokens, 200 updates, 60 minutes"),
            ("prepare", NODES, MANIFEST),
        ):
            output = self.launch(script, "dry", *args, OF3_HOST="").stdout
            self.assertIn(expected, output)
        for script, args in (
            ("prepare", ["submit", "worker-0", "worker-0"]),
            ("prepare", ["submit", "worker-0", "worker-11"]),
            ("prepare", ["export", *NODES]),
            ("parent", ["export", "9635"]),
            ("parent", ["submit", *NODES]),
            ("parent", ["submit", "worker-00"]),
            ("parent", ["submit", "worker-0,worker-1"]),
            ("parent", ["check", "worker-11"]),
            ("parent", ["resume", "worker-0"]),
        ):
            with self.subTest(args=args):
                p = self.launch(script, *args, ok=False)
                self.assertEqual(p.returncode, 2)
        self.assertFalse(self.submissions.exists())

    def test_staged_source(self):
        folder = self.profiling
        self.assertEqual(builder.stage(folder), MANIFEST)
        manifest = folder / "manifest.sha256"
        self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), MANIFEST)
        for batch in ("audit.sbatch", "parent.sbatch"):
            text = (folder / batch).read_text()
            self.assertIn("RUNTIME=8399 OF3_TRAIN_SEED=43 OF3_AUDIT_RANKS=8", text)
            self.assertIn("$SLURM_NTASKS == 8 && $SLURM_JOB_NUM_NODES == 1", text)
            self.assertIn("sha256sum --quiet -c manifest.sha256", text)
            self.assertIn('export OF3_SOURCE="$PWD/src"', text)
        self.assertNotIn("$STAGE/src", (folder / "parent.sbatch").read_text())
        original = (HERE.parent / "audit_loader.py").read_text()
        patched = (folder / "src/scripts/openbind/audit_loader.py").read_text()
        self.assertEqual(
            patched.replace(
                '        "height": int(batch["atom_mask"].shape[-1]),\n', ""
            ),
            original,
        )
        with self.assertRaises(ValueError):
            builder.stage(folder)
        with self.assertRaises(ValueError):
            builder.replace_once("xx", "x", "a")
        link = self.root / "linked"
        empty = self.root / "empty"
        empty.mkdir()
        link.symlink_to(empty)
        with self.assertRaises(ValueError):
            builder.stage(link)

    def test_cpu_prerequisites_and_bounds(self):
        self.env.update(
            INFO="worker-0 idle\nworker-10 idle",
            SBATCH_GRES="gpu:8",
            SBATCH_GPUS="8",
            SBATCH_GPUS_PER_NODE="8",
        )
        for name in (
            "pilot.env",
            "pilot.verified",
            "pilot/train_pdb_subset.yaml",
            "env/runtime-8399.tar",
            "env/runtime-8399.sha256",
            "runs/parent-cueq-384-8051/verified.json",
            *(f"audit-{j}/rank-{r:05d}.jsonl" for j in (8047, 8050) for r in range(8)),
        ):
            f = self.stage / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("fixture\n")
        missing = self.stage / "audit-8050/rank-00007.jsonl"
        missing.write_text("")
        self.launch("prepare", "submit", *NODES, ok=False)
        missing.write_text("fixture\n")
        self.launch("prepare", "submit", *NODES, ok=False, PENDING="worker-10")
        self.launch("prepare", "submit", *NODES, ok=False, PENDING="worker-bad")
        self.launch("prepare", "check", *NODES)
        self.assertFalse(self.submissions.exists())
        self.assertFalse(list(self.profiling.iterdir()))
        self.launch("prepare", "submit", *NODES)
        (folder,) = self.profiling.iterdir()
        calls = self.submissions.read_text().splitlines()
        self.assertEqual(len(calls), 2)
        for i, (node, crop) in enumerate(zip(NODES, (384, 768), strict=True)):
            self.assertEqual((folder / f"{crop}.id").read_text(), f"{9634 + i}\n")
            self.assertIn("-N1 -n8 --ntasks-per-node=8 -c4 --mem=256G", calls[i])
            self.assertIn(f"-w {node} -p main --time=01:15:00", calls[i])
            self.assertTrue(calls[i].endswith(f"audit.sbatch {crop}"))
            self.assertNotIn("gpu", calls[i])

    def parent(self):
        folder = self.profiling / "seed-sou8c36i"
        folder.mkdir()
        self.assertEqual(builder.stage(folder), MANIFEST)
        for job, crop in ((9634, 384), (9635, 768)):
            (folder / f"{crop}.id").write_text(f"{job}\n")
            (self.stage / f"{job}.acct").write_text(f"{job}|{AUDIT}\n")
        return folder

    def test_parent_prerequisites(self):
        folder = self.parent()
        submit = ("parent", "submit", "worker-10")
        self.launch(*submit, ok=False, REAL_READER="1")
        for env in (
            dict(INFO=H100.replace(":8(", ":4(")),
            dict(INFO=H100.replace("idle", "alloc")),
            dict(PENDING="worker-10"),
        ):
            self.launch(*submit, ok=False, **env)
        acct = self.stage / "9635.acct"
        acct.unlink()
        self.launch(*submit, ok=False)
        for bad in (
            "FAILED|1:0|32|1|75|256G|cpu=32",
            AUDIT + ",gres/gpu=1",
            AUDIT.replace("|32|", "|64|"),
            AUDIT.replace("|75|", "|90|"),
        ):
            acct.write_text("9635|" + bad)
            self.launch(*submit, ok=False)
        acct.write_text("9635|" + AUDIT)
        for name in ("384.id", "manifest.sha256", "parent.sbatch"):
            path = folder / name
            before = path.read_bytes()
            path.write_bytes(before + b"changed")
            self.launch(*submit, ok=False)
            path.write_bytes(before)
        receipt = self.launch("parent", "check", "worker-10")
        self.assertEqual(json.loads(receipt.stdout), dict(seed=43, ranks=8))
        self.assertFalse(self.submissions.exists())
        self.assertFalse((folder / "submission.lock").exists())

    def test_completed_audits_without_idle_worker(self):
        folder = self.parent()
        self.launch("parent", "check", "worker-10", INFO="", ok=False)
        self.launch("parent", "audits", "worker-10", ok=False)
        receipt = self.launch("parent", "audits", INFO="", PENDING="worker-10")
        self.assertEqual(json.loads(receipt.stdout), dict(seed=43, ranks=8))
        (self.stage / "9635.acct").write_text(
            "9635|" + AUDIT.replace("COMPLETED", "RUNNING")
        )
        self.launch("parent", "audits", ok=False)
        self.assertFalse(self.submissions.exists())
        self.assertFalse((folder / "submission.lock").exists())

    def test_parent_submit_and_verified_export(self):
        folder = self.parent()
        submit = ("parent", "submit", "worker-10")
        self.launch(*submit)
        self.assertEqual((folder / "parent.id").read_text(), "9700\n")
        self.assertTrue((folder / "submission.lock").is_dir())
        self.launch(*submit, ok=False)
        (call,) = self.submissions.read_text().splitlines()
        self.assertIn("-N1 -n8 --ntasks-per-node=8 -c8 --mem=512G -w worker-10", call)
        self.assertIn("--gres=gpu:nvidia_h100_80gb_hbm3:8 --time=01:00:00", call)
        self.assertTrue(call.endswith("parent.sbatch parent cueq 384"))
        export = ("parent", "export", "9700")
        self.launch("parent", "export", "9701", ok=False)
        acct = self.stage / "9700.acct"
        for bad in (
            PARENT.replace("=8", "=4"),
            PARENT + "0",
            PARENT.replace("COMPLETED", "FAILED"),
        ):
            acct.write_text(f"9700|{bad}\n")
            self.launch(*export, ok=False)
        acct.write_text(f"9700|{PARENT}\n")
        result = json.loads(self.launch(*export).stdout)
        self.assertEqual(result, dict(seed=43, ranks=8, parent_job=9700))
        (folder / "audits.json").write_text("{}")
        self.launch(*export, ok=False)
        (folder / "audits.json").write_text('{"seed":42,"ranks":8}')
        self.launch(*export, ok=False)

    def test_ambiguous_submission_is_locked(self):
        folder = self.parent()
        submit = ("parent", "submit", "worker-10")
        self.launch(*submit, ok=False, FAIL_SUBMIT="1")
        self.assertTrue((folder / "submission.lock").is_dir())
        (folder / "parent.id").unlink(missing_ok=True)
        self.launch(*submit, ok=False)
        self.assertEqual(len(self.submissions.read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
