"""Exercise the service launcher with no live transport or scheduler on PATH."""

import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "zip16_service.sh"
BASE = """set -euo pipefail
[[ ${BASH_SOURCE[0]} != "$0" ]] || exit 2
lead_cpu_stage() (
    [[ $2 == --overlap ]]
    cd "$1"
    for side in baseline candidate; do
        mkdir -p "snapshot/$side"/{preflight,src}
        (cd "snapshot/$side/src"; echo core > source; echo helper > tool
         sha256sum source > ../preflight/core
         sha256sum tool > ../preflight/helpers)
    done
    echo '#!/bin/bash' > lead_cpu.sbatch
    echo 'pre-overlay digest must stay private'
)
"""
OVERLAY = """
import hashlib, os, sys
from pathlib import Path
root = Path(sys.argv[2])
assert Path.cwd() == Path(__file__).resolve().parents[3]
assert sys.argv[1] == "stage" and (root / "lead_cpu.sbatch").is_file()
job = root / "lead_cpu.sbatch"
job.write_text("#!/bin/bash\\nexit 123\\n")
text = hashlib.sha256(job.read_bytes()).hexdigest() + "  lead_cpu.sbatch\\n"
(root / "sha256sums").write_text(text)
if os.getenv("LOCAL_BAD") == "file":
    job.write_text("# changed")
digest = hashlib.sha256(text.encode()).hexdigest()
print("0"*64 if os.getenv("LOCAL_BAD") == "digest" else digest)
"""
TRANSPORT = """
import os, shlex, sys
from pathlib import Path
assert sys.argv[1:5] == ['-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes']
assert sys.argv[5] == 'local-test'
args = shlex.split(sys.argv[6])
assert args[:2] == ["bash", "-c"] and args[3:5] == ["bash", "/data/fixture"]
args[4] = os.environ["FIXTURE"]
Path(args[4], "transport").touch()
if os.getenv("CONNECT_FAIL"):
    print(sys.argv[5], file=sys.stderr)
    sys.exit(255)
if os.getenv("REMOTE_BAD"):
    args[-1] = "f" * 64
if args[5] == "check":
    assert not sys.stdin.buffer.read()
os.execvp("bash", args)
"""
SLURM = """
case "${0##*/}" in
    sacct)
        [[ $* == '-nX -j 960'[23]' -o State,ExitCode -P' ]]
        if [[ $3 == "${INCOMPLETE:-}" ]]; then
            echo 'RUNNING|0:0'
        else
            echo 'COMPLETED|0:0'
        fi ;;
    sinfo)
        [[ $* == '-p main -N -h -t idle -o %N %T' ]]
        echo "worker-10 ${STATUS:-idle}" ;;
    squeue)
        [[ $* == '-ah -t PENDING -o %n' ]]
        if [[ -e $STAGE/checked ]]; then
            echo "${SECOND:-}"
        else
            echo "${PENDING:-}"
        fi
        : > "$STAGE/checked"
        [[ -z ${QUEUE_ERROR:-} ]] ;;
    scontrol)
        [[ $1 == show && $2 == hostnames ]]
        case "$3" in
            'worker-[1,10]') printf 'worker-1\\nworker-10\\n' ;;
            worker-1) echo worker-1 ;;
            worker-empty) exit 0 ;;
            *) echo worker-1; exit 1 ;;
        esac ;;
    sbatch)
        args='--parsable -p main -w worker-10 -N1 -n16 --ntasks-per-node=16 -c4'
        args+=' --mem=512G --time=01:00:00 -J of3-lead-cpu lead_cpu.sbatch'
        [[ $* == "$args" ]]
        [[ -z ${!SBATCH_@} && $PAIR_ROOT == "$PWD/snapshot" && $RUNTIME == 8399 ]]
        [[ $PARENT == parent-native-384-8433 && $AUDIT_384 == audit-8431 ]]
        echo "$*" >> "$STAGE/submissions"
        [[ -z ${FAIL_SUBMIT:-} ]]
        echo "${FAKE_ID:-9701}" ;;
    *) exit 2 ;;
esac
"""


class Launch(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        bin_dir = root / "bin"
        bin_dir.mkdir()
        for name in [
            "bash",
            "cat",
            "cmp",
            "cp",
            "dirname",
            "git",
            "grep",
            "gzip",
            "ls",
            "mkdir",
            "mktemp",
            "mv",
            "patch",
            "sed",
            "sha256sum",
            "tar",
            "tee",
        ]:
            (bin_dir / name).symlink_to(shutil.which(name))
        (bin_dir / "python3").symlink_to(sys.executable)
        for name in ("ssh", "sacct", "squeue", "sinfo", "scontrol", "sbatch"):
            exe = bin_dir / name
            exe.write_text(
                f"#!{sys.executable} -BS\n" + TRANSPORT
                if name == "ssh"
                else "#!/bin/bash\nset -euo pipefail\n" + SLURM
            )
            exe.chmod(0o700)
        self.script = root / "scripts/openbind/profiling" / SCRIPT.name
        self.script.parent.mkdir(parents=True)
        shutil.copyfile(SCRIPT, self.script)
        self.script.with_name("lead_cpu.sh").write_text(BASE)
        self.script.with_suffix(".py").write_text(OVERLAY)
        stage = self.stage = root / "private"
        self.profiling = stage / "profiling"
        self.ids = self.profiling / "repeat-1qKyfuzZ/submission/ids"
        self.ids.parent.mkdir(parents=True)
        self.ids.write_text("baseline clean-1 9602\ncandidate clean-1 9603\n")
        self.env = dict(
            PATH=str(bin_dir),
            OF3_HOST="local-test",
            OF3_STAGE="/data/fixture",
            FIXTURE=str(stage),
            SBATCH_GPUS="2",
            SBATCH_EXPORT="NONE",
            SBATCH_TIMELIMIT="1000",
        )
        self.submissions = stage / "submissions"
        (stage / "pilot.env").write_text('STAGE="$FIXTURE"\nSBATCH_GRES=gpu:8\n')
        (stage / "pilot.sha256").write_bytes(b"pilot")
        (stage / "pilot.verified").write_text(
            hashlib.sha256(b"pilot").hexdigest() + "  pilot.sha256\n"
        )
        parent = stage / "runs/parent-native-384-8433"
        replay = parent / "replay/epoch-00001"
        replay.mkdir(parents=True)
        (parent / "verified.json").write_text("{}")
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.tar").write_bytes(b"stub")
        for folder in (parent, stage / "env"):
            (folder / "runtime-8399.sha256").write_text("digest")
        audit = stage / "audit-8431"
        audit.mkdir()
        for rank in range(16):
            (audit / f"rank-{rank:05d}.jsonl").write_text("row")
            (replay / f"rank-{rank:05d}.pt").write_bytes(b"state")

    def launch(self, *args, ok=False, real_dry=False, **env):
        (self.stage / "checked").unlink(missing_ok=True)
        if real_dry:
            self.assertEqual(args[0], "dry")
        result = subprocess.run(
            ["bash", SCRIPT if real_dry else self.script, *args],
            cwd=self.stage,
            env=self.env | env,
            text=True,
            capture_output=True,
            timeout=60,
        )
        self.assertEqual(result.returncode == 0, ok, result.stderr + result.stdout)
        for marker in ("pre-overlay", str(self.stage), "local-test"):
            self.assertNotIn(marker, result.stdout)
            self.assertNotIn(marker, result.stderr)
        return result

    def test_real_dry(self):
        result = self.launch("dry", "worker-0", ok=True, real_dry=True, OF3_HOST="")
        self.assertEqual(len(re.findall(r"[0-9a-f]{64}", result.stdout)), 1)
        self.assertFalse((self.stage / "transport").exists())

    def test_bad_args_and_preflight_manifest(self):
        for args in (
            ("dry",),
            ("dry", "worker-1", "--overlap"),
            ("other", "worker-0"),
            ("submit", "worker-00"),
            ("submit", "worker-11"),
            ("check", "worker-[0-1]"),
        ):
            self.assertEqual(self.launch(*args).returncode, 2)
        for change in (
            dict(LOCAL_BAD="file"),
            dict(LOCAL_BAD="digest"),
            dict(OF3_STAGE="/data/fixture/../private"),
            dict(OF3_HOST="-o"),
        ):
            self.launch("submit", "worker-10", **change)
        self.assertFalse((self.stage / "transport").exists())

    def test_check_and_private_submit(self):
        out = self.launch("check", "worker-10", PENDING="worker-1", ok=True)
        self.assertIn("9602 and 9603", out.stdout)
        self.assertFalse(self.submissions.exists())
        self.assertFalse(list(self.profiling.glob("lead-*")))
        out = self.launch("submit", "worker-10", ok=True)
        header, folder, job = out.stdout.splitlines()
        self.assertRegex(folder, "^lead-[a-zA-Z0-9]{8}$")
        directory = self.profiling / folder
        self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
        digest = hashlib.sha256((directory / "sha256sums").read_bytes()).hexdigest()
        self.assertTrue(header.endswith(digest))
        self.assertEqual(job, "9701")
        self.assertEqual((directory / "id").read_text(), "9701\n")
        self.assertEqual(len(self.submissions.read_text().splitlines()), 1)

    def test_fail_closed(self):
        self.launch("check", "worker-10", CONNECT_FAIL="1")
        for changes in (
            dict(STATUS="allocated"),
            dict(INCOMPLETE="9602"),
            dict(INCOMPLETE="9603"),
            dict(PENDING="worker-[1,10]"),
            dict(SECOND="worker-[1,10]"),
            dict(PENDING="worker-empty"),
            dict(SECOND="worker-error"),
            dict(QUEUE_ERROR="1"),
            dict(REMOTE_BAD="1"),
        ):
            with self.subTest(changes=changes):
                self.launch("submit", "worker-10", **changes)
                self.assertFalse(self.submissions.exists())
        for path in (
            self.ids,
            self.stage / "pilot.sha256",
            self.stage / "env/runtime-8399.sha256",
            self.stage / "audit-8431/rank-00015.jsonl",
            self.stage / "runs/parent-native-384-8433/replay/epoch-00001/rank-00000.pt",
        ):
            before = path.read_bytes()
            path.write_bytes(b"")
            self.launch("check", "worker-10")
            path.write_bytes(before)
        self.assertFalse(self.submissions.exists())

    def test_rejected_submission(self):
        for changes in (dict(FAIL_SUBMIT="1"), dict(FAKE_ID="error")):
            self.launch("submit", "worker-10", **changes)
        self.assertEqual(len(self.submissions.read_text().splitlines()), 2)
        self.assertFalse(list(self.profiling.glob("lead-*/id")))


if __name__ == "__main__":
    unittest.main()
