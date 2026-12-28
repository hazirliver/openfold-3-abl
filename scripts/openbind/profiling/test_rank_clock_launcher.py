"""Offline checks on the exact replay stage, without Slurm, SSH or GPUs."""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CMD = ["bash", str(HERE / "rank_clock.sh")]


class LaunchTest(unittest.TestCase):
    def test_fail_closed(self):
        for args in (
            ["submit", "worker-11"],
            ["check", "worker-1", "extra"],
            ["test", "worker-0"],
            ["dry", "worker-0,worker-1"],
            ["dry", "worker-0", "--resume", "--entry"],
            ["dry", "worker-0", "--controls", "--resume"],
            ["dry", "worker-0", "--resume=on"],
            ["dry", "worker-0", "--boundary", "--resume"],
            ["dry", "worker-0", "--entry", "--boundary"],
            ["dry", "worker-0", "--boundary=on"],
            ["dry", "worker-0", "--reduce", "--boundary"],
            ["dry", "worker-0", "--reduce", "--resume"],
            ["dry", "worker-0", "--publish", "--reduce"],
            ["dry", "worker-0", "--restart", "--resume"],
            ["dry", "worker-0", "--publish", "--restart"],
            ["dry", "worker-0", "--restart=on"],
            ["dry", "worker-0", "--restart-recheck=on"],
            ["dry", "worker-0", "--restart-recheck", "--restart"],
            ["dry", "worker-0", "--reduce=on"],
            ["dry", "worker-0", "--stable=on"],
            ["dry", "worker-0", "--stable", "--reduce"],
            ["dry", "worker-0", "--boundary", "--stable"],
            ["dry", "worker-0", "--stable", "--restart"],
        ):
            self.assertEqual(subprocess.run(CMD + args).returncode, 2)

    def test_isolated_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # Inspect the generated launch files before automatic cleanup.
            shim = root / "sha256sum"
            shim.write_text("""#!/bin/bash
set -eu
if [[ $* == source.sha256 ]]; then
    second=$(cat selection)
    if [[ $second == details ]]; then second=clocked; fi
    if [[ $second == restart-recheck ]]; then
        cp recheck.sh "$TMPDIR/"
        second=repeat
    elif [[ $second =~ ^(entry|resume|boundary|reduce|stable|publish|restart)$ ]]; then
        second=repeat
    fi
    cp source.sha256 control.sh "$second.sh" rank_clock.sbatch selection "$TMPDIR/"
fi
exec /usr/bin/sha256sum "$@"
""")
            shim.chmod(0o700)
            env = dict(
                os.environ, PATH=folder + ":" + os.environ["PATH"], TMPDIR=folder
            )
            result = subprocess.check_output(
                CMD + ["dry", "worker-10"], text=True, env=env, cwd=root
            )
            manifest = (root / "source.sha256").read_bytes()
            self.assertEqual(
                result.strip(),
                "dry clock worker-10 " + hashlib.sha256(manifest).hexdigest(),
            )
            for name in ("check_replay", "verify_checkpoint", "summarize"):
                self.assertIn(f"  src/scripts/openbind/{name}.py\n".encode(), manifest)
            control = (root / "control.sh").read_text()
            clocked = (root / "clocked.sh").read_text()
            original = (HERE.parent / "pilot.sbatch").read_text()
            self.assertEqual(
                control,
                original.replace("$STAGE/src", "$ROOT/src").replace(
                    'run="$STAGE/runs/', 'run="$ROOT/$ROLE/runs/'
                ),
            )
            self.assertTrue(
                clocked.startswith(
                    control.replace(
                        "python scripts/openbind/pilot_rank.py",
                        "python -B -m scripts.openbind.profiling.rank_clock_replay",
                    )
                )
            )
            self.assertIn("check_replay.py", clocked[len(control) :])
            batch = (root / "rank_clock.sbatch").read_text()
            self.assertIn('for ROLE in control "$second"', batch)
            result = subprocess.check_output(
                CMD + ["dry", "worker-10", "--controls"], text=True, env=env, cwd=root
            )
            repeat = (root / "repeat.sh").read_text()
            self.assertTrue(repeat.startswith(control))
            self.assertNotIn("rank_clock_replay", repeat)
            self.assertIn("check_replay.py", repeat[len(control) :])
            self.assertNotEqual((root / "source.sha256").read_bytes(), manifest)
            self.assertNotIn("  clocked.sh", (root / "source.sha256").read_text())
            subprocess.check_output(
                CMD + ["dry", "worker-10", "--details"], text=True, env=env, cwd=root
            )
            self.assertEqual((root / "selection").read_text(), "details\n")
            self.assertEqual((root / "clocked.sh").read_text(), clocked)
            detailed = (root / "source.sha256").read_text()
            self.assertNotEqual(detailed.encode(), manifest)
            for module in ("init", "save"):
                self.assertIn(f"/rank_clock_{module}.py\n", detailed)
            subprocess.check_output(
                CMD + ["dry", "worker-10", "--entry"], text=True, env=env, cwd=root
            )
            self.assertEqual((root / "selection").read_text(), "entry\n")
            first = (root / "control.sh").read_text()
            self.assertIn(
                "exec python -B -m scripts.openbind.profiling.rank_clock_compare_entry",
                first,
            )
            self.assertTrue((root / "repeat.sh").read_text().startswith(first))
            for module in ("entry", "state", "compare_entry"):
                self.assertIn(
                    f"/rank_clock_{module}.py\n", (root / "source.sha256").read_text()
                )
            entry = (root / "source.sha256").read_text()
            second = (root / "repeat.sh").read_text()
            self.assertIn("check_replay.py", second[len(first) :])

            def hashes(text):
                rows = (line.split("  ", 1) for line in text.splitlines())
                return {name: digest for digest, name in rows}

            for mode, modules in (
                ("resume", ("uniform", "restore", "resume")),
                ("boundary", ("boundary",)),
                ("reduce", ("boundary", "reduce")),
                ("stable", ("boundary", "reduce", "stable")),
            ):
                result = subprocess.check_output(
                    CMD + ["dry", "worker-10", f"--{mode}"],
                    text=True,
                    env=env,
                    cwd=root,
                )
                self.assertEqual((root / "selection").read_text(), mode + "\n")
                self.assertEqual((root / "control.sh").read_text(), first)
                self.assertEqual((root / "repeat.sh").read_text(), second)
                staged = (root / "source.sha256").read_bytes()
                self.assertEqual(
                    result.strip(),
                    "dry clock worker-10 " + hashlib.sha256(staged).hexdigest(),
                )
                expected = hashes(entry)
                expected["selection"] = hashlib.sha256(
                    (mode + "\n").encode()
                ).hexdigest()
                for name in modules:
                    path = HERE / f"rank_clock_{name}.py"
                    key = f"src/scripts/openbind/profiling/{path.name}"
                    self.assertNotIn(key, expected)
                    expected[key] = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(hashes(staged.decode()), expected)
                self.assertIn(f"mkdir {mode} {mode}/control {mode}/repeat", batch)
            result = subprocess.check_output(
                CMD + ["dry", "worker-10", "--publish"], text=True, env=env, cwd=root
            )
            self.assertEqual((root / "selection").read_text(), "publish\n")
            publish = (root / "source.sha256").read_bytes()
            self.assertEqual(
                result.strip(),
                "dry clock worker-10 " + hashlib.sha256(publish).hexdigest(),
            )
            for name in ("control.sh", "repeat.sh"):
                shell = (root / name).read_text()
                self.assertIn("rank_clock_publication", shell)
                self.assertNotIn("rank_clock_compare_entry", shell)
            for name in ("publication", "local_save", "publish"):
                self.assertIn(f"rank_clock_{name}.py".encode(), publish)
            self.assertNotIn(b"rank_clock_resume.py", publish)
            result = subprocess.check_output(
                CMD + ["dry", "worker-10", "--restart"], text=True, env=env, cwd=root
            )
            self.assertEqual((root / "selection").read_text(), "restart\n")
            restart = (root / "source.sha256").read_bytes()
            self.assertEqual(
                result.strip(),
                "dry clock worker-10 " + hashlib.sha256(restart).hexdigest(),
            )
            expected = hashes(entry) | hashes(publish.decode())
            for module in ("resume", "restore", "uniform"):
                path = HERE / f"rank_clock_{module}.py"
                expected[f"src/scripts/openbind/profiling/{path.name}"] = (
                    hashlib.sha256(path.read_bytes()).hexdigest()
                )
            for path in ("selection", "control.sh", "repeat.sh"):
                expected[path] = hashlib.sha256((root / path).read_bytes()).hexdigest()
            self.assertEqual(hashes(restart.decode()), expected)
            common = (root / "control.sh").read_text()
            repeated = (root / "repeat.sh").read_text()
            self.assertTrue(repeated.startswith(common))
            self.assertIn("check_replay.py", repeated[len(common) :])
            self.assertNotIn("check_replay.py", common)
            # No pilot command or check changed between resume and restart.
            self.assertEqual(
                "".join(
                    line
                    for line in common.splitlines(keepends=True)
                    if not line.startswith("date -u ")
                ),
                first,
            )
            anchors = [
                "$ROLE srun",
                'srun -N"$nodes"',
                "rank_clock_compare_entry",
                "$ROLE trained",
                "verify_checkpoint.py",
                'echo "Verified',
                "$ROLE verified",
            ]
            self.assertEqual(
                [common.index(s) for s in anchors],
                sorted(common.index(s) for s in anchors),
            )
            self.assertEqual(common.count('>> "$ROOT/boundaries"'), 3)
            for pattern in (
                "resume|restart",
                "publish|restart",
                "entry|resume|boundary|reduce|stable|restart",
            ):
                self.assertGreaterEqual(batch.count(pattern), 2)
            for group in ("entry", "resume", "boundary", "reduce", "stable", "publish"):
                self.assertIn(
                    f"clocks+=({group}/{{control,repeat}}/rank-?.json)", batch
                )
            self.assertIn('endpoint.json result.json "${clocks[@]}"', batch)
            self.assertIn("replay cueq 384 node-cueq-384-8034 high", batch)
            self.assertIn("--time=00:20:00", batch)
            self.assertEqual(len(re.findall(r"(?m)^#SBATCH --nodes=1$", batch)), 1)

            result = subprocess.check_output(
                CMD + ["dry", "worker-10", "--restart-recheck"],
                text=True,
                env=env,
                cwd=root,
            )
            self.assertEqual((root / "selection").read_text(), "restart-recheck\n")
            self.assertEqual((root / "control.sh").read_text(), common)
            self.assertEqual((root / "repeat.sh").read_text(), common)
            final = (root / "recheck.sh").read_text()
            self.assertTrue(final.startswith(common))
            self.assertIn("extra_roles=(recheck)", batch)
            self.assertIn('for ROLE in control "$second" "${extra_roles[@]}"', batch)
            self.assertIn("{entry,resume,publish}/recheck/rank-?.json", batch)
            self.assertIn("repeat_vs_recheck.json recheck_vs_control.json", batch)
            staged = (root / "source.sha256").read_bytes()
            for name in ("repeat.sh", "selection", "recheck.sh"):
                expected[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
            self.assertEqual(hashes(staged.decode()), expected)
            self.assertEqual(
                result.strip(),
                "dry clock worker-10 " + hashlib.sha256(staged).hexdigest(),
            )

            # Execute only the appended CPU checks with a mock checkpoint reader.
            script = """set -euo pipefail
ROOT=$PWD
SLURM_JOB_ID=9901
python() {
    [[ $1 == scripts/openbind/check_replay.py && -z $CUDA_VISIBLE_DEVICES ]]
    [[ ! -f fail ]]
    printf '["%s","%s"]' "$2" "$3"
}
""" + final[len(common) :]
            subprocess.run(["bash", "-ec", script], cwd=root, check=True)
            for left, right, filename in (
                ("repeat", "control", "endpoint.json"),
                ("repeat", "recheck", "repeat_vs_recheck.json"),
                ("recheck", "control", "recheck_vs_control.json"),
            ):
                paths = [
                    str(root / role / "runs/replay-cueq-384-9901/checkpoints/last.ckpt")
                    for role in (left, right)
                ]
                self.assertEqual(
                    json.loads((root / filename).read_text()), [left, right, paths]
                )
            (root / "fail").touch()
            self.assertNotEqual(
                subprocess.run(["bash", "-ec", script], cwd=root).returncode, 0
            )


if __name__ == "__main__":
    unittest.main()
