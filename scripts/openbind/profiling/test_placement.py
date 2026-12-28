"""Offline tests of the isolated 16-rank placement patch and staged pilot shell."""

import ast
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PILOT = Path("scripts/openbind/pilot.sbatch")
BASELINE = Path("docs/research/baseline.py")
HOSTS = ("alpha", "beta", "gamma", "delta")


def config_function(path):
    # Exercise the config generator without importing the training stack.
    tree = ast.parse(path.read_bytes())
    fn = next(f for f in tree.body if getattr(f, "name", "") == "make_config")
    scope = {"deepcopy": deepcopy}
    exec(compile(ast.Module([fn], type_ignores=[]), str(path), "exec"), scope)
    return scope["make_config"]


# Simulate the three secondary hosts with separate temporary roots. Check the
# logical path before replacing it with each host's local filesystem equivalent.
MOCK = r"""
scontrol() {
  [[ "$*" == "show hostnames simulated" ]] || return 90
  printf '%s\n' "$HOSTS"
  return "${CONTROL_RC:-0}"
}
srun() {
  [[ "$1 $2 $3 $4" == "-N3 -n3 --ntasks-per-node=1 -c1" ]] || return 91
  [[ "$5 $6 $7" == "-w alpha,beta,delta --chdir=$STAGE" ]] || return 91
  [[ "$8 $9 ${10}" == "--exact --mpi=none --kill-on-bad-exit=0" ]] || return 92
  shift 10
  [[ $# == 6 && $1 == /bin/bash && $2 == -c ]] || return 93
  [[ $4 == scratch && $5 == "$base" ]] || return 93
  [[ $base == "$MOCK_FS/ob0-run.${OF3_SCRATCH_TAG:0:16}" ]] || return 94
  local host peer runtime pid status=0
  local -a pids=()
  echo "$6" >> "$ROOT/operations"
  for host in alpha beta delta; do
    peer="$ROOT/$host/${base##*/}"
    runtime=$RUNTIME
    if [[ $6 == stage && $host == beta ]]; then
      case $SCENARIO in
        collision) mkdir -m 700 "$peer"; touch "$peer/untouched" ;;
        bad_hash) runtime=2 ;;
      esac
    fi
    MOCK_FS="$ROOT/$host" RUNTIME="$runtime" /bin/bash -c "$3" "$4" "$peer" "$6" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  return "$status"
}
"""

AFTER_STAGE = r"""
[[ $PWD == "$base" && ! -v OF3_SCRATCH_TAG ]]
for host in alpha beta gamma delta; do
  dir="$ROOT/$host/${base##*/}"
  [[ -f $dir/ready && -d $dir/.of3-${scratch_tag:16} ]]
  [[ $(stat -c %a "$dir") == 700 ]]
done
echo ready >> "$ROOT/operations"
case $SCENARIO in
  training_failed) exit 23 ;;
  missing_marker) rmdir "$base/.of3-${scratch_tag:16}" ;;
  marker_link)
    marker="$base/.of3-${scratch_tag:16}"
    rmdir "$marker"
    ln -s "$ROOT" "$marker"
    ;;
  root_link)
    mv "$base" "$ROOT/saved"
    ln -s "$ROOT/saved" "$base"
    ;;
esac
"""


class PlacementTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "src"
        for path in (PILOT, BASELINE):
            target = self.src / path
            target.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / path, target)
        subprocess.run(
            ["git", "apply", HERE / "placement-4x4.patch"], cwd=self.src, check=True
        )

    def test_config(self):
        source = config_function(ROOT / BASELINE)
        candidate = config_function(self.src / BASELINE)
        base = {
            "dataset_configs": {
                "train": {"weighted-pdb": {"config": {"crop": {"token_crop": {}}}}}
            },
            "dataset_paths": {},
        }
        opts = dict(
            base=base,
            stage="compare",
            checkpoint="fixture.ckpt",
            output="unused",
            backend="cueq",
            crop=384,
            seed=42,
            precision="high",
            nodes=4,
            per_node=4,
        )
        for nodes, per in [(1, 8), (2, 4), (2, 8)]:
            old = dict(opts, nodes=nodes, per_node=per)
            self.assertEqual(source(**old), candidate(**old))
        fixed = source(**dict(opts, nodes=2, per_node=8))
        fixed["pl_trainer_args"].update(num_nodes=4, devices=4)
        self.assertEqual(candidate(**opts), fixed)
        self.assertEqual(fixed["data_module_args"]["epoch_len"], 3200)
        for change in [
            dict(crop=640),
            dict(seed=43),
            dict(stage="parent"),
            dict(per_node=8),
        ]:
            with self.assertRaisesRegex(ValueError, "4x4 compare"):
                candidate(**dict(opts, **change))

    def render(self, mode="off", stop="400"):
        # Use launch.sh's own sed commands only, before its scheduler invocation.
        launch = (HERE / "launch.sh").read_text()
        start = launch.index("\nsed -e ")
        check = 'bash -n "$attempt/job"'
        snippet = launch[start : launch.index(check, start) + len(check)]
        self.assertNotIn("sbatch --", snippet)
        subprocess.run(
            ["bash", "--noprofile", "--norc", "-euc", snippet],
            env=dict(
                PATH="/usr/bin:/bin",
                attempt=str(self.root),
                tools=str(self.src / "scripts/openbind/profiling"),
                mode=mode,
                STOP=stop,
            ),
            cwd=self.src,
            check=True,
        )
        return (self.root / "job").read_text()

    def test_launch_render(self):
        subprocess.run(["bash", "-n", self.src / PILOT], check=True)
        for mode, stop in [("off", "400"), ("nsys", "244")]:
            job = self.render(mode, stop)
            self.assertIn('run="$C/runs/', job)
            self.assertIn('sha256sum --quiet -c "$C/preflight/helpers"', job)
            self.assertIn('date -u +%FT%TZ\nsrun -N"$nodes"', job)
            self.assertNotIn("date -u +%FT%TZ\nsrun -N3", job)
            self.assertEqual('exec bash "$ATTEMPT/tools/rank.sh"' in job, mode != "off")

    def prepare(self):
        for host in HOSTS:
            (self.root / host).mkdir()
        stage = self.root / "stage"
        parent = stage / "runs/parent"
        (parent / "checkpoints").mkdir(parents=True)
        (parent / "checkpoints/last.ckpt").write_bytes(b"fixture")
        digest = hashlib.sha256(b"fixture").hexdigest()
        (parent / "verified.json").write_text(json.dumps(dict(sha256=digest)))
        (stage / "pilot.sha256").write_bytes(b"fixture")
        (stage / "pilot.verified").write_text(f"{digest}  pilot.sha256\n")
        env = stage / "env"
        env.mkdir()
        for runtime in (1, 2):
            path = env / f"runtime-{runtime}.tar"
            with tarfile.open(path, "w") as tar:
                tar.addfile(tarfile.TarInfo("ready"), io.BytesIO())
            checksum = (
                hashlib.sha256(path.read_bytes()).hexdigest()
                if runtime == 1
                else "0" * 64
            )
            path.with_suffix(".sha256").write_text(f"{checksum}  {path.name}\n")
        job = self.render().split('export PATH="', 1)[0]
        self.assertNotIn("exec python", job)
        self.assertIn('tar xf "runtime-$RUNTIME.tar"', job)
        self.script = (
            MOCK
            + job.replace("/tmp/ob0-run.", "$MOCK_FS/ob0-run.").replace(
                "ulimit -n 65536", ":"
            )
            + AFTER_STAGE
        )

    def simulate(self, scenario="", stage="compare", crop="384", **overrides):
        env = dict(
            PATH="/usr/bin:/bin",
            STAGE=str(self.root / "stage"),
            C=str(self.root),
            RUNTIME="1",
            OF3_TRAIN_SEED="42",
            OF3_PER_NODE="4",
            OF3_AUDIT_RANKS="16",
            SLURM_NTASKS="16",
            SLURM_JOB_NUM_NODES="4",
            SLURM_JOB_ID="0",
            SLURM_JOB_NODELIST="simulated",
            SLURMD_NODENAME="gamma",
            HOSTS="\n".join(HOSTS),
            SCENARIO=scenario,
            ROOT=str(self.root),
            MOCK_FS=str(self.root / "gamma"),
        )
        env.update(overrides)
        return subprocess.run(
            ["bash", "-c", self.script, "pilot", stage, "cueq", crop, "parent"],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )

    def test_invalid_hosts_and_shape(self):
        self.prepare()
        for changes in [
            dict(HOSTS="alpha\nbeta\ngamma\nbeta"),
            dict(HOSTS="alpha\nbeta\ngamma"),
            dict(HOSTS="alpha\nbeta\ngamma\ndelta\nextra"),
            dict(HOSTS="alpha\nbeta\ngamma\n-invalid"),
            dict(SLURMD_NODENAME="missing"),
            dict(CONTROL_RC="1"),
            dict(stage="parent"),
            dict(crop="640"),
            dict(OF3_TRAIN_SEED="43"),
            dict(OF3_PER_NODE="8"),
            dict(OF3_AUDIT_RANKS="8"),
            dict(SLURM_NTASKS="32"),
        ]:
            with self.subTest(changes=changes):
                self.assertNotEqual(self.simulate(**changes).returncode, 0)
                self.assertFalse((self.root / "operations").exists())
                self.assertFalse(list(self.root.glob("*/ob0-run.*")))

    def test_cleanup(self):
        self.prepare()
        for scenario, result in [("", 0), ("training_failed", 23), ("bad_hash", 1)]:
            with self.subTest(scenario=scenario):
                job = self.simulate(scenario)
                self.assertEqual(job.returncode, result, job.stderr)
                ledger = self.root / "operations"
                steps = (
                    ["stage", "cleanup"]
                    if scenario == "bad_hash"
                    else ["stage", "ready", "cleanup"]
                )
                self.assertEqual(ledger.read_text().splitlines(), steps)
                ledger.unlink()
                self.assertFalse(list(self.root.glob("*/ob0-run.*")))

    def test_refuse_unowned_scratch(self):
        self.prepare()
        for scenario in ["collision", "missing_marker", "root_link", "marker_link"]:
            with self.subTest(scenario=scenario):
                job = self.simulate(scenario)
                self.assertNotEqual(job.returncode, 0)
                self.assertIn("Failed to clean all owned", job.stderr)
                (left,) = list(self.root.glob("*/ob0-run.*"))
                if scenario == "collision":
                    self.assertTrue((left / "untouched").exists())
                else:
                    self.assertTrue((left / "ready").exists())
                if left.is_symlink():
                    left.unlink()
                else:
                    shutil.rmtree(left)


if __name__ == "__main__":
    unittest.main()
