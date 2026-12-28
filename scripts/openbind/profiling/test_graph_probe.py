"""Rehearse an isolated graph-node trace with no scheduler or GPU commands."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import graph_depth, rerun
from scripts.openbind.profiling.test_graph_depth import fixture, replaced, write


class GraphProbeTest(unittest.TestCase):
    command = [
        sys.executable,
        "-B",
        str(rerun.HERE / "rerun.py"),
        "--candidate-nsys",
        "--candidate-backend",
        "cueq",
        "--turbo-runtime",
        "8399",
        "--experiment",
        "graph-loop",
        "--shared-readinto",
        "--shared-prefetch",
        "8",
        "--node",
        "worker-0",
    ]

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        stage = cls.stage = Path(tmp.name)
        root = cls.root = stage / "trial"
        root.mkdir()
        result = subprocess.run(cls.command, capture_output=True, text=True, check=True)
        cls.plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        rerun.validate_graph_probe(cls.plan)
        # Repeat the dry rehearsal to inspect the actual generated job files.
        rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            candidate="cueq",
            turbo_runtime=8399,
            candidate_name="graph-loop",
            expected=[graph_depth.CLIP, graph_depth.GRAPH],
            experiment="graph-loop",
            shared_prefetch=8,
            shared_readinto=True,
        )
        write(root / "plan.json", cls.plan)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
        )
        attempt = cls.attempt = Path(
            (root / "candidate/plan/candidate-nsys").read_text().strip()
        )
        cls.job = (attempt / "job").read_text()
        bin_dir = stage / "bin"
        bin_dir.mkdir()
        (bin_dir / "python").symlink_to(sys.executable)
        cls.env = dict(
            PATH=f"{bin_dir}:{os.environ['PATH']}",
            STAGE=str(stage),
            PYTHONPATH=str(root / "candidate/src"),
            PYTHONDONTWRITEBYTECODE="1",
            PAIR_ROOT=str(root),
            ATTEMPT=str(attempt),
            crop="384",
            AUDIT_384="audit-8047",
            OF3_AUDIT_RANKS="8",
            OF3_TRAIN_SEED="42",
            OF3_PROBE_REFERENCE=rerun.GRAPH_PROBE_REFERENCE,
            PARENT="parent-cueq-384-8051",
            RUN_KEY="candidate-nsys",
            ARM="cueq",
            MODE="nsys",
            DETAIL_RANK="0",
            FIRST="232",
            LAST="238",
            STOP="244",
        )
        ref = cls.ref = stage / rerun.GRAPH_PROBE_REFERENCE
        base = ref.parents[1]
        base.mkdir(parents=True)
        clean, _ = fixture(base, "candidate-1", "9174", 8)
        (base / "preflight").mkdir()
        (base / "preflight/core").write_bytes(
            (root / "candidate/preflight/core").read_bytes()
        )
        parent = stage / "runs" / cls.env["PARENT"]
        parent.mkdir(parents=True)
        write(parent / "verified.json", dict(sha256="a" * 64))
        (stage / "env").mkdir()
        runtime = "runtime-8399.sha256"
        (stage / "env" / runtime).write_bytes((ref / runtime).read_bytes())
        run = cls.run_dir = root / "candidate/runs/compare-cueq-384-100"
        cls.env["run"] = str(run)
        (run / "metrics").mkdir(parents=True)
        (run / "runner.yaml").write_text(
            (ref / "runner.yaml").read_text().replace(str(ref), str(run))
        )
        (run / "inputs.sha256").write_text(
            (ref / "inputs.sha256")
            .read_text()
            .replace(rerun.sha(ref / "runner.yaml"), rerun.sha(run / "runner.yaml"))
        )
        audit = stage / "audit-8047"
        audit.mkdir()
        for name in (runtime, "dispatch.json"):
            (run / name).write_bytes((ref / name).read_bytes())
        (attempt / "job.log").write_bytes((clean / "job.log").read_bytes())
        for rank in range(8):
            out = attempt / f"rank-{rank}"
            out.mkdir()
            (out / "prefix").write_text("244")
            name = f"rank-{rank:05d}.jsonl"
            rows = (ref / "metrics" / name).read_text().splitlines()
            # A different physical GPU belongs to each new rank.
            start = dict(json.loads(rows[0]), device_assignment=f"{rank + 8:064x}")
            (run / "metrics" / (name + ".partial")).write_text(
                "\n".join([json.dumps(start), *rows[1:45]])
            )
            draw = json.loads(rows[1])["microbatches"][0]
            (audit / name).write_text(
                "".join(
                    json.dumps(
                        dict(
                            draw,
                            rank=rank,
                            epoch=i // 200,
                            batch_idx=i % 200,
                            datapoint_index=i,
                        )
                    )
                    + "\n"
                    for i in range(400)
                )
            )
        for suffix in ("nsys-rep", "sqlite"):
            (attempt / "rank-0" / f"window.{suffix}").write_text("report")

    def shell(self, snippet, **extra):
        return subprocess.run(
            ["bash", "--noprofile", "--norc", "-euc", snippet],
            cwd=self.stage,
            env=dict(self.env, **extra),
            capture_output=True,
            text=True,
        )

    def test_scope(self):
        self.assertEqual(self.plan["jobs"], [["candidate", "candidate-nsys", "nsys"]])
        self.assertEqual(
            self.plan["manifests"]["candidate/core"], graph_depth.CORE["baseline"]
        )
        for changes in (
            {"jobs": self.plan["jobs"] * 2},
            {"profiles": []},
            {"train_seed": 43},
            {"rank": 1},
            {"stop": 400},
            {"manifests": {}},
            {"graph_probe_reference": rerun.GRAPH_REFERENCE},
            {"cuda_graph_trace": "graph"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                rerun.validate_graph_probe(dict(self.plan, **changes))
        for flags in (
            ["--candidate-markers"],
            ["--profile"],
            ["--expandable"],
            ["--shared-prefetch", "12"],
            ["--node", "worker-0,worker-1"],
            ["--candidate-backend", "native"],
            ["--pairs", "2"],
            ["--train-seed", "43"],
            ["--crop", "640"],
            ["--seeds", "1"],
            ["--expect-call", "other"],
            ["--experiment", "group-index"],
        ):
            with self.subTest(flags=flags):
                result = subprocess.run([*self.command, *flags], capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_job(self):
        self.assertEqual(
            (self.attempt / "config").read_text().strip(), "cueq 384 nsys 232 238 244 0"
        )
        submission = self.root / "submission"
        self.assertEqual(
            (submission / "ids").read_text(), "candidate candidate-nsys 100\n"
        )
        (call,) = (submission / "commands").read_text().splitlines()
        self.assertIn("-N1 -n8 --ntasks-per-node=8", call)
        self.assertIn("-t 00:20:00", call)
        self.assertLess(self.job.index("nsys-support.sh"), self.job.index("\nsrun -N"))
        private = (self.attempt / "tools/rank.sh").read_text()
        original = (rerun.HERE / "rank.sh").read_text()
        self.assertEqual(private.count(" --cuda-graph-trace=node"), 1)
        self.assertEqual(private.replace(" --cuda-graph-trace=node", ""), original)
        self.assertNotIn("cuda-graph-trace", original)

    def test_worker_check_and_detail_rank(self):
        # Shell functions intercept every external profiling / training command.
        snippet = """
nsys() {
    case "$*" in
      "profile --help") echo "$SUPPORT" ;;
      "--version") echo version ;;
      *) echo "capture $*" ;;
    esac
}
nvidia-smi() { :; }
python() { echo "plain $*"; }
export -f nsys nvidia-smi python
bash "$ATTEMPT/tools/nsys-support.sh"
"""
        good = "--cuda-graph-trace=<graph | node>"
        supported = self.shell(snippet, SUPPORT=good)
        self.assertEqual(supported.returncode, 0, supported.stderr)
        for missing in ("--cuda-graph-trace=graph", "node", ""):
            self.assertNotEqual(self.shell(snippet, SUPPORT=missing).returncode, 0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "tools").symlink_to(self.attempt / "tools")
            result = self.shell(
                snippet
                + """
for r in {0..7}; do
    SLURM_PROCID=$r bash "$ATTEMPT/tools/rank.sh" config
done
""",
                ATTEMPT=temp,
                SUPPORT=good,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                result.stdout.count("capture profile --cuda-graph-trace=node"), 1
            )
            self.assertIn(
                "--export=sqlite -o " + temp + "/rank-0/window", result.stdout
            )
            self.assertEqual(result.stdout.count("plain "), 7)

    def test_archive(self):
        snippet = rerun.graph_probe_check(self.plan)
        result = self.shell(snippet)
        self.assertEqual(result.returncode, 0, result.stderr)
        for file, before, after in (
            (self.ref / "verified.json", '"global_step": 400', '"global_step": 399'),
            (self.ref / "runtime-8399.sha256", "d", "a"),
            (self.ref / "inputs.sha256", "a" * 64, "b" * 64),
            (self.ref.parents[1] / "preflight/core", "  ", "   "),
        ):
            with self.subTest(file=file), replaced(file, before, after):
                self.assertNotEqual(self.shell(snippet).returncode, 0)

    def test_prefix(self):
        attempt, run = self.attempt, self.run_dir
        snippet = self.job[
            self.job.index("audit=AUDIT_$crop") : self.job.index(
                'touch "$ATTEMPT/partial-verified"'
            )
        ]
        self.assertNotIn("srun", snippet)
        result = self.shell(snippet)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads((attempt / "prefix.json").read_text()),
            dict(first=201, last=244, ranks=8, matched=352),
        )
        trace = run / "metrics/rank-00007.jsonl.partial"
        for file, before, after in (
            (trace, '"batch_idx": 43', '"batch_idx": 44'),
            (trace, '"lr": 0.01', '"lr": 0.02'),
            (trace, '"finite": true', '"finite": false'),
            (trace, '"recycles": 1', '"recycles": 2'),
            (trace, '"bf16-mixed"', '"32"'),
            (trace, "H100", "H200"),
            (trace, f"{15:064x}", f"{8:064x}"),
            (run / "inputs.sha256", "b" * 64, "c" * 64),
            (run / "runner.yaml", "seed: 42", "seed: 43"),
            (run / "dispatch.json", "376", "375"),
            (run / "dispatch.json", "20", "19"),
            (self.ref / "dispatch.json", "328", "327"),
            (
                self.ref / "metrics/rank-00007.jsonl",
                '"batch_idx": 199',
                '"batch_idx": 198',
            ),
            (attempt / "rank-0/window.sqlite", "report", ""),
            (attempt / "job.log", "rank=7", "rank=6"),
            (attempt / "rank-7/prefix", "244", "243"),
        ):
            with self.subTest(file=file, before=before), replaced(file, before, after):
                self.assertNotEqual(self.shell(snippet).returncode, 0)
        extra = attempt / "rank-1/window.nsys-rep"
        try:
            extra.write_text("extra")
            self.assertNotEqual(self.shell(snippet).returncode, 0)
        finally:
            extra.unlink()
