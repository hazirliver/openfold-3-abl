"""Exercise matched stack-loop timing, collection and local archive selection."""

import io
import json
import shlex
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import (
    collect,
    rerun,
    suite,
    test_suite,
    training,
)
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_observations import fixture as observer


def dispatch(arm):
    active = int(arm != "native")
    calls = {
        rerun.NORM_CALL: 492 * active,
        rerun.GRAD_CALL: 468 * active,
        rerun.PREP_CALL: active,
        rerun.CHUNK_CALL: 32 * active,
        "_attention": 1,
        "_combine_projections": 1,
    }
    if active:
        calls.update(
            turbo_attention=360,
            turbo_trimul=360,
            turbo_trimul_fallback=16,
            _cueq_triangle_attn=16,
        )
    if arm == "candidate":
        calls[rerun.CLIP_CALL] = 1
    return calls


def continuation(root, side, key, job):
    """Adapt the existing suite's synthetic metrics to the fixed 768 layout."""
    arm = key.split("-")[0]
    backend = "native" if arm == "native" else "turbo"
    base = root / side
    directory = base / "runs" / f"compare-{backend}-768-{job}"
    (base / arm).rename(directory)
    attempt = base / f"{backend}-768-off.{job}"
    attempt.mkdir()
    (base / "plan" / key).write_text(str(attempt))
    (attempt / "run").write_text(str(directory))
    (attempt / "verified").touch()
    (attempt / "job.log").write_text(
        "".join(
            f"OF3_PREFETCH rank={r} workers=1 depth=8 persistent=False\n"
            for r in range(8)
        )
    )
    write(directory / "verified.json", dict(sha256=arm, global_step=400, next_epoch=2))
    write(directory / "dispatch.json", dispatch(arm))
    observations = root / "observations" / key
    observations.mkdir(parents=True)
    for rank in range(8):
        path = directory / "metrics" / f"rank-{rank:05d}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["turbo_backend"] = "turbo" if backend == "turbo" else None
        for row in rows[1:-2]:
            row["microbatches"][0]["tokens"] = 768
        rows[-2]["timed_seconds"] = 360
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        sample = dict(observer(), job=str(job), rank=rank, local=rank, device=str(rank))
        write(observations / f"gpu-{rank:05d}.json", sample)
        if backend == "turbo":
            write(
                directory / f"chunk-{rank:05d}.json",
                [
                    dict(
                        rank=rank,
                        step=i,
                        height=i * 10 + rank,
                        calls=32,
                        graphs=1,
                        backend="inductor",
                        threads=2,
                        smoke=False,
                    )
                    for i in range(201, 401)
                ],
            )
    summary = suite.load_run(directory)[0]
    write(directory / "summary.json", summary)
    write(
        attempt / "audit.json",
        dict(
            epochs=[{}, dict(input_hashes=summary["input_hashes"])],
            matches=[dict(run=directory.name, epoch=1, matched_samples=1600)],
        ),
    )
    return directory


class StackLoopCollection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        root = cls.root = temp / "profiling/repeat-TEST0001"
        root.mkdir(parents=True)
        plan = cls.plan = rerun.prepare(
            root,
            "suite",
            rerun.BASE,
            1,
            crop=768,
            candidate="turbo",
            turbo_runtime=8399,
            experiment="stack-loop",
            shared_prefetch=8,
            matched_screen=True,
            seeds=5,
        )
        plan.update(
            nodes=1,
            per_node=8,
            train_seed=42,
            observe=1,
            observation_hashes=True,
            curve_exports=True,
        )
        write(root / "plan.json", plan)
        test_suite.SuiteTest.make_runs(cls, plan["arms"])
        ids, cls.dirs = [], {}
        for job, (side, key, _) in enumerate(plan["jobs"], 101):
            ids.append(f"{side} {key} {job}\n")
            cls.dirs[key.split("-")[0]] = continuation(root, side, key, job)
        (root / "submission").mkdir()
        (root / "submission/ids").write_text(
            "".join(ids) + "analysis timing 104\nanalysis quality 105\n"
        )
        cls.data = suite.timings(root, plan)
        training.export(root, plan)
        suite.report(root, plan, cls.data, suite.quality(root, plan, cls.data))

    def test_coverage(self):
        self.assertNotIn("chunk_coverage", self.data["native"][0])
        coverage = self.data["turbo"][0]["chunk_coverage"]
        self.assertEqual(coverage, self.data["candidate"][0]["chunk_coverage"])
        self.assertEqual(coverage["rank_updates"], 1600)
        self.assertEqual(coverage["compiled_calls"], 51200)
        self.assertEqual(coverage["graphs_per_rank"], 1)
        self.assertIn("51,200", (self.root / "comparison.md").read_text())
        self.assertEqual(len(list(self.root.glob("quality/*/*/scores.json"))), 15)
        collect.check_sources(self.root, self.plan)
        for change in (
            dict(pairs=2),
            dict(seeds=[0]),
            dict(nodes=2, per_node=4),
            dict(stack_loop=True),
            dict(shared_prefetch=12),
            dict(train_seed=43),
            dict(crop=640),
            dict(chunk_dispatch_sha256=rerun.STACK_HOOKS),
            dict(turbo_runtime=8181),
            dict(expected_calls=[rerun.PREP_CALL, rerun.CHUNK_CALL]),
            dict(changes={}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                collect.check_sources(self.root, self.plan | change)

    def test_dispatch(self):
        for arm, directory in self.dirs.items():
            calls = dispatch(arm)
            with self.assertRaises(ValueError):
                suite.check_chunks(self.plan, arm, calls, directory, smoke=True)
            for key in (
                rerun.NORM_CALL,
                rerun.GRAD_CALL,
                rerun.PREP_CALL,
                rerun.CHUNK_CALL,
                rerun.CLIP_CALL,
            ):
                wrong = {**calls, key: calls.get(key, 0) + 1}
                with self.subTest(arm=arm, key=key), self.assertRaises(ValueError):
                    suite.check_hybrid(self.plan, arm, wrong)
                if key in calls:
                    missing = {k: v for k, v in calls.items() if k != key}
                    with self.assertRaises(ValueError):
                        suite.check_chunks(self.plan, arm, missing, directory)
        native = self.dirs["native"] / "chunk-00000.json"
        native.write_text("[]")
        try:
            with self.assertRaises(ValueError):
                collect.verify(self.root)
        finally:
            native.unlink()

    def test_shared_dispatch_source(self):
        paths = [
            self.root / side / "preflight/helpers" for side in ("baseline", "candidate")
        ]
        with (
            replaced(paths[0], rerun.LOOP_STACK_HOOKS, rerun.STACK_HOOKS),
            replaced(paths[1], rerun.LOOP_STACK_HOOKS, rerun.STACK_HOOKS),
        ):
            # Matching helper manifests alone cannot prove the correct callback.
            hashes = self.plan["manifests"] | {
                f"{p.parents[1].name}/helpers": rerun.sha(p) for p in paths
            }
            with self.assertRaisesRegex(ValueError, "compiled chunk source"):
                collect.check_sources(self.root, self.plan | dict(manifests=hashes))

    def test_changed_heights(self):
        name = "chunk-00007.json"
        last = self.dirs["candidate"] / name
        old, new = '"height": 4007', '"height": 4006'
        with replaced(last, old, new):
            for verify in (
                lambda: suite.timings(self.root, self.plan),
                lambda: collect.verify(self.root),
            ):
                with self.assertRaisesRegex(ValueError, "heights"):
                    verify()
            with (
                replaced(self.dirs["turbo"] / name, old, new),
                self.assertRaisesRegex(ValueError, "coverage differs"),
            ):
                collect.verify(self.root)
        for arm in ("turbo", "candidate"):
            path = self.dirs[arm] / name
            with (
                replaced(path, '"graphs": 1', '"graphs": 2'),
                self.assertRaises(ValueError),
            ):
                collect.verify(self.root)
            hidden = path.with_suffix(".absent")
            path.rename(hidden)
            try:
                with self.assertRaises(ValueError):
                    collect.verify(self.root)
            finally:
                hidden.rename(path)

    def test_local_export(self):
        # Exercise the exact tar selection and revalidation, entirely locally.
        local = subprocess.run

        def transport(command, **kwargs):
            script = shlex.split(command[-1])
            self.assertEqual(script[:2], ["bash", "-c"])
            return local(script, **kwargs)

        temp = self.root.parents[1]
        target = temp / "archive"
        with (
            patch.object(collect.subprocess, "run", side_effect=transport),
            redirect_stdout(io.StringIO()) as output,
        ):
            collect.fetch(self.root.name, target, "fixture", str(temp))
        self.assertEqual(len(list(target.glob("*/*/compare-*/chunk-*.json"))), 16)
        self.assertIn("15 checkpoint/seed scores", output.getvalue())
        self.assertIn('"gpu_updates": 4800', output.getvalue())
