"""Validate the isolated experiment patches without modifying the user's model."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import collect, dashboard, prefetch_report, rerun, suite


class ExperimentTests(unittest.TestCase):
    def test_chunk_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = dict(
                experiment="loss-compile",
                candidate_name="loss-compile",
                crop=768,
                candidate="cueq",
                turbo_runtime=8399,
                shared_prefetch=8,
                matched_screen=True,
            )
            for invalid in (
                dict(crop=384),
                dict(candidate="turbo"),
                dict(shared_readinto=True),
                dict(expected=(rerun.PREP_CALL,)),
                dict(expected=(rerun.CHUNK_CALL, rerun.PREP_CALL)),
            ):
                with self.assertRaises(ValueError):
                    rerun.prepare(root, "suite", rerun.BASE, 1, **(args | invalid))
            plan = rerun.prepare(root, "suite", rerun.BASE, 1, **args)
            plan.update(nodes=1, per_node=8, train_seed=42)
            collect.check_sources(root, plan)
            for field in ("chunk_sha256", "chunk_dispatch_sha256"):
                with self.assertRaises(ValueError):
                    collect.check_sources(root, plan | {field: "0" * 64})
            self.assertEqual(set(plan["changes"]), {rerun.EXPERIMENTS["loss-compile"]})
            self.assertEqual(plan["arms"], ["native", "cueq", "candidate"])
            calls = {rerun.PREP_CALL: 1, rerun.CHUNK_CALL: 32}
            self.assertEqual(plan["expected_calls"], list(calls))
            # The dashboard includes both expected calls in its replay command.
            with tempfile.TemporaryDirectory() as replay:
                repeated = rerun.prepare(
                    Path(replay),
                    "suite",
                    rerun.BASE,
                    1,
                    expected=plan["expected_calls"],
                    **args,
                )
                self.assertEqual(plan["patch_sha256"], repeated["patch_sha256"])
            suite.check_chunks(plan, "cueq", {}, root)
            with self.assertRaises(ValueError):
                suite.check_chunks(plan, "candidate", calls, root)
            for smoke in (True, False):
                for rank in range(8):
                    prefix = (
                        dict(
                            sampled=1,
                            rng_equal=True,
                            within_tolerance=True,
                            loss_max_abs=0.0,
                            loss_l2=0.0,
                            grad_max_abs=0.0,
                            grad_l2=0.0,
                        )
                        if smoke
                        else {}
                    )
                    rows = [
                        dict(
                            step=step,
                            rank=rank,
                            calls=32,
                            graphs=1,
                            backend="inductor",
                            height=step * 10 + rank,
                            threads=2,
                            smoke=smoke,
                            **prefix,
                        )
                        for step in range(201, 206 if smoke else 401)
                    ]
                    path = root / f"chunk-{rank:05d}.json"
                    path.write_text(json.dumps(rows))
                suite.check_chunks(plan, "candidate", calls, root, smoke=smoke)
                with self.assertRaises(ValueError):
                    suite.check_chunks(plan, "candidate", calls, root, smoke=not smoke)
                with self.assertRaises(ValueError):
                    suite.check_chunks(plan, "cueq", {}, root, smoke=smoke)
                with self.assertRaises(ValueError):
                    suite.check_chunks(
                        plan,
                        "candidate",
                        calls | {rerun.CHUNK_CALL: 16},
                        root,
                        smoke=smoke,
                    )
                rows[-1]["graphs"] = 2
                path.write_text(json.dumps(rows))
                with self.assertRaises(ValueError):
                    suite.check_chunks(plan, "candidate", calls, root, smoke=smoke)

    def test_norm_matched(self):
        for name in rerun.NORM_EXPERIMENTS:
            with self.subTest(name=name):
                self._norm_matched(name)

    def _norm_matched(self, name):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = dict(
                experiment=name,
                candidate_name=name,
                crop=768,
                candidate="turbo",
                turbo_runtime=8399,
                shared_prefetch=8,
                matched_screen=True,
            )
            for change in (
                dict(crop=384),
                dict(shared_prefetch=12),
                dict(candidate="cueq"),
            ):
                with self.assertRaises(ValueError):
                    rerun.prepare(root, "suite", rerun.BASE, 1, **(common | change))
            plan = rerun.prepare(root, "suite", rerun.BASE, 1, **common)
            plan.update(nodes=1, per_node=8, train_seed=42)
            self.assertEqual(plan["arms"], ["native", "turbo", "candidate"])
            self.assertEqual(set(plan["changes"]), {rerun.EXPERIMENTS["pair-norm"]})
            expected = {rerun.NORM_CALL: 492}
            if name in rerun.BF16_CALLS:
                expected[rerun.BF16_CALLS[name]] = 468
            self.assertEqual(plan["expected_calls"], list(expected))
            self.assertEqual(suite.arm_labels(plan)["turbo"], "Hybrid attention")
            self.assertEqual(suite.arm_labels({})["turbo"], "TPF both")
            self.assertIn(f"--experiment {name}", dashboard.replay(plan))
            collect.check_sources(root, plan)
            for field in (
                "hybrid_sha256",
                "norm_sha256",
                "direct_sha256",
                "grad_sha256",
            ):
                with self.assertRaises(ValueError):
                    collect.check_sources(root, plan | {field: "0" * 64})
            hybrid = dict(
                turbo_attention=360,
                turbo_trimul=360,
                _cueq_triangle_attn=16,
                turbo_trimul_fallback=16,
            )
            norm = hybrid | expected
            suite.check_hybrid(plan, "candidate", norm)
            suite.check_hybrid(plan, "turbo", hybrid)
            suite.check_hybrid(plan, "native", {})
            for arm, calls in (
                ("candidate", hybrid),
                ("turbo", norm),
                ("native", norm),
                ("candidate", norm | {rerun.NORM_CALL: 491}),
                ("candidate", norm | {rerun.DIRECT_CALL: 467}),
                ("candidate", norm | {rerun.GRAD_CALL: 467}),
                ("turbo", hybrid | {rerun.GRAD_CALL: 468}),
                ("turbo", hybrid | {rerun.DIRECT_CALL: 468}),
                ("turbo", dict(hybrid, turbo_attention_fallback=16)),
                ("candidate", dict(norm, turbo_trimul=327)),
            ):
                with self.assertRaises(ValueError):
                    suite.check_hybrid(plan, arm, calls)

    def test_norm_prefix(self):
        cmd = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "--candidate-smoke",
            "--candidate-backend",
            "turbo",
            "--turbo-runtime",
            "8399",
            "--shared-prefetch",
            "8",
            "--node",
            "worker-10",
            "--experiment",
            "pair-norm",
        ]
        result = subprocess.run(
            [*cmd, "--crop", "640"], capture_output=True, text=True, check=True
        )
        self.assertIn(rerun.NORM_CALL, result.stdout)
        self.assertIn("candidate-smoke 100", result.stdout)
        for extra in (
            [],
            ["--crop", "640", "--shared-readinto"],
            ["--crop", "768", "--node", "worker-1,worker-2"],
        ):
            result = subprocess.run(cmd + extra, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("pair-norm requires", result.stderr)

    def test_training_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = rerun.prepare(
                root,
                "suite",
                rerun.BASE,
                1,
                experiment="grad-loop",
                shared_prefetch=8,
                turbo_runtime=8399,
                candidate="cueq",
            )
            self.assertEqual(
                set(plan["changes"]),
                {rerun.EXPERIMENTS[k] for k in rerun.GROUPS["grad-loop"]},
            )
            manager = (
                root / "candidate/src" / rerun.EXPERIMENTS["grad-runs"]
            ).read_text()
            self.assertIn("counts = global_active_counts.tolist()", manager)
            self.assertIn("_foreach_rescale", manager)

    def test_graph_loop(self):
        for depth in (8, 12):
            with self.subTest(depth=depth):
                self._graph_loop(depth)

    def _graph_loop(self, depth):
        cmd = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "--candidate-backend",
            "cueq",
            "--turbo-runtime",
            "8399",
            "--experiment",
            "graph-loop",
            "--shared-prefetch",
            str(depth),
            "--shared-readinto",
        ]
        plans = []
        for mode in ("--candidate-smoke", "--matched-screen"):
            result = subprocess.run(
                [*cmd, mode], capture_output=True, text=True, check=True
            )
            plan, _ = json.JSONDecoder().raw_decode(result.stdout)
            plans.append(plan)
            self.assertEqual(plan["reader_sha256"], rerun.READER_SHA256)
            self.assertEqual(plan["loader_sha256"], prefetch_report.DIGEST[depth])
            self.assertEqual(suite.expected_prefetch(plan, "candidate"), depth)
            self.assertEqual(suite.expected_prefetch(plan, "cueq"), depth)
            self.assertEqual(
                set(plan["changes"]),
                {rerun.EXPERIMENTS[k] for k in (*rerun.LOOP_PATCHES, "rollout-graph")},
            )
            clip, graph = plan["expected_calls"]
            self.assertTrue(clip.endswith("._foreach_rescale"))
            self.assertTrue(graph.endswith(":_TokenReplay.run"))
            calls = {clip: 1, graph: 20}
            suite.check_graph_loop(plan, "candidate", calls)
            suite.check_graph_loop(plan, "cueq", {})
            for key, value in ((clip, 0), (graph, 0), (graph, 19), (graph, 21)):
                with self.assertRaisesRegex(ValueError, "graph or gradient"):
                    suite.check_graph_loop(plan, "candidate", {**calls, key: value})
            for key, value in (
                ("shared_readinto", False),
                ("shared_prefetch", 8 if depth == 12 else 12),
                ("loader_sha256", "0" * 64),
                ("reader_sha256", "0" * 64),
                ("expected_calls", [clip]),
            ):
                with self.assertRaisesRegex(ValueError, "graph or gradient"):
                    suite.check_graph_loop({**plan, key: value}, "candidate", calls)
        self.assertEqual(plans[0]["stop"], 205)
        self.assertEqual(plans[1]["arms"], ["native", "cueq", "candidate"])
        self.assertEqual(plans[0]["patch_sha256"], plans[1]["patch_sha256"])
        bad = subprocess.run(cmd[:-1], capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("requires 384-token cuEq", bad.stderr)

    def test_shared_reader_depth_12(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            options = dict(
                shared_prefetch=12,
                shared_readinto=True,
                turbo_runtime=8399,
                candidate="cueq",
                matched_screen=True,
            )
            for experiment in ("pack-perms", "group-index", "rollout-graph"):
                with self.subTest(experiment=experiment), self.assertRaises(ValueError):
                    rerun.prepare(
                        root, "suite", rerun.BASE, 1, experiment=experiment, **options
                    )
            plan = rerun.prepare(
                root, "suite", rerun.BASE, 1, experiment="graph-loop", **options
            )
            collect.check_sources(root, plan)
            self.assertIn("--shared-prefetch 12", dashboard.replay(plan))
            for bad in (
                dict(shared_prefetch=8),
                dict(experiment="group-index"),
                dict(reader_sha256="a" * 64),
                dict(loader_sha256=prefetch_report.DIGEST[8]),
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    collect.check_sources(root, {**plan, **bad})

    def test_index_dispatch(self):
        cmd = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "--candidate-backend",
            "cueq",
            "--turbo-runtime",
            "8399",
            "--experiment",
            "group-index",
            "--shared-prefetch",
            "8",
            "--shared-readinto",
        ]
        result = subprocess.run(
            [*cmd, "--candidate-smoke"], capture_output=True, text=True, check=True
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan["jobs"], [["candidate", "candidate-smoke", "markers"]])
        self.assertEqual(plan["stop"], 205)
        self.assertEqual(list(plan["changes"]), [rerun.EXPERIMENTS["group-index"]])
        self.assertEqual(
            plan["expected_calls"],
            ["openfold3.core.utils.permutation_alignment:_split_ordered_groups"],
        )
        bad = subprocess.run(cmd[:-1], capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("requires 384-token cuEq", bad.stderr)

    def test_optimizer_receipts(self):
        base = [dict(rank=3, step=i, exact=1) for i in range(201, 206)]
        sizes = dict(parameters=4147, elements=368293788)
        clips = [dict(r, **sizes, reset=1) for r in base]
        avg = [
            dict(r, **sizes, reductions=3, samples=8, zero=0, sparse=243, full=3904)
            for r in base
        ]
        ema = [dict(r, fields=4890, updated=4890) for r in base]
        rows = suite.merge_loop_checks(clips, avg, ema)
        self.assertEqual(rows[4]["updated"], 4890)
        for invalid in (ema[:4], ema[::-1], [dict(ema[0], rank=6), *ema[1:]]):
            with self.assertRaises(ValueError):
                suite.merge_loop_checks(clips, avg, invalid)
        avg[-1]["reductions"] = 4
        with self.assertRaises(ValueError):
            suite.merge_loop_checks(clips, avg, ema)

    def test_candidate_markers(self):
        cmd = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "--candidate-markers",
            "--candidate-backend",
            "cueq",
            "--turbo-runtime",
            "8399",
            "--experiment",
            "prefetch-8",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan["jobs"], [["candidate", "candidate-markers", "markers"]])
        self.assertEqual(plan["stop"], 400)
        self.assertIn("Candidate host markers", result.stdout)
        self.assertNotIn("analysis timing", result.stdout)
        self.assertNotIn("profiles", plan)
        self.assertNotIn("observe", plan)
        self.assertNotIn("measure_handoff", plan)
        cmd.append("--measure-handoff")
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertTrue(
            json.JSONDecoder().raw_decode(result.stdout)[0]["measure_handoff"]
        )
        cmd[3] = "--candidate-smoke"
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertIn("--measure-handoff requires", result.stderr)

    def test_gc_markers(self):
        cmd = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "--candidate-markers",
            "--experiment",
            "graph-loop",
            "--candidate-backend",
            "cueq",
            "--turbo-runtime",
            "8399",
            "--shared-readinto",
            "--shared-prefetch",
            "8",
            "--measure-gc",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        plan = json.JSONDecoder().raw_decode(result.stdout)[0]
        self.assertEqual(plan["jobs"], [["candidate", "candidate-markers", "markers"]])
        self.assertTrue(plan["measure_gc"])
        self.assertNotIn("measure_handoff", plan)
        for variant in (
            [*cmd, "--measure-handoff"],
            ["--candidate-smoke" if a == "--candidate-markers" else a for a in cmd],
            ["12" if a == "8" else a for a in cmd],
        ):
            result = subprocess.run(variant, capture_output=True, text=True)
            self.assertIn("--measure-gc requires", result.stderr)

    def test_hybrid_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = rerun.prepare(
                Path(tmp),
                "suite",
                rerun.BASE,
                2,
                experiment="hybrid-attn",
                candidate_name="hybrid-attn",
                candidate="turbo",
                turbo_runtime=8399,
                shared_prefetch=8,
                matched_screen=True,
                also_cueq=True,
            )
            self.assertEqual(plan["arms"], ["native", "cueq", "turbo", "candidate"])
            self.assertEqual(
                [key for _, key, _ in plan["jobs"]],
                [
                    "candidate-1",
                    "turbo-1",
                    "cueq-1",
                    "native-1",
                    "native-2",
                    "cueq-2",
                    "turbo-2",
                    "candidate-2",
                ],
            )
            self.assertIn("--also-cueq", dashboard.replay(plan))

    def test_hybrid_dispatch(self):
        plan = dict(experiment="hybrid-attn", candidate_backend="turbo")
        tpf = dict(turbo_attention=360, turbo_trimul=328)
        baseline = dict(tpf, turbo_attention_fallback=16)
        candidate = dict(tpf, _cueq_triangle_attn=16)
        suite.check_hybrid(plan, "candidate", candidate)
        suite.check_hybrid(plan, "turbo", baseline)
        for calls in (
            baseline,
            dict(candidate, turbo_attention_fallback=1),
            dict(candidate, _cueq_triangle_mult=16),
            dict(candidate, _cueq_triangle_attn=8),
        ):
            with self.assertRaises(ValueError):
                suite.check_hybrid(plan, "candidate", calls)

    def test_checkpoint_markers(self):
        log = "\n".join(
            f"{i}: OF3_CKPT_SUFFIX rank={i} tokens=384 blocks=48 "
            "checkpointed=32 retained=16"
            for i in reversed(range(8))
        )
        suite.check_suffix(log, 8)
        suite.check_suffix("", 0)
        for bad in (log + log, log.replace("rank=7", "rank=5"), log[:-3], ""):
            with self.assertRaises(ValueError):
                suite.check_suffix(bad, 8)
        with self.assertRaises(ValueError):
            suite.check_suffix(log, 0)

    def test_prefetch_head_to_head(self):
        for before, after in [(4, 8), (8, 12)]:
            with self.subTest(before=before, after=after):
                self.check_head_to_head(before, after)

    def check_head_to_head(self, before, after):
        with tempfile.TemporaryDirectory() as tmp:
            plan = rerun.prepare(
                Path(tmp),
                "S01",
                rerun.BASE,
                3,
                experiment=f"prefetch-{after}",
                reference_prefetch=before,
            )
            self.assertEqual(plan["reference_prefetch"], before)
            self.assertEqual(
                plan["changes"],
                {
                    prefetch_report.SOURCE: [
                        prefetch_report.DIGEST[d] for d in (before, after)
                    ]
                },
            )
            self.assertEqual(
                [job[0] for job in plan["jobs"][:6]],
                [
                    "baseline",
                    "candidate",
                    "candidate",
                    "baseline",
                    "baseline",
                    "candidate",
                ],
            )

    def test_shared_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = rerun.prepare(
                root,
                "suite",
                rerun.BASE,
                1,
                experiment="rollout-graph",
                candidate="cueq",
                matched_screen=True,
                shared_prefetch=8,
            )
            self.assertEqual(
                list(plan["changes"]), [rerun.EXPERIMENTS["rollout-graph"]]
            )
            self.assertIn("--shared-prefetch 8", dashboard.replay(plan))
            collect.check_sources(root, plan)
            for arm in plan["arms"]:
                self.assertEqual(suite.expected_prefetch(plan, arm), 8)
            plan["loader_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                collect.check_sources(root, plan)
        with self.assertRaises(ValueError):
            rerun.prepare(
                root, "suite", rerun.BASE, 1, experiment="prefetch-4", shared_prefetch=8
            )

    def test_worker_collator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = rerun.prepare(
                root,
                "suite",
                rerun.BASE,
                1,
                experiment="pack-perms",
                shared_prefetch=8,
                candidate="cueq",
                matched_screen=True,
            )
            self.assertEqual(
                plan["changes"],
                {rerun.EXPERIMENTS["pack-perms"]: list(rerun.PACKED_LOADERS)},
            )
            collect.check_sources(root, plan)
            for key, bad in (("shared_prefetch", 4), ("experiment", "grad-runs")):
                with self.assertRaises(ValueError):
                    collect.check_sources(root, {**plan, key: bad})
            self.assertFalse(
                rerun.shared_loaders(plan, plan["loader_sha256"], "0" * 64)
            )

    def test_packing_with_archive_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = rerun.prepare(
                root,
                "suite",
                rerun.BASE,
                1,
                experiment="pack-readinto",
                shared_prefetch=8,
                turbo_runtime=8399,
                candidate="cueq",
                matched_screen=True,
            )
            self.assertEqual(
                plan["changes"],
                {
                    rerun.EXPERIMENTS["pack-perms"]: list(rerun.PACKED_LOADERS),
                    rerun.EXPERIMENTS["msa-readinto"]: [
                        "9825fab601fc56e59ad2d6fbc5887306ec4f51d29cae10391508ad3d1b872935",
                        "0c10d003debbbba6133b6b265cb119961cd94563b925a6bd37acd9bb41ef6798",
                    ],
                },
            )
            collect.check_sources(root, plan)
            self.assertIn("--experiment pack-readinto", dashboard.replay(plan))
            wrong = {**plan, "shared_prefetch": 12}
            with self.assertRaises(ValueError):
                collect.check_sources(root, wrong)

    def test_shared_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            options = dict(
                shared_prefetch=8,
                shared_readinto=True,
                turbo_runtime=8399,
                candidate="cueq",
                matched_screen=True,
            )
            for exp in ("msa-readinto", "msa-parallel", "pack-readinto"):
                with self.assertRaises(ValueError):
                    rerun.prepare(
                        root, "suite", rerun.BASE, 1, experiment=exp, **options
                    )
            plan = rerun.prepare(
                root, "suite", rerun.BASE, 1, experiment="pack-perms", **options
            )
            self.assertEqual(
                plan["changes"],
                {rerun.EXPERIMENTS["pack-perms"]: list(rerun.PACKED_LOADERS)},
            )
            self.assertEqual(plan["reader_sha256"], rerun.READER_SHA256)
            self.assertIn("--shared-readinto", dashboard.replay(plan))
            collect.check_sources(root, plan)
            for bad in (
                dict(reader_sha256="0" * 64),
                dict(shared_readinto=False),
                dict(turbo_runtime=8017),
                dict(shared_prefetch=12),
            ):
                with self.assertRaises(ValueError):
                    collect.check_sources(root, {**plan, **bad})

    def test_depth_markers(self):
        rows = [
            f"OF3_PREFETCH rank={i} workers=1 depth=4 persistent=False"
            for i in range(16)
        ]
        suite.check_prefetch("\n".join(rows), 4, 16)
        suite.check_prefetch("", None, 8)
        for values, depth, world in [
            (rows[:8], 4, 16),
            (rows, 4, 8),
            (rows, None, 16),
            (rows, 8, 16),
            ([*rows, "OF3_PREFETCH unknown"], 4, 16),
        ]:
            with self.assertRaises(ValueError):
                suite.check_prefetch("\n".join(values), depth, world)

    def test_isolated_smoke(self):
        cmd = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "--candidate-smoke",
            "--candidate-backend",
            "cueq",
            "--turbo-runtime",
            "8399",
            "--experiment",
            "rollout-graph",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(plan["jobs"], [["candidate", "candidate-smoke", "markers"]])
        self.assertEqual(plan["backend"], "cueq")
        self.assertEqual(plan["stop"], 205)
        self.assertTrue(plan["expected_calls"][0].endswith(":_TokenReplay.run"))
        self.assertIn("Candidate smoke check", result.stdout)
        self.assertNotIn("analysis timing", result.stdout)
        for flags in (["--profile"], ["--pairs", "3"], ["--crop", "640"]):
            bad = subprocess.run([*cmd, *flags], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("--candidate-smoke requires", bad.stderr)

    def test_reference_archive_and_candidate(self):
        for name, target in rerun.EXPERIMENTS.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                large = name in (*rerun.HYBRID_TRIALS, "loss-compile")
                plan = rerun.prepare(
                    root,
                    "suite",
                    rerun.BASE,
                    1,
                    experiment=name,
                    turbo_runtime=8399,
                    crop=768 if large else 384,
                    shared_prefetch=8 if large else None,
                    candidate="turbo"
                    if name in ("packed-qkv", "hybrid-attn", *rerun.HYBRID_TRIALS)
                    else "cueq",
                )
                self.assertEqual(plan["experiment"], name)
                self.assertEqual(list(plan["changes"]), [target])
                self.assertEqual(
                    plan["patch_sha256"], rerun.sha(root / "candidate.patch")
                )
                for index, side in enumerate(("baseline", "candidate")):
                    src = root / side / "src"
                    self.assertEqual(
                        plan["changes"][target][index], rerun.sha(src / target)
                    )
                    self.assertIn(
                        f"{rerun.sha(src / target)}  {target}\n",
                        (root / side / "preflight/core").read_text(),
                    )
                if name.startswith("prefetch"):
                    depth = name.split("-")[1]
                    candidate = (root / "candidate/src" / target).read_text()
                    self.assertIn(f"prefetch_factor = {depth}\n", candidate)
                    self.assertIn("OF3_PREFETCH rank=", candidate)
                self.assertEqual(
                    plan["manifests"]["baseline/helpers"],
                    plan["manifests"]["candidate/helpers"],
                )

    def test_packed_dispatch(self):
        cmd = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "--experiment",
            "packed-qkv",
        ]
        bad = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("Packed QKV needs", bad.stderr)
        result = subprocess.run(
            [
                *cmd,
                "--candidate-backend",
                "turbo",
                "--turbo-runtime",
                "8399",
                "--matched-screen",
                "--pairs",
                "2",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertTrue(plan["expected_calls"][0].endswith("._packed_qkv"))
        self.assertEqual(plan["arms"], ["native", "turbo", "candidate"])
        self.assertEqual(plan["seeds"], [0])
        self.assertNotIn("profiles", plan)
        self.assertEqual(
            [job[1] for job in plan["jobs"]],
            [
                "candidate-1",
                "turbo-1",
                "native-1",
                "native-2",
                "turbo-2",
                "candidate-2",
            ],
        )
        self.assertIn("--matched-screen", dashboard.replay(plan))
        self.assertIn("--experiment packed-qkv", dashboard.replay(plan))
        self.assertIn("Local rehearsal only", result.stdout)
