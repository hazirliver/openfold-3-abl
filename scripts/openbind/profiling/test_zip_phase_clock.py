"""Offline phase envelopes and a CPU rehearsal of the timed receiver callbacks."""

import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as Box
from unittest.mock import patch

from scripts.openbind.profiling import zip_phase_clock as phase
from scripts.openbind.profiling.test_phase_clock import FakeCuda


def example(rank, *, start_ns=None, cycles=2):
    """Synthetic 1-second updates. start_ns is the step-220 metric boundary."""
    start = (22_000_000_000 if start_ns is None else start_ns) + 1000 + rank
    rows = []
    for step in range(221, 401):
        base = (step - 221) * 1000

        def add(label, a, b, *, base=base, step=step):
            t = [base + a, base + b]
            rows.append(
                dict(
                    step=step,
                    label=label,
                    host_ns=[start + v * 1_000_000 for v in t],
                    cuda_ms=[float(v) for v in t],
                )
            )

        add("ema", 5, 20)
        add("wait", 25, 38)
        add("transfer", 40, 48)
        add("run_trunk", 50, 360)
        for i in range(cycles):
            origin = 55 + 75 * i
            add("template", origin, origin + 10)
            add("msa_module", origin + 11, origin + 20)
            add("pairformer_stack", origin + 21, origin + 70)
        add("_rollout", 370, 510)
        add("sample_diffusion", 372, 420)
        add("aux_heads", 430, 505)
        add("aux_embedding", 440, 460)
        add("post_rollout", 515, 550)
        add("_train_diffusion", 552, 600)
        add("loss", 610, 640)
        add("backward", 650, 830)
        add("clip_and_accumulate", 840, 850)
        add("_sync_and_average_grads", 860, 900)
        add("adam", 910, 935)
        add("reset_accumulator", 940, 950)
        if (step - 220) % 12 == 0:
            add("gc_collect", 960, 970)
        if step == 400:
            add("gc_collect", 975, 990)
    end = start + 180_000_000_000
    return dict(
        version=1,
        start_ns=[start, start + 20],
        end_ns=[end, end + 20],
        drift_ns=0,
        uncertainty_ns=10,
        elapsed_ms=180_000.0,
        spans=rows,
    )


class ValidationTest(unittest.TestCase):
    def test_window_and_recycling(self):
        original = phase.clock.LABELS
        r = example(7, cycles=4)
        self.assertIs(phase.validate(r), r)
        self.assertEqual(phase.cycles(r), [4] * 180)
        self.assertEqual(sum(s["label"] == "gc_collect" for s in r["spans"]), 16)
        with phase.window():
            self.assertEqual(phase.clock.LAST, 400)
            self.assertIn("gc_collect", phase.clock.LABELS)
            phase.validate(r)
            phase.clock.validate(r)
        self.assertIs(phase.clock.LABELS, original)
        self.assertEqual(phase.clock.LAST, 244)
        with self.assertRaises(ValueError):
            phase.clock.validate(r)

    def test_reject_bad_coverage_and_structure(self):
        for change in (
            lambda r: r.update(rank=0),
            lambda r: r.update(drift_ns=100),
            lambda r: r["spans"].pop(),
            lambda r: r["spans"].pop(0),
            lambda r: r["spans"][1].update(label="transfer"),
            lambda r: r["spans"].pop(5),
            lambda r: r["spans"][3].update(
                host_ns=[r["start_ns"][0] + v * 10**6 for v in (50, 54)]
            ),
            lambda r: r["spans"][10].update(cuda_ms=[370.0, 372.0]),
        ):
            row = example(1)
            change(row)
            with self.assertRaises(ValueError):
                phase.validate(row)
            self.assertEqual(phase.clock.LAST, 244)

    def test_private_paths_only(self):
        attempt = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        files = []
        for rank in range(8):
            folder = attempt / f"rank-{rank}"
            folder.mkdir()
            path = folder / "phase-clock.json"
            path.write_text(json.dumps(example(rank)))
            files.append(path)
        self.assertEqual(len(phase.check(attempt)), 8)
        for bad in (-1, 8, True, "0"):
            with self.assertRaises(ValueError):
                phase.read(attempt, bad)
        path = files[-1]
        path.write_text(files[0].read_text())
        with self.assertRaises(ValueError):
            phase.check(attempt)
        path.write_text(json.dumps(example(7, cycles=1)))
        with self.assertRaises(ValueError):
            phase.check(attempt)
        path.write_text('{"version":1,"version":1}')
        with self.assertRaises(ValueError):
            phase.read(attempt, 7)
        path.unlink()
        path.symlink_to(files[0])
        with self.assertRaises(ValueError):
            phase.read(attempt, 7)
        path.unlink()
        path.parent.rmdir()
        path.parent.symlink_to(files[0].parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            phase.read(attempt, 7)


class ScheduleTest(unittest.TestCase):
    def run_rank(self, rank, abort=False, bad_recycles=False):
        from scripts.openbind.profiling import zip_gc_clean_rank as schedule

        cuda = FakeCuda()
        folder = (
            Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
            / f"rank-{rank}"
        )
        events = []

        def noop(*args, **kwargs):
            cuda.now += 15_000
            return args[0] if args else None

        def receive():
            return 1

        iterator = Box(
            _next_data=receive, _pin_memory_thread=Box(is_alive=lambda: True)
        )
        trainer = Box(
            global_step=200,
            world_size=8,
            global_rank=rank,
            local_rank=rank,
            fit_loop=Box(_combined_loader=Box(_iterator=Box(iterators=[iterator]))),
            optimizers=[Box(step=noop)],
            datamodule=Box(transfer_batch_to_device=noop),
        )
        module = Box(
            loss=Box(forward=noop),
            manual_backward=noop,
            ema=Box(update=noop),
            grad_manager=Box(
                clip_and_accumulate=noop,
                _sync_and_average_grads=noop,
                reset_accumulator=noop,
            ),
        )

        def trunk(n):
            for _ in range(n):
                m.template_embedder.forward()
                m.msa_module.forward()
                m.pairformer_stack.forward()

        def rollout():
            m.sample_diffusion.forward()
            m.aux_heads.forward()

        all_atom = Box(safe_multi_chain_permutation_alignment=noop)
        m = module.model = Box(
            template_embedder=Box(forward=noop),
            msa_module=Box(forward=noop),
            pairformer_stack=Box(forward=noop),
            run_trunk=trunk,
            _rollout=rollout,
            sample_diffusion=Box(forward=noop),
            aux_heads=Box(
                forward=lambda: m.aux_heads.pairformer_embedding.forward(),
                pairformer_embedding=Box(forward=noop),
            ),
            _train_diffusion=noop,
        )

        class Metrics:
            step = epoch_start = 200
            cuda = True
            device = rank
            warmup = 20
            observer = object()

            def on_fit_start(self, *args):
                pass

            def on_train_start(self, *args):
                pass

            def on_train_batch_end(self, t, *args):
                self.step += 1
                if self.step == 220 or t.is_last_batch:
                    cuda.synchronize(rank)
                events.append(("end", self.step, cuda.now))
                self.microbatches = []

        def collect(gen):
            self.assertEqual(gen, 2)
            events.append(("gc", trainer.global_step, cuda.now))
            cuda.now += 1_000_000
            return 0

        collector = Box(
            collect=collect,
            isenabled=lambda: True,
            get_threshold=lambda: (2000, 10, 10),
            garbage=[],
            get_stats=lambda: [
                {},
                {},
                {"collections": sum(e[0] == "gc" for e in events)},
            ],
        )
        metrics = Box(UpdateMetrics=Metrics)

        def pilot(path):
            callback = metrics.UpdateMetrics()
            callback.on_fit_start(trainer, module)
            callback.on_train_start(trainer, module)
            for step in range(201, 401):
                trainer.is_last_batch = step == 400
                self.assertEqual(iterator._next_data(), 1)
                self.assertEqual(trainer.datamodule.transfer_batch_to_device(7), 7)
                recycles = step % 4
                m.run_trunk(1 + recycles)
                m._rollout()
                all_atom.safe_multi_chain_permutation_alignment()
                m._train_diffusion()
                module.loss.forward()
                callback.microbatches = [
                    dict(recycles=1 if bad_recycles and step == 232 else recycles)
                ]
                module.manual_backward()
                module.grad_manager.clip_and_accumulate()
                module.grad_manager._sync_and_average_grads()
                trainer.optimizers[0].step()
                module.grad_manager.reset_accumulator()
                trainer.global_step = step
                callback.on_train_batch_end(trainer, module, None, None, step - 201)
                if step == 232 and abort:
                    # The outer receiver stack can unwind before the observer.
                    del iterator._next_data
                    raise InterruptedError
                module.ema.update()

        receiver = Box(attach=noop, receipt=lambda: dict(complete=200))
        modules = {
            "torch": Box(cuda=cuda),
            "openfold3.projects.of3_all_atom": Box(model=all_atom),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(phase.clock, "perf_counter_ns", lambda: cuda.now),
            patch.object(schedule, "gc", collector),
            patch.object(
                schedule.queue_thread,
                "training_prefix",
                return_value=nullcontext(receiver),
            ),
            patch.object(schedule.queue_thread, "check_record"),
            patch.object(schedule.queue_thread, "usage", lambda s: dict(step=s)),
        ):
            try:
                with phase.observe(metrics, rank, folder):
                    schedule.measure(None, rank, folder, True, metrics, Box(main=pilot))
            finally:
                self.assertEqual(phase.clock.LAST, 244)
                self.assertIs(metrics.UpdateMetrics, Metrics)
                self.assertIs(schedule.gc, collector)
                self.assertIs(m.run_trunk, trunk)
                self.assertIs(module.ema.update, noop)
                self.assertIs(trainer.optimizers[0].step, noop)
                self.assertIs(all_atom.safe_multi_chain_permutation_alignment, noop)
                self.assertIs(
                    getattr(iterator, "_next_data", None), None if abort else receive
                )
                if abort or bad_recycles:
                    self.assertFalse((folder / phase.NAME).exists())

        row = phase.read(folder.parent, rank)
        self.assertEqual(cuda.drains, 2)
        self.assertEqual(cuda.syncs, 2)
        self.assertEqual(cuda.reads, 1 + 2 * len(row["spans"]))
        self.assertEqual(phase.cycles(row), [1 + s % 4 for s in phase.STEPS])
        self.assertEqual(
            [s for e, s, _ in events if e == "gc"], [*range(220, 401, 12), 400]
        )
        ticks = {s: t for e, s, t in events if e == "end"}
        for span in row["spans"]:
            s = span["step"]
            a, b = span["host_ns"]
            self.assertTrue(ticks[s - 1] <= a < b <= ticks[s])
        self.assertGreaterEqual(row["start_ns"][0], ticks[220])
        self.assertGreaterEqual(row["end_ns"][0], ticks[400])
        counts = json.loads((folder / "gc-counts.json").read_bytes())
        self.assertEqual(schedule.validate(counts, rank, True)["explicit"], 16)

    def test_both_ranks_and_full_drains(self):
        for rank in (0, 7):
            self.run_rank(rank)

    def test_abort_and_wrong_cycle(self):
        with self.assertRaises(InterruptedError):
            self.run_rank(1, abort=True)
        with self.assertRaises(ValueError):
            self.run_rank(6, bad_recycles=True)


if __name__ == "__main__":
    unittest.main()
