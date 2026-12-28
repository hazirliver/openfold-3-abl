"""Launch the original rank with optional diagnostic ranges. One worker per rank."""

import json
import os
import sys
from contextlib import suppress
from functools import wraps
from pathlib import Path
from time import monotonic_ns, process_time_ns

import torch

out = Path(os.environ["OUT"])
rank = int(os.environ["SLURM_PROCID"])
mode = os.environ["MODE"]
detail = rank == int(os.getenv("DETAIL_RANK", "0"))
lo, hi = int(os.getenv("FIRST", "232")), int(os.getenv("LAST", "238"))
step = 201
cycle = -1
backward = False
events = []
capture = None
phases = mode == "markers" and os.getenv("RUN_KEY") == "candidate-phases"
phase_timer = None
aux_queue = False
receiver = None


class PrefixComplete(Exception):
    pass


worker = __name__ == "__mp_main__"


def pair_smoke(state, model, plan):
    """Observe rank-zero layout once and all backward calls on every rank."""
    trial = plan["experiment"]
    if trial == "stack-compile":
        trial = "pair-grad"
    if rank == 0 and trial in ("pair-norm", "pair-bf16", "pair-grad"):
        from scripts.openbind.profiling import pair_layout

        state.pair_layout = pair_layout.install(model)
        state.layout_crop = plan["crop"]
    if trial == "pair-grad":
        from scripts.openbind.profiling import verify_pair_grad

        state.grad_probe = verify_pair_grad.install(rank)
        state.update_checks = []


def stack_index_smoke(state, pl_module, trainer, plan):
    """Keep the pair backward probe and the exact index comparison independent."""
    from scripts.openbind.profiling import rerun, verify_group_index

    rerun.validate_stack_index(plan)
    if (
        mode != "markers"
        or os.getenv("RUN_KEY") != "candidate-smoke"
        or os.getenv("STOP") != "205"
        or trainer.world_size != 8
        or trainer.global_rank != rank
        or not hasattr(state, "grad_probe")
        or state.update_checks != []
        or rerun.sha(Path(verify_group_index.__file__)) != rerun.INDEX_VERIFIER
    ):
        raise ValueError("Unexpected indexing smoke or missing backward probe")
    state.index_checks = verify_group_index.install(pl_module, trainer)


def loop_smoke(state, pl_module, trainer, plan):
    """Watch the real clipping, SUM reductions and EMA in a five-update smoke."""
    if "stack_loop" in plan:
        from scripts.openbind.profiling import rerun

        rerun.validate_stack_loop(plan)
        if (
            mode != "markers"
            or os.getenv("RUN_KEY") != "candidate-smoke"
            or os.getenv("STOP") != "205"
            or trainer.world_size != 8
            or trainer.global_rank != rank
            or not hasattr(state, "grad_probe")
            or state.update_checks != []
        ):
            raise ValueError("Missing stacked backward probe or wrong smoke")
        state.stack_loop = True
    elif plan["experiment"] not in ("grad-loop", "graph-loop"):
        return
    from scripts.openbind.profiling import (
        verify_ema,
        verify_grad_foreach,
        verify_grad_runs,
    )

    state.loop_checks = (
        verify_grad_foreach.install(pl_module, trainer),
        verify_grad_runs.install(pl_module, trainer),
        verify_ema.install(pl_module, trainer),
    )


def finish_loop(state):
    from scripts.openbind.profiling.suite import merge_loop_checks

    optimizer = merge_loop_checks(*state.loop_checks)
    if not getattr(state, "stack_loop", False):
        return optimizer

    # Retain the original pair backward receipt. Its error and tolerance fields
    # are distinct from the exact, integer-only optimizer comparison.
    from scripts.openbind.profiling import verify_pair_grad

    pairs = state.update_checks
    verify_pair_grad.validate(pairs, rank)
    combined = []
    for pair, check in zip(pairs, optimizer, strict=True):
        if (
            pair["crop"] != 768
            or check["rank"] != rank
            or check["step"] != pair["step"]
            or "optimizer" in pair
        ):
            raise ValueError("Mismatched optimizer and pair backward receipts")
        combined.append(dict(pair, optimizer=check))
    return combined


def flush():
    with (out / ("loader.jsonl" if worker else "trainer.jsonl")).open("a") as f:
        for row in events:
            f.write(json.dumps(row) + "\n")
    events.clear()


def instrument(obj, name, phase=None, deep=False):
    original = getattr(obj, name)
    label = phase or name
    if phases:
        from scripts.openbind.profiling.phase_clock import AUX_LABELS, LABELS

        if deep or (label not in LABELS and not (aux_queue and label in AUX_LABELS)):
            return

        @wraps(original)
        def measured(*args, **kwargs):
            if phase_timer is None or not 221 <= step <= 244:
                return original(*args, **kwargs)
            with phase_timer.span(step, label):
                return original(*args, **kwargs)

        setattr(obj, name, measured)
        return

    @wraps(original)
    def call(*args, **kwargs):
        global step, cycle, backward
        if (
            mode == "perf"
            and detail
            and worker
            and label == "fetch_with_collate"
            and step == lo
        ):
            import host_perf

            host_perf.start(out, "worker")
        entered = step
        selected = lo <= step <= hi
        if deep and not (selected and detail):
            return original(*args, **kwargs)
        if label == "template":
            cycle += 1
        if label == "backward":
            backward = True
        direction = (
            "recompute"
            if backward and label != "backward"
            else "backward"
            if backward
            else "grad"
            if torch.is_grad_enabled()
            else "no_grad"
        )
        mark = selected and not worker and mode != "host"
        if mark:
            tag = f"u{step}/r{rank}/c{cycle}/{direction}/{label}"
            if capture is not None:
                capture.push(tag)
            torch.cuda.nvtx.range_push(tag)
            scope = torch.profiler.record_function(tag)
            scope.__enter__()
        probe = mode == "host" and label in (
            "create_all_features",
            "wait",
            "backward",
            "_sync_and_average_grads",
        )

        def proc():
            return [
                Path("/proc/self/" + k).read_text() for k in ("io", "schedstat", "stat")
            ]

        if probe:
            before = proc()
        start, cpu = monotonic_ns(), process_time_ns()
        try:
            result = original(*args, **kwargs)
            if mode == "case" and deep and detail and step == lo:
                import capture as cases

                cases.observe(
                    label,
                    args,
                    kwargs,
                    result,
                    out,
                    step,
                )
            return result
        finally:
            end = monotonic_ns()
            record = dict(
                step=entered,
                rank=rank,
                phase=label,
                cycle=cycle,
                direction=direction,
                start=start,
                end=end,
                cpu=process_time_ns() - cpu,
            )
            if (
                not worker
                and mode == "memory"
                and detail
                and lo <= entered <= hi
                and not deep
            ):
                record["peak"] = torch.cuda.max_memory_allocated()
                record["live"] = torch.cuda.memory_allocated()
                record["reserved"] = torch.cuda.memory_reserved()
                record["outside_estimate"] = (
                    torch.cuda.get_device_properties(rank).total_memory
                    - torch.cuda.mem_get_info()[0]
                    - record["reserved"]
                )
            if probe:
                record["proc"] = [before, proc()]
            if deep:
                record["inputs"] = [
                    (list(t.shape), list(t.stride()), str(t.dtype))
                    for t in (*args, *kwargs.values())
                    if torch.is_tensor(t)
                ]
            events.append(record)
            if mark:
                scope.__exit__(None, None, None)
                torch.cuda.nvtx.range_pop()
                if capture is not None:
                    capture.pop()
            if label == "backward":
                backward = False
            if label == "collate":
                sample = args[0][0]
                events.append(
                    dict(
                        step=step,
                        rank=rank,
                        phase="sample",
                        shapes={
                            k: list(v.shape)
                            for k, v in sample.items()
                            if torch.is_tensor(v)
                        },
                        counts={
                            k: int(sample[k].sum())
                            for k in ("token_mask", "atom_mask", "template_mask")
                            if k in sample and torch.is_tensor(sample[k])
                        },
                        chains=int(sample["asym_id"].unique().numel()),
                    )
                )
                flush()
                step += 1
            if label == "fetch_with_collate":
                flush()
                if mode == "perf" and detail and entered == hi:
                    import host_perf

                    host_perf.finish()

    setattr(obj, name, call)


def finish_phases(state, trainer):
    """Commit private event times, exact chunk dispatch and NVML observations."""
    from scripts.openbind.dispatch import DispatchCounts

    (dispatch,) = [c for c in trainer.callbacks if isinstance(c, DispatchCounts)]
    if (
        dispatch.chunk_smoke
        or dispatch.chunk_observer is None
        or len(dispatch.chunk_rows) != 44
        or trainer.global_rank != rank
        or state.observer is None
        or [n for n, _ in state.observer.boundaries] != list(range(200, 245))
    ):
        raise ValueError("Incomplete phase probe")
    if aux_queue:
        aux_queue_clock.validate(state.phase_receipt)
    dispatch.chunk_observer.remove()
    dispatch.chunk_observer = None
    with dispatch.path.with_name(f"chunk-{rank:05d}.json").open("x") as f:
        json.dump(dispatch.chunk_rows, f, allow_nan=False)
    with (state.observer.directory / f"phase-{rank:05d}.json").open("x") as f:
        json.dump(state.phase_receipt, f, allow_nan=False)
    state.observer.finish()
    state.observer = None


if worker and not phases:
    from torch.utils.data._utils.fetch import _MapDatasetFetcher

    from openfold3.core.data.framework.single_datasets import base_of3

    instrument(_MapDatasetFetcher, "fetch", "fetch_with_collate")
    for method in (
        "create_all_features",
        "create_structure_features",
        "create_msa_features",
        "create_template_features",
    ):
        instrument(base_of3.BaseOF3Dataset, method)
    for method in ("process_target_structure_of3", "get_reference_conformer_data_of3"):
        instrument(base_of3, method)
    # Wrap the actual collator, including when it was unpickled by reference.
    init = _MapDatasetFetcher.__init__

    def setup(self, *args, **kwargs):
        init(self, *args, **kwargs)
        instrument(self, "collate_fn", "collate")

    _MapDatasetFetcher.__init__ = setup


if __name__ == "__main__":
    from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter

    from scripts.openbind import metrics, pilot_rank

    class Trace(metrics.UpdateMetrics):
        def on_fit_start(self, trainer, pl_module):
            super().on_fit_start(trainer, pl_module)
            if receiver is not None:
                receiver.attach(trainer)

        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            if phases and (
                not self.observer
                or os.environ.get("OF3_OUTER_ONLY") != "1"
                or os.environ.get("STOP") != "244"
                or self.warmup != 20
                or trainer.world_size != 8
            ):
                raise ValueError("Unexpected phase prefix")
            if trainer.global_step != 200:
                raise ValueError("Incorrect resume")
            from openfold3.core.model.layers import (
                triangular_multiplicative_update as mult,
            )
            from openfold3.core.model.primitives import attention
            from openfold3.core.utils import grad_manager

            if mode == "case":
                instrument(torch.nn.functional, "layer_norm", deep=True)
            if mode in ("prefill", "paired"):
                from collections import deque

                self.buffer = deque()
                self.take = _MultiProcessingDataLoaderIter._next_data

                def fetch(iterator):
                    self.iterator = iterator
                    if self.buffer:
                        return self.buffer.popleft()
                    return self.take(iterator)

                _MultiProcessingDataLoaderIter._next_data = fetch
            if mode == "markers" and os.getenv("RUN_KEY") == "candidate-markers":
                plan = json.loads(
                    (Path(os.environ["PAIR_ROOT"]) / "plan.json").read_text()
                )
                if plan.get("measure_gc"):
                    from scripts.openbind.profiling import trainer_gc

                    self.gc_probe = trainer_gc.install(rank)
                if plan.get("measure_handoff"):
                    from scripts.openbind.profiling import verify_handoff

                    self.handoffs = []
                    original = _MultiProcessingDataLoaderIter._next_data

                    def timed_fetch(iterator):
                        with verify_handoff.measure(iterator) as row:
                            result = original(iterator)
                        self.handoffs.append(dict(step=step, rank=rank, **row))
                        return result

                    _MultiProcessingDataLoaderIter._next_data = timed_fetch
            instrument(_MultiProcessingDataLoaderIter, "_next_data", "wait")
            instrument(trainer.datamodule, "transfer_batch_to_device", "transfer")
            instrument(pl_module, "manual_backward", "backward")
            instrument(pl_module.loss, "forward", "loss")
            instrument(pl_module.ema, "update", "ema")
            instrument(trainer.strategy, "reduce")
            instrument(trainer.optimizers[0], "step", "adam")
            for name in (
                "clip_and_accumulate",
                "_sync_and_average_grads",
                "reset_accumulator",
            ):
                instrument(pl_module.grad_manager, name)
            for name in ("_flatten_dense_tensors", "_unflatten_dense_tensors"):
                instrument(grad_manager, name)
            # Keep Python instrumentation outside compiled graphs in both replays.
            if os.getenv("OF3_OUTER_ONLY") != "1":
                self.inner_ranges(attention, mult)
            for name in ("run_trunk", "_rollout", "_train_diffusion"):
                instrument(pl_module.model, name)
            self.update_checks = None
            if slot_window:
                self.kernel_trial = window_observer
                self.kernel_name = "slot-window"
                self.kernel_checks = []
            if mode == "markers" and os.getenv("RUN_KEY") == "candidate-smoke":
                plan = json.loads(
                    (Path(os.environ["PAIR_ROOT"]) / "plan.json").read_text()
                )
                if "norm384_probe_sha256" in plan:
                    from scripts.openbind.profiling import norm384_probe, rerun

                    rerun.validate_norm384(plan)
                    norm384_probe.install(self, pl_module.model, pair_smoke)
                    self.norm384 = True
                else:
                    pair_smoke(self, pl_module.model, plan)
                if "head_verifier_sha256" in plan:
                    from scripts.openbind.profiling import rerun

                    rerun.validate_head(plan)
                    tools = (
                        Path(os.environ["PAIR_ROOT"])
                        / "candidate/src/scripts/openbind/profiling"
                    )
                    joint = "head_joint_sha256" in plan
                    rerun.head_files(tools, joint)
                    if joint:
                        from scripts.openbind.profiling import verify_head_joint as head
                    else:
                        from scripts.openbind.profiling import (
                            verify_head_projection as head,
                        )
                    rerun.head_files(Path(head.__file__).parent, joint)
                    if trainer.world_size != 8 or trainer.global_rank != rank:
                        raise ValueError("Unexpected head projection placement")
                    self.kernel_trial = head
                    self.kernel_name = "head"
                    self.kernel_checks = []
                if "adds_verifier_sha256" in plan:
                    from scripts.openbind.profiling import rerun, verify_bias_adds

                    rerun.validate_adds(plan)
                    control = "adds_control_sha256" in plan
                    rerun.adds_files(
                        Path(os.environ["PAIR_ROOT"])
                        / "candidate/src/scripts/openbind/profiling",
                        control,
                    )
                    if (
                        trainer.world_size != 8
                        or trainer.global_rank != rank
                        or rerun.sha(Path(verify_bias_adds.__file__))
                        != plan["adds_verifier_sha256"]
                    ):
                        raise ValueError("Unexpected ordered addition verification")
                    if control:
                        from scripts.openbind.profiling import verify_adds_control

                        if (
                            rerun.sha(Path(verify_adds_control.__file__))
                            != rerun.ADDS_CONTROL
                        ):
                            raise ValueError("Unexpected addition control")
                        self.kernel_trial = verify_adds_control
                    else:
                        self.kernel_trial = verify_bias_adds
                    self.kernel_name = "adds"
                    self.kernel_checks = []
                if "gate_trial_sha256" in plan or "gate_kernel_sha256" in plan:
                    from scripts.openbind.profiling import gate_trial, rerun

                    rerun.validate_gate_trial(plan)
                    rerun.check_gate_trial_files(
                        Path(os.environ["PAIR_ROOT"])
                        / "candidate/src/scripts/openbind/profiling"
                    )
                    if (
                        trainer.world_size != 8
                        or trainer.global_rank != rank
                        or rerun.sha(Path(gate_trial.__file__)) != rerun.GATE_TRIAL
                    ):
                        raise ValueError("Unexpected gate parity placement")
                    self.kernel_trial = gate_trial
                    self.kernel_name = "gate-parity"
                    self.kernel_checks = []
                if "gate_observer_sha256" in plan:
                    from scripts.openbind.profiling import gate_observer, rerun

                    rerun.validate_gate_probe(plan)
                    if (
                        trainer.world_size != 8
                        or trainer.global_rank != rank
                        or rerun.sha(Path(gate_observer.__file__))
                        != rerun.GATE_OBSERVER
                    ):
                        raise ValueError("Unexpected gate observer or placement")
                    self.kernel_trial = gate_observer
                    self.kernel_name = "gate"
                    self.kernel_checks = []
                if "aux_overlap_sha256" in plan:
                    from scripts.openbind.profiling import rerun, verify_aux_overlap

                    rerun.validate_aux_overlap(plan)
                    rerun.aux_overlap_file(Path(verify_aux_overlap.__file__).parent)
                    if trainer.world_size != 8 or trainer.global_rank != rank:
                        raise ValueError("Unexpected auxiliary overlap placement")
                    self.kernel_trial = verify_aux_overlap
                    self.kernel_name = "overlap"
                    self.kernel_checks = []
                if "tpf_joint_sha256" in plan:
                    from scripts.openbind.profiling import rerun, tpf_joint_route

                    rerun.validate_tpf_joint(plan)
                    if trainer.world_size != 8 or trainer.global_rank != rank:
                        raise ValueError("Unexpected attention comparison placement")
                    self.kernel_trial = tpf_joint_route
                    self.kernel_name = "joint"
                    self.kernel_checks = []
                if "slot_observer_sha256" in plan:
                    from scripts.openbind.profiling import rerun, tpf_slot_observer

                    rerun.validate_slot_probe(plan)
                    if (
                        trainer.world_size != 8
                        or trainer.global_rank != rank
                        or rerun.sha(Path(tpf_slot_observer.__file__))
                        != rerun.SLOT_OBSERVER
                    ):
                        raise ValueError("Unexpected attention observer or placement")
                    self.kernel_trial = tpf_slot_observer
                    if "slot_inputs_sha256" in plan:
                        from scripts.openbind.profiling import tpf_slot_inputs

                        if (
                            rerun.sha(Path(tpf_slot_inputs.__file__))
                            != rerun.SLOT_INPUTS
                        ):
                            raise ValueError("Changed packed input observer")
                        self.kernel_trial = tpf_slot_inputs
                    self.kernel_name = "slot"
                    self.kernel_checks = []
                if "residual_trial_sha256" in plan or "residual_bf16_sha256" in plan:
                    from scripts.openbind.profiling import rerun, residual_trial

                    rerun.validate_residual_probe(plan)
                    trial = Path(residual_trial.__file__)
                    if (
                        trainer.world_size != 8
                        or trainer.global_rank != rank
                        or rerun.sha(trial) != rerun.RESIDUAL_TRIAL
                        or rerun.sha(trial.with_name("residual_bf16.py"))
                        != rerun.RESIDUAL_BF16
                    ):
                        raise ValueError("Unexpected residual trial placement or code")
                    self.kernel_trial = residual_trial
                    self.kernel_name = "residual"
                    self.kernel_checks = []
                if "bmm_observer_sha256" in plan:
                    from scripts.openbind.profiling import bmm_observer, rerun

                    rerun.validate_bmm_probe(plan)
                    if (
                        trainer.world_size != 8
                        or trainer.global_rank != rank
                        or rerun.sha(Path(bmm_observer.__file__)) != rerun.BMM_OBSERVER
                    ):
                        raise ValueError("Unexpected BMM probe placement or code")
                    if "bmm_trial_sha256" in plan:
                        from scripts.openbind.profiling import (
                            bmm_pack_trial,
                            check_bmm_pack,
                        )

                        if (
                            rerun.sha(Path(bmm_pack_trial.__file__)) != rerun.BMM_TRIAL
                            or rerun.sha(Path(check_bmm_pack.__file__))
                            != rerun.BMM_PACK
                        ):
                            raise ValueError("Changed BMM packing trial")
                        self.kernel_trial = bmm_pack_trial
                        self.kernel_name = "bmm"
                        self.kernel_checks = []
                    elif rank == 0:
                        self.bmm_observer = bmm_observer
                if plan["experiment"] == "bias-copy":
                    from scripts.openbind.profiling import verify_bias_copy

                    self.grad_probe = verify_bias_copy.install(rank)
                    self.update_checks = []
                if plan["experiment"] == "bias-sdpa":
                    from scripts.openbind.profiling import rerun

                    self.grad_probe = rerun.sdpa_probe(plan).install(rank)
                    self.update_checks = []
                if plan.get("reduce_memory"):
                    from scripts.openbind.profiling import verify_reduce_memory

                    verify_reduce_memory.install(
                        pl_module,
                        trainer,
                        out,
                        plan["per_node"],
                        plan.get("release_first", False),
                    )
                loop_smoke(self, pl_module, trainer, plan)
                if plan["experiment"] == "grad-runs":
                    from scripts.openbind.profiling import verify_grad_runs

                    self.update_checks = verify_grad_runs.install(pl_module, trainer)
                if plan["experiment"] == "group-index":
                    from scripts.openbind.profiling import verify_group_index

                    self.update_checks = verify_group_index.install(pl_module, trainer)
                if "stack_index_check" in plan:
                    stack_index_smoke(self, pl_module, trainer, plan)
                if plan["experiment"] == "grad-foreach":
                    from scripts.openbind.profiling import verify_grad_foreach

                    self.update_checks = verify_grad_foreach.install(pl_module, trainer)
                if plan["experiment"] == "ema-foreach":
                    from scripts.openbind.profiling import verify_ema

                    self.update_checks = verify_ema.install(pl_module, trainer)

        def inner_ranges(self, attention, mult):
            for name in ("_attention", "_cueq_triangle_attn", "_triton_evo_attn"):
                instrument(attention, name, deep=True)
            instrument(mult, "_cueq_triangle_mult", deep=True)
            instrument(
                mult.BaseTriangleMultiplicativeUpdate, "_combine_projections", deep=True
            )

        def outer_ranges(self, pl_module):
            if aux_queue:
                from openfold3.projects.of3_all_atom import model as all_atom

                # Mark the end of queued work before shape-dependent operations.
                # The original calls stay on the original stream in both spans.
                instrument(
                    pl_module.model.aux_heads.pairformer_embedding,
                    "forward",
                    "aux_embedding",
                )
                instrument(
                    all_atom, "safe_multi_chain_permutation_alignment", "post_rollout"
                )
            if detail and mode == "nsys" and os.getenv("RUN_KEY") == "candidate-nsys":
                from openfold3.core.model.structure.diffusion_module import _TokenReplay

                # DispatchCounts restores the original method after batch zero.
                # Mark the host replay call outside the captured transformer.
                instrument(_TokenReplay, "run", "_TokenReplay.run", deep=True)
            for name, module in pl_module.model.named_modules():
                if name in (
                    "template_embedder",
                    "msa_module",
                    "pairformer_stack",
                    "aux_heads",
                    "sample_diffusion",
                ):
                    instrument(
                        module,
                        "forward",
                        "template" if name == "template_embedder" else name,
                    )
                elif not phases and type(module).__name__.startswith(
                    ("Triangle", "OuterProductMean", "SwiGLUTransition")
                ):
                    instrument(module, "forward", name, deep=True)

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if batch_idx == 1:
                self.outer_ranges(pl_module)
            if step != trainer.global_step + 1 or step != batch_idx + 201:
                raise ValueError("Step mismatch")
            if step == int(os.getenv("STOP", "400")) + 1:
                torch.cuda.synchronize()
                self._flush_ready()
                if phases:
                    finish_phases(self, trainer)
                if hasattr(self, "kernel_trial"):
                    if len(self.kernel_checks) != (44 if slot_window else 5):
                        raise ValueError("Incomplete kernel check")
                    with (out / f"{self.kernel_name}-checks.json").open("x") as stream:
                        json.dump(self.kernel_checks, stream, allow_nan=False)
                if hasattr(self, "grad_probe"):
                    self.grad_probe.remove()
                if hasattr(self, "index_checks"):
                    from scripts.openbind.profiling import verify_group_index

                    verify_group_index.validate(self.index_checks, rank)
                    with (out / "index-checks.json").open("x") as stream:
                        json.dump(self.index_checks, stream, allow_nan=False)
                if hasattr(self, "loop_checks"):
                    optimizer = finish_loop(self)
                    if getattr(self, "norm384", False):
                        (out / "optimizer-checks.json").write_text(
                            json.dumps(optimizer, allow_nan=False)
                        )
                    else:
                        self.update_checks = optimizer
                if self.update_checks is not None:
                    if len(self.update_checks) != 5:
                        raise ValueError("Expected five successful update checks")
                    (out / "update-checks.json").write_text(
                        json.dumps(self.update_checks, allow_nan=False)
                    )
                trainer.strategy.barrier()
                (out / "prefix").write_text(str(step - 1))
                raise PrefixComplete()
            super().on_train_batch_start(trainer, pl_module, batch, batch_idx)
            if hasattr(self, "kernel_trial"):
                self.kernel_tracker = self.kernel_trial.install(
                    pl_module.model,
                    crop=768,
                    **(
                        dict(rank=rank, step=step)
                        if self.kernel_name in ("adds", "head", "overlap")
                        else {}
                    ),
                )
                if slot_window:
                    self.collective_tracker = slot_collectives.install(
                        pl_module.grad_manager, trainer.strategy, pl_module.device
                    )
            elif step == 203 and hasattr(self, "bmm_observer"):
                self.kernel_tracker = self.bmm_observer.install(
                    pl_module.model, crop=768
                )

        def on_exception(self, trainer, pl_module, exception):
            if hasattr(self, "collective_tracker"):
                self.collective_tracker.remove()
            if hasattr(self, "kernel_tracker"):
                self.kernel_tracker.remove()
            if hasattr(self, "grad_probe"):
                self.grad_probe.remove()
            if hasattr(self, "gc_probe"):
                self.gc_probe.remove()
            if hasattr(self, "pair_layout"):
                self.pair_layout.remove()
            super().on_exception(trainer, pl_module, exception)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            global step, cycle, capture, phase_timer
            if hasattr(self, "kernel_tracker"):
                probe = self.kernel_tracker.close()
                del self.kernel_tracker
                if hasattr(self, "kernel_trial"):
                    self.kernel_trial.validate(probe, crop=768)
                    row = dict(step=step, rank=rank, proof=probe)
                    if slot_window:
                        row["collectives"] = self.collective_tracker.close()
                        del self.collective_tracker
                    self.kernel_checks.append(row)
                else:
                    self.bmm_observer.validate(probe, crop=768)
                    with (out / "bmm-203.json").open("x") as stream:
                        json.dump(probe, stream, allow_nan=False)
            if receiver is not None and step in (201, 220, 244):
                resources.append(queue_thread.usage(step))
            if hasattr(self, "grad_probe"):
                self.update_checks.append(self.grad_probe.finish_step(step))
            if batch_idx == 0 and hasattr(self, "pair_layout"):
                from scripts.openbind.profiling import pair_layout

                receipt = self.pair_layout.close()
                del self.pair_layout
                pair_layout.validate(receipt, self.layout_crop)
                (out / "pair-layout.json").write_text(
                    json.dumps(receipt, allow_nan=False)
                )
            if mode in ("prefill", "paired") and step == 220:
                torch.cuda.synchronize()
                trainer.strategy.barrier()
                t0 = monotonic_ns()
                if mode == "prefill":
                    for _ in range(int(os.environ["STOP"]) - 220):
                        self.buffer.append(self.take(self.iterator))
                trainer.strategy.barrier()
                (out / "prime.json").write_text(
                    json.dumps(
                        dict(
                            prime_ms=(monotonic_ns() - t0) / 1e6,
                            depth=self.iterator._prefetch_factor,
                            queued=len(self.buffer),
                        )
                    )
                )
            if mode in ("prefill", "paired") and step == int(os.environ["STOP"]):
                torch.cuda.synchronize()
            if phases and step == 244:
                # End the window at the last optimizer step, before fetching 245.
                torch.cuda.synchronize(self.device)
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
            if phases:
                if step == 220:
                    from scripts.openbind.profiling.phase_clock import Clock

                    phase_timer = Clock(self.device)
                    if kernel_capture:
                        phase_timer = kernel_window.Window(phase_timer, torch, lo, hi)
                elif kernel_capture and step > 220:
                    phase_timer.advance(step)
                if step == 244:
                    self.phase_receipt = phase_timer.finish()
                    phase_timer = None
            if trainer.global_step != step:
                raise ValueError("Optimizer step mismatch")
            events.append(
                dict(
                    step=step,
                    rank=rank,
                    phase="boundary",
                    time=monotonic_ns(),
                    allocated=torch.cuda.memory_allocated(),
                    reserved=torch.cuda.memory_reserved(),
                )
            )
            if hasattr(self, "gc_probe"):
                self.gc_probe.boundary(step, events[-1]["time"])
                if step == 400:
                    gc_payload = self.gc_probe.finish()
                    with (out / "gc.json").open("x") as stream:
                        json.dump(gc_payload, stream, allow_nan=False)
            flush()
            if step == 400 and hasattr(self, "handoffs"):
                if [r["step"] for r in self.handoffs] != list(range(201, 401)):
                    raise ValueError("Incomplete trainer IPC coverage")
                with (out / "handoff.json").open("x") as stream:
                    json.dump(self.handoffs, stream, allow_nan=False)
            if detail and step == lo - 1:
                if mode == "perf":
                    import host_perf

                    host_perf.start(out, "trainer")
                if mode == "cupti":
                    from scripts.openbind.profiling.cupti import Capture

                    capture = Capture(
                        out / "activity", os.environ["CUPTI_LIBRARY"]
                    ).start()
                if mode == "nsys":
                    torch.cuda.cudart().cudaProfilerStart()
                if mode == "torch":
                    self.prof = torch.profiler.profile()
                    self.prof.start()
                if mode == "memory":
                    torch.cuda.memory._record_memory_history(max_entries=600000)
            if detail and step == hi:
                if mode == "perf":
                    import host_perf

                    host_perf.finish()
                if capture is not None:
                    capture.stop()
                    capture = None
                if mode == "nsys":
                    torch.cuda.cudart().cudaProfilerStop()
                if mode == "torch":
                    self.prof.stop()
                    self.prof.export_chrome_trace(str(out / "trace.json"))
                    averages = self.prof.key_averages()
                    for key in (
                        "self_cpu_time_total",
                        "self_cuda_time_total",
                        "cuda_time_total",
                        "cpu_time_total",
                    ):
                        (out / key).write_text(
                            averages.table(sort_by=key, row_limit=-1)
                        )
                if mode == "memory":
                    torch.cuda.memory._dump_snapshot(str(out / "snapshot.pickle"))
                    torch.cuda.memory._record_memory_history(enabled=None)
            step += 1
            cycle = -1

    metrics.UpdateMetrics = Trace
    plan = (
        json.loads((Path(os.environ["PAIR_ROOT"]) / "plan.json").read_bytes())
        if phases
        else {}
    )
    kernel_capture = phases and detail and "kernel_window_sha256" in plan
    aux_queue = phases and "aux_queue_sha256" in plan
    if aux_queue:
        from scripts.openbind.profiling import aux_queue_clock, rerun

        rerun.validate_phase_probe(plan)
        if rerun.sha(Path(aux_queue_clock.__file__)) != plan["aux_queue_sha256"]:
            raise ValueError("Unexpected auxiliary queue reader")
    slot_window = phases and "slot_window_sha256" in plan
    if slot_window:
        from scripts.openbind.profiling import rerun, slot_collectives
        from scripts.openbind.profiling import tpf_slot_observer as window_observer

        rerun.validate_phase_probe(plan)
        if (
            rerun.sha(Path(window_observer.__file__)) != plan["slot_window_sha256"]
            or rerun.sha(Path(slot_collectives.__file__))
            != plan["slot_collectives_sha256"]
        ):
            raise ValueError("Unexpected memory observation setup")
    if kernel_capture:
        from scripts.openbind.profiling import kernel_window, rerun

        rerun.validate_phase_probe(plan)
        if (
            rank != 0
            or rerun.sha(Path(kernel_window.__file__)) != plan["kernel_window_sha256"]
        ):
            raise ValueError("Unexpected rank-zero trace setup")
    if "receiver_sha256" in plan:
        from scripts.openbind.profiling import queue_thread, rerun

        rerun.validate_phase_probe(plan)
        if rerun.sha(Path(queue_thread.__file__)) != plan["receiver_sha256"]:
            raise ValueError("Unexpected training receiver")
        resources = []
        with queue_thread.training_prefix(rank) as receiver:
            with suppress(PrefixComplete):
                pilot_rank.main(Path(sys.argv[1]))
            proof = dict(rank=rank, resources=resources, deliveries=receiver.receipt())
            queue_thread.check_record(proof, rank)
        with (out / "receiver.json").open("x") as stream:
            json.dump(proof, stream, allow_nan=False)
    else:
        with suppress(PrefixComplete):
            pilot_rank.main(Path(sys.argv[1]))
