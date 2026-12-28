"""Check the same indexed first draw on both ordered-addition timing arms."""

import inspect
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_adds_pair as stock
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

BATCH_CALL = "_checked_index_batch"


def counts(calls):
    """Validate the 9721 rank-zero workload before normalizing to 9310."""
    if not isinstance(calls, dict):
        raise ValueError("Missing indexed dispatch")
    splits, checks = calls.get(rerun.INDEX_CALL), calls.get(BATCH_CALL)
    if not (
        type(splits) is type(checks) is int
        and (splits, checks) == (8, 4)
        and rerun.CLIP_CALL not in calls
    ):
        raise ValueError("Unexpected indexed dispatch or batched optimizer")
    return dict(first_index_calls=splits, first_batch_checks=checks)


def _observer(base, rank):
    class Counts(base):
        def on_train_start(self, trainer, pl_module):
            super().on_train_start(trainer, pl_module)
            module, target = rerun.CLIP_CALL.split(":")
            owner, method = target.split(".")
            manager = getattr(import_module(module), owner)
            module, helper = rerun.INDEX_CALL.split(":")
            source = import_module(module)
            check = getattr(source, BATCH_CALL, None)
            if not (
                self.chunk_observer is not None
                and not self.chunk_smoke
                and not self.compiled
                and trainer.is_global_zero == (rank == 0)
                and type(pl_module.grad_manager) is manager
                and not hasattr(manager, method)
                and not hasattr(pl_module.grad_manager, method)
                and callable(getattr(source, helper, None))
                and callable(check)
            ):
                raise ValueError("Unexpected compilation, indexing or optimizer route")
            if rank == 0:
                if self.stack is None or self.expected != [
                    rerun.PREP_CALL,
                    rerun.CHUNK_CALL,
                ]:
                    raise ValueError("Unexpected first-batch observer")

                def checked(*args, **kwargs):
                    result = check(*args, **kwargs)
                    if result is not True:
                        raise ValueError("Unexpected first-batch indexing fallback")
                    self.record(BATCH_CALL)
                    return result

                self._instrument(source, helper, rerun.INDEX_CALL)
                self.stack.enter_context(patch.object(source, BATCH_CALL, checked))
                self.expected.extend((rerun.INDEX_CALL, BATCH_CALL))

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if rank == 0 and batch_idx == 0:
                if self.stack is None or trainer.global_step != 201:
                    raise ValueError("Missing rank-zero dispatch on update 201")
                counts(self.counts)
            return super().on_train_batch_end(
                trainer, pl_module, outputs, batch, batch_idx
            )

    return Counts


def source():
    """Preserve the 9518/9519 role checks, receiver and all addition receipts."""
    path = rerun.HERE / stock.ENTRY
    require(path.resolve(strict=True) == path and rerun.sha(path) == stock.RANK)
    text = path.read_text()
    observer = (
        f'BATCH_CALL = "{BATCH_CALL}"\n\n\n'
        + inspect.getsource(counts)
        + "\n\n"
        + inspect.getsource(_observer)
    )
    for old, new in (
        ("import sys\n", "import sys\nfrom importlib import import_module\n"),
        ("import adds_fast\nelse:", "import adds_fast, rerun\nelse:"),
        ("    import adds_fast\n", "    import adds_fast\n    import rerun\n"),
        (
            'and plan["expected_calls"]',
            'and "receiver_loop" not in plan\n        and plan["expected_calls"]',
        ),
        (
            "def run(path, pilot_rank, metrics):",
            observer + "\n\ndef run(path, pilot_rank, metrics):\n"
            "    from scripts.openbind import dispatch",
        ),
        (
            '        with patch.object(metrics, "UpdateMetrics", Metrics):',
            """        with (
            patch.object(metrics, "UpdateMetrics", Metrics),
            patch.object(
                dispatch, "DispatchCounts", _observer(dispatch.DispatchCounts, rank)
            ),
        ):""",
        ),
        (
            "        tracker.close()",
            """        if rank == 0:
            counts(json.loads((path.parent / "dispatch.json").read_bytes()))
        tracker.close()""",
        ),
    ):
        require(text.count(old) == 1)
        text = text.replace(old, new)
    compile(text, stock.ENTRY, "exec")
    return text


def adapt(folder):
    """Replace only the pinned worker in a disposable staging directory."""
    path = Path(folder) / stock.ENTRY
    replace(path, stock.RANK, [((rerun.HERE / stock.ENTRY).read_text(), source(), 1)])
    return rerun.sha(path)
