"""Stage the 9490/9491 optimizer worker with indexing and fusion on both arms."""

import inspect
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_adds_pair as fusion
from scripts.openbind.profiling import stack_optimizer_pair as stock
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace

BATCH_CALL = "_checked_index_batch"


def counts(calls, batched):
    """Check rank zero's first draw before stripping the extra dispatch keys."""
    if not isinstance(calls, dict) or type(batched) is not bool:
        raise ValueError("Expected timed optimizer role and dispatch")
    splits, checks = calls.get(rerun.INDEX_CALL), calls.get(BATCH_CALL)
    if not (
        type(splits) is type(checks) is int
        and (splits, checks) == (8, 4)
        and (
            type(calls.get(rerun.CLIP_CALL)) is int and calls[rerun.CLIP_CALL] == 1
            if batched
            else rerun.CLIP_CALL not in calls
        )
    ):
        raise ValueError("Unexpected indexed dispatch or optimizer count")
    return dict(first_index_calls=splits, first_batch_checks=checks)


def _observe_index(counter, rank):
    module, helper = rerun.INDEX_CALL.split(":")
    source = import_module(module)
    check = getattr(source, BATCH_CALL, None)
    if not callable(getattr(source, helper, None)) or not callable(check):
        raise ValueError("Missing batch indexing implementation")
    if rank != 0:
        return

    def checked(*args, **kwargs):
        result = check(*args, **kwargs)
        if result is not True:
            raise ValueError("Unexpected first-batch indexing fallback")
        counter.record(BATCH_CALL)
        return result

    counter._instrument(source, helper, rerun.INDEX_CALL)
    counter.stack.enter_context(patch.object(source, BATCH_CALL, checked))
    counter.expected.extend((rerun.INDEX_CALL, BATCH_CALL))


def _pinned(worker):
    path = rerun.HERE / worker.ENTRY
    require(path.resolve(strict=True) == path and rerun.sha(path) == worker.RANK)
    return path.read_text()


def source():
    """Keep the optimizer roles and first-batch counter, reusing the fusion log."""
    text, adds = _pinned(stock), _pinned(fusion)
    # Reuse the exact per-step coverage checks and Metrics callback. Neither
    # side can select the original additions in this comparison.
    coverage = adds[adds.index("def _require(") : adds.index("def role(")]
    callback = adds[adds.index("    directory = folder") : adds.index("def main(")]
    original = text[
        text.index("    with patch.object(dispatch") : text.index("if __name__ ==")
    ]
    end = text[
        text.index("                calls = self.counts.get(") : text.index(
            "            return super().on_train_batch_end("
        )
    ]
    helpers = (
        f'BATCH_CALL = "{BATCH_CALL}"\n\n\n'
        + inspect.getsource(counts)
        + "\n\n"
        + inspect.getsource(_observe_index)
        + "\n\n"
        + coverage
    )
    for old, new in (
        ("import os\n", "import json\nimport os\n"),
        (
            "import queue_thread, receive_rank",
            "import adds_fast, queue_thread, receive_rank",
        ),
        ("def role(path):", helpers + "def role(path):"),
        ("def validate(rows, rank, mode):", "def validate(rows, rank):"),
        ("        and type(mode) is str\n        and mode in MODES\n", ""),
        (
            'adds_fast.validate(row["proof"], mode)',
            'adds_fast.validate(row["proof"], "fused")',
        ),
        (
            "        rank in range(8)\n        and all(env.get(k)",
            """        pair.KEYS == ("candidate-compiled", "candidate-batched")
        and pair.SIDES == ("baseline", "candidate")
        and rank in range(8)
        and all(env.get(k)""",
        ),
        (
            "        and not folder.is_symlink()",
            """        and not folder.is_symlink()
        and (root / side / "plan" / key).read_text().splitlines()[-1:]
        == [str(folder)]""",
        ),
        (
            '        and plan["expected_calls"]',
            f'''        and "receiver_loop" not in plan
        and type(plan.get("index_smoke_job")) is int
        and plan["index_smoke_job"] == 9721
        and type(plan.get("combined_smoke_job")) is int
        and plan["combined_smoke_job"] == 9968
        and type(plan.get("optimizer_smoke_job")) is int
        and plan["optimizer_smoke_job"] > 9968
        and Path(adds_fast.__file__).resolve() == tools / "adds_fast.py"
        and rerun.sha(Path(adds_fast.__file__)) == plan["adds_fast_sha256"]
        == "{fusion.FAST}"
        and plan["expected_calls"]''',
        ),
        (
            "    return folder, rank,",
            "    rerun.adds_files(tools, control=True)\n    return folder, rank,",
        ),
        (
            "                    self.expected.append(rerun.CLIP_CALL)",
            """                    self.expected.append(rerun.CLIP_CALL)
            _observe_index(self, rank)""",
        ),
        (
            end,
            """                if self.stack is None or trainer.global_step != 201:
                    raise ValueError("Missing first-batch dispatch")
                counts(self.counts, batched)
""",
        ),
        (original, callback),
        (
            "adds_fast.install(pl_module.model, mode, crop=768)",
            'adds_fast.install(pl_module.model, "fused", crop=768)',
        ),
        (
            '        with patch.object(metrics, "UpdateMetrics", Metrics):',
            """        with (
            patch.object(metrics, "UpdateMetrics", Metrics),
            patch.object(dispatch, "DispatchCounts", Counts),
        ):""",
        ),
        (
            "        tracker.close()",
            """        if rank == 0:
            counts(pair.graph.read(path.parent / "dispatch.json"), batched)
        tracker.close()""",
        ),
        ("    validate(rows, rank, mode)", "    validate(rows, rank)"),
    ):
        require(text.count(old) == 1)
        text = text.replace(old, new)
    compile(text, stock.ENTRY, "exec")
    return text


def adapt(folder):
    """Only rewrite an unmodified disposable optimizer worker copy."""
    path = Path(folder) / stock.ENTRY
    replace(path, stock.RANK, [(_pinned(stock), source(), 1)])
    return rerun.sha(path)
