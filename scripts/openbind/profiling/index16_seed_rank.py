"""Specialize the private 16-rank indexing observer for audit 9673."""

import inspect
from pathlib import Path

from scripts.openbind.profiling import index16_pair as pair
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_index_seed_pair as single
from scripts.openbind.profiling.snapshot_edits import replace
from scripts.openbind.summarize import require

SINGLE = "3ba96ff986f6878ea2dece498b0ab6c7c56920beb987d7354b0a16e3dfd33cf3"


def _check(helpers):
    require(
        type(helpers) is int and helpers > 0 and helpers % 2 == 0,
        "Expected a positive even count from rank zero on update 201",
    )


def source(helpers):
    """Embed the 9783/9784 checks with counts fixed by the 16-rank proof."""
    _check(helpers)
    path = rerun.HERE / "stack_index_seed_pair.py"
    require(
        path == Path(single.__file__).resolve(strict=True)
        and rerun.sha(path) == SINGLE,
        "Changed seed-43 indexing observer",
    )
    checks = (
        inspect.getsource(single.observe_first)
        + "\n\n"
        + inspect.getsource(single.counts)
    )
    # index16_pair keeps FIRST as the integer split count for the smoke reader.
    declarations = f"""import inspect
from unittest.mock import patch

FIRST = {helpers}
BATCH_CALL = {single.BATCH_CALL!r}
FIRST_COUNTS = dict(
    first_index_groups=FIRST // 2, first_index_completed=1, first_index_splits=FIRST
)


"""
    text = declarations + checks.replace("FIRST", "FIRST_COUNTS")
    compile(text, "index16_pair.py", "exec")
    return text


def adapt(folder, helpers):
    """Change just the disposable worker and return its new SHA256."""
    _check(helpers)
    path = Path(folder) / pair.ENTRY
    hook = "                    self.expected.append(rerun.INDEX_CALL)"
    replace(
        path,
        pair.RANK,
        [
            (
                "# Fixed first draw under the 8432 audit, verified against stock "
                "in 9887.\nFIRST_CALLS = 20",
                f"# Rank zero on update 201 of audit 9673.\nFIRST_CALLS = {helpers}",
                1,
            ),
            ('OF3_TRAIN_SEED="42"', 'OF3_TRAIN_SEED="43"', 1),
            ("parent-native-384-8433", "parent-native-384-8529", 1),
            (
                "                and hasattr(source, helper) == indexed",
                """                and type(pair.FIRST) is int
                and pair.FIRST == FIRST_CALLS
                and callable(getattr(source, "get_final_atom_permutation_index", None))
                and callable(getattr(source, "split_feats_by_id", None))
                and hasattr(source, pair.BATCH_CALL) == indexed
                and (not indexed or callable(getattr(source, pair.BATCH_CALL)))
                and hasattr(source, helper) == indexed""",
                1,
            ),
            (
                hook,
                hook
                + """
                    check = getattr(source, pair.BATCH_CALL)

                    def checked(*args, **kwargs):
                        result = check(*args, **kwargs)
                        pair.require(result is True, "Unexpected first batch fallback")
                        self.record(pair.BATCH_CALL)
                        return result

                    self.stack.enter_context(
                        patch.object(source, pair.BATCH_CALL, checked)
                    )
                    self.expected.append(pair.BATCH_CALL)
                pair.observe_first(self, source, indexed)""",
                1,
            ),
            (
                """            if rank == 0 and batch_idx == 0:
                calls = self.counts.get(rerun.INDEX_CALL)
                pair.require(
                    self.stack is not None
                    and rerun.CLIP_CALL not in self.counts
                    and (
                        type(calls) is int and calls == FIRST_CALLS
                        if indexed
                        else rerun.INDEX_CALL not in self.counts
                    ),
                    "Unexpected first-batch indexing count",
                )""",
                """            if rank == 0 and self.stack is not None:
                pair.require(
                    rerun.CLIP_CALL not in self.counts,
                    "Unexpected optimizer dispatch",
                )
                pair.counts(self.counts, pair.KEYS[int(indexed)])""",
                1,
            ),
        ],
    )
    return rerun.sha(path)
