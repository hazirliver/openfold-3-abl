"""Compare ordered additions with background delivery in both arms."""

import json
import tempfile
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import stack_adds_pair as pair
    from scripts.openbind.profiling.stack_index_pair_prepare import _replace
else:
    import stack_adds_pair as pair
    from stack_index_pair_prepare import _replace

rerun = pair.rerun
HERE = Path(__file__).resolve().parent
HEAD_READER = "e40f4515e6a4070c57dc11165a8abea3d330bbff7fd983cfef0ffff3618e96e6"
STOCK_READER = "889f763660dfd99939b861ca4dea86f0cfe53c9ab81be51924c4d29f89240b23"
LOOP_READER = "78fb0fd2ab69d8c7e43edb44430f2397ce208ae8c16a6fe6718f9ceb4416fdab"
EXTRA = ("stack_index_pair.py", "adds_fast.py")


def _addition_files(folder, loop):
    """Keep both 9518 panel pins and isolate the new optimizer dispatch guard."""
    reader = HERE / "stack_adds_pair.py"
    rank = HERE / pair.ENTRY
    pair.require(
        rerun.sha(reader) == LOOP_READER and rerun.sha(rank) == pair.RANK,
        "Unexpected additions reader or rank source",
    )
    if loop:
        original = 'and plan["expected_calls"] == [rerun.PREP_CALL, rerun.CHUNK_CALL]'
        guard = (
            'and plan["receiver_loop"] is True\n        '
            'and plan["expected_calls"] == [rerun.PREP_CALL, '
            "rerun.CHUNK_CALL, rerun.CLIP_CALL]"
        )
        target = folder / rank.name
        target.write_text(rank.read_text().replace(original, guard))
        pair.require(rerun.sha(target) == pair.LOOP_RANK, "Changed optimizer guard")
        return reader, target

    # The old evaluator verifies the entire reader file byte for byte.
    source = reader.read_text()
    for new, old in (
        (f'LOOP_RANK = "{pair.LOOP_RANK}"\n', ""),
        ("fields(*, loop=False)", "fields()"),
        ("LOOP_RANK if loop else RANK", "RANK"),
        (
            'fields(loop=type(plan) is dict and plan.get("receiver_loop") is True)',
            "fields()",
        ),
        (
            "type(plan) is dict\n",
            'type(plan) is dict\n        and "receiver_loop" not in plan\n',
        ),
        ('plan["patch_sha256"]', "rerun.STACK_PLACEMENT_PATCH"),
        ('plan["adds_rank_sha256"]', "RANK"),
        (
            '        **({"receiver_loop": True} '
            'if plan.get("receiver_loop") else {}),\n',
            "",
        ),
    ):
        source = source.replace(new, old)
    start = source.index('    if plan.get("receiver_loop"):\n')
    target = folder / reader.name
    target.write_text(
        source[:start] + source[source.index("    return result,", start) :]
    )
    pair.require(rerun.sha(target) == STOCK_READER, "Changed original additions reader")
    return target, rank


def _delivery_reader(folder):
    """Reproduce the 9518/9519 reader without changing any legacy panel pins."""
    source = HERE / "receiver_pair.py"
    target = Path(folder) / source.name
    legacy = "5e4e0712b97410487103c68f4ff74bd7d2e1f69ae02e974e83181675c781dc14"
    ordered = "2a4a3d247cce5e9f6f0986f218c31db7b62d80ac5a84e6034f0ee1a88f329a67"
    pair.require(rerun.sha(source) == legacy, "Changed receiver comparison")
    target.write_text(
        source.read_text().replace(
            "resources(folder, key == KEYS[1])",
            'resources(folder, key == KEYS[1] or plan["case"] == "stack-adds-pair")',
        )
    )
    pair.require(rerun.sha(target) == ordered, "Changed dual delivery comparison")
    return target


def _stage(root, plan, reader, extra, module, files):
    """Only a fresh compiled receiver comparison may supply the two snapshots."""
    root = Path(root)
    staged = module.graph.read(root / "plan.json")
    loop = module is pair and staged.get("receiver_loop") is True
    delta = rerun.STACK_LOOP_PATCH if loop else rerun.STACK_PLACEMENT_PATCH
    module.require(
        (loop or "receiver_loop" not in staged)
        and {
            k: v
            for k, v in plan.items()
            if k not in ("nodes", "per_node", "train_seed")
        }
        == staged
        and {p.name for p in root.iterdir()}
        == {"baseline", "candidate", "candidate.patch", "plan.json", "run_pair.sh"}
        and all(
            {p.name for p in (root / side).iterdir()} == {"src", "preflight", "runs"}
            and not any((root / side / "runs").iterdir())
            for side in ("baseline", "candidate")
        )
        and rerun.sha(root / "candidate.patch") == delta,
        "Expected a fresh compiled comparison with the requested optimizer",
    )
    rerun.receiver_pair_plan(plan)
    module.graph.sources(root, plan)
    helpers = [HERE / name for name in extra] + files
    with tempfile.TemporaryDirectory() as tmp:
        helpers.append(reader(tmp))
        if module is pair:
            helpers.extend(_addition_files(Path(tmp), loop))
        additions = {
            f"scripts/openbind/profiling/{path.name}": path for path in helpers
        }
        for side in ("baseline", "candidate"):
            _replace(root / side, plan, "helpers", additions)
    plan.update(pair.fields(loop=True) if loop else module.fields())
    module.stage(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def adapt(root, plan):
    return _stage(
        root, plan, _delivery_reader, EXTRA, pair, rerun.adds_files(HERE, control=True)
    )


def adapt_head(root, plan):
    if __package__:
        from scripts.openbind.profiling import stack_head_pair as head
    else:
        import stack_head_pair as head

    def reader(folder):
        # Only this timing pair uses the new receiver case. Keep the original
        # and ordered-addition snapshots byte-identical.
        path = _delivery_reader(folder)
        path.write_text(path.read_text().replace("stack-adds-pair", "stack-head-pair"))
        head.require(
            rerun.sha(path) == HEAD_READER, "Changed projection delivery reader"
        )
        return path

    return _stage(
        root,
        plan,
        reader,
        ("stack_index_pair.py", "stack_head_pair.py", head.ENTRY),
        head,
        rerun.head_files(HERE, True),
    )
