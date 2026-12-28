"""Private incremental softmax screen over the compiled ordered-adds pair.

After preparing a fresh receiver pair, call adapt(root, plan) in place of
stack_adds_pair_prepare.adapt. The staged stack_adds_pair reader owns both
preflight and export. The existing launcher keys retain their ordering.

* candidate-adds-original / original runs ordered FP32 adds + native softmax.
* candidate-adds-fused / fused runs the direct strided 9607 forward and VJP.

Both arms use background delivery and the same chosen optimizer. No
diagnostic shadow, gradient hooks or per-operation synchronization run here.
"""

import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import softmax_prepare as smoke
from scripts.openbind.profiling import stack_adds_pair_prepare as base
from scripts.openbind.profiling.output_leaf_prepare import _replace

pair = base.pair
rerun = base.rerun
require = pair.require
SMOKE = "profiling/repeat-XekF10AB"
PROOF = "3784630c1bf47bd5df4126c2e84ae36403b8b229d41f6ddf85b5333fe8d6385b"
FAST = "5ad0d8648f25fb57d2ae158a2219fb345a1743f475e6c959b705b51a7962efd5"
RANK = "40824abf3da415306b121cb245c8bb4ee85eb7c7f03f7502de214c4996377802"
LOOP_RANK = "e153402fff87ac52c178cb8be06d4490a4c75be4e1663e4ce1e98afc1e35e8f3"
READER = "923a4ee47d648ed0e006943283cac8961217bbba42c10db2a03720fd19fcad79"
LOOP_READER = "e7ba55713e7f993e22fc370dee4c37b4bb71b2c8f1f3517680eeaca478cd2c75"
ROLES = {"original": "ordered", "fused": "softmax"}
DELIVERY = "2a4a3d247cce5e9f6f0986f218c31db7b62d80ac5a84e6034f0ee1a88f329a67"
INDEX = "cbc7f8c480c0bfdc883dfbb21d130247fe3573194eac23e30efd53023a7c37c8"


def pins(loop=False):
    """Exact helper file hashes for either optimizer's private pair reader."""
    require(type(loop) is bool, "Expected one optimizer choice")
    helpers = rerun.adds_helpers(True) | smoke.PINS
    return {
        **{name: pin for name, pin in helpers.values()},
        "stack_adds_pair.py": LOOP_READER if loop else READER,
        pair.ENTRY: LOOP_RANK if loop else RANK,
        "adds_fast.py": FAST,
        "receiver_pair.py": DELIVERY,
        "queue_thread.py": rerun.RECEIVER_SHA256,
        "receive_rank.py": rerun.RECEIVE_RANK_SHA256,
        "stack_index_pair.py": INDEX,
    }


# Count completed, eligible CUDA driver submissions. A missing backward,
# packed bias, second invocation or changed binding invalidates the update.
LAUNCH = """        from scripts.openbind.profiling import bias_softmax as kernel

        self.kernel = kernel
        self.launch = launch = kernel._launch
        _require(not hasattr(launch, "__wrapped__"), "kernel binding")

        @wraps(launch)
        def counted(which, *args, **kwargs):
            _require(
                self.active and self.mode == "softmax"
                and type(which) is int and which in (0, 2),
                "strided softmax dispatch",
            )
            result = launch(which, *args, **kwargs)
            self.counts["strided_launches" if which == 0 else "backwards"] += 1
            return result

        fused = trial.adds.fused() if mode == "ordered" else None"""

ORIGINAL = """                if mode == "strided":
                    scores = scores + mask
                    scores = scores + bias
                    self.counts["strided"] += 1
                elif mode == "contiguous":
                    scores = scores + mask
                    scores = scores + bias.contiguous()
                    self.counts["contiguous"] += 1
                else:
                    if bias.stride() != bias_stride:
                        # Only the two singleton strides may differ. Canonicalize
                        # with views to keep both input and gradient copy-free.
                        bias = (
                            bias.movedim(2, -1)
                            .view(1, 1, n, n, target[2])
                            .movedim(-1, 2)
                        )
                    scores = fused(scores, mask, bias)
                    self.counts["fused"] += 1
                scores = module.softmax_no_cast(scores, dim=-1)"""
DIRECT = """                if bias.stride() != bias_stride:
                    bias = (
                        bias.movedim(2, -1)
                        .view(1, 1, n, n, target[2])
                        .movedim(-1, 2)
                    )
                if mode == "ordered":
                    scores = fused(scores, mask, bias)
                    scores = module.softmax_no_cast(scores, dim=-1)
                else:
                    scores = kernel.apply(scores, mask, bias)
                self.counts[mode] += 1"""

FAST_EDITS = {
    '"""Time one ordered FP32 additions variant over a complete 768 run.': (
        '"""Time an ordered-adds or direct strided softmax pass over a 768 run.'
    ),
    "Only the additions change": "Only the softmax fusion changes",
    'MODES = ("original", "strided", "contiguous", "fused")': (
        'MODES = ("ordered", "softmax")\n'
        'COUNTS = (*MODES, "strided_launches", "backwards")'
    ),
    rerun.ADDS_HELPERS["adds_verifier"][1]: smoke.CAPTURE_SHA,
    "expected = dict(version=1,": "expected = dict(version=2,",
    "expected.update(dict.fromkeys(MODES, 0))": (
        "expected.update(dict.fromkeys(COUNTS, 0))\n"
        '    if mode == "softmax":\n'
        "        expected.update(strided_launches=48, backwards=24)"
    ),
    "self.counts = dict.fromkeys(MODES, 0)\n        gpu": (
        "self.counts = dict.fromkeys(COUNTS, 0)\n        gpu"
    ),
    '        fused = trial.adds.fused() if mode == "fused" else None': LAUNCH,
    """            if mode == "original":
                self.counts["original"] += 1
                return original(query, key, value, biases, use_high_precision)

""": "",
    ORIGINAL: DIRECT,
    "        self.timed = module._attention = timed": (
        "        self.counted = kernel._launch = counted\n"
        "        self.timed = module._attention = timed"
    ),
    "            self.active\n            and (": (
        "            self.active and self.kernel._launch is self.counted\n"
        "            and ("
    ),
    "                version=1,": "                version=2,",
    "self.counts = dict.fromkeys(MODES, 0)\n        return row": (
        "self.counts = dict.fromkeys(COUNTS, 0)\n        return row"
    ),
    "        self.active = False": (
        "        self.active = False\n"
        "        if self.kernel._launch is self.counted:\n"
        "            self.kernel._launch = self.launch"
    ),
    "                and self.module._attention is self.timed": (
        "                and self.kernel._launch is self.counted\n"
        "                and self.module._attention is self.timed"
    ),
    "    for src, sha in (": (
        "    from scripts.openbind.profiling import bias_softmax as kernel\n\n"
        "    for src, sha in (\n"
        f'        (kernel, "{smoke.KERNEL[1]}"),'
    ),
    "    return _Timing(module,": (
        "    stats = kernel.validate(kernel.build())\n"
        '    _require(all(t["local_bytes"] == 0 for t in stats.values()), "spills")\n'
        "    return _Timing(module,"
    ),
}

RANK_EDITS = {
    'MODES = ("original", "fused")': 'MODES = ("ordered", "softmax")',
    "*adds_fast.MODES": "*adds_fast.COUNTS",
}


def reader_edits(loop):
    edits = {
        "bias-adds-768-control.json": "bias-softmax-768-upstream.json",
        "ORIGINAL_JOB FUSED_JOB": "ORDERED_ADDS_JOB STRIDED_SOFTMAX_JOB",
        pair.SMOKE: SMOKE,
        pair.PROOF: PROOF,
        pair.FAST: FAST,
        pair.RANK: RANK,
        '        case="stack-adds-pair",': (
            '        case="stack-adds-pair",\n'
            "        stack_softmax_pair=True,\n"
            '        original_mode="ordered",\n'
            '        fused_mode="softmax",'
        ),
        "    ranks = [worker.validate(read(p), rank, mode)": (
            f"    roles = {ROLES!r}\n"
            '    require(mode in roles, "Unknown softmax timing role")\n'
            "    ranks = [worker.validate(read(p), rank, roles[mode])"
        ),
        "        original=arms[0][0],": (
            '        original_mode="ordered",\n'
            '        fused_mode="softmax",\n'
            "        original=arms[0][0],"
        ),
    }
    if loop:
        edits[pair.LOOP_RANK] = LOOP_RANK
    return edits


def _stage(tools, loop):
    smoke._stage(tools)
    _replace(tools / "adds_fast.py", pair.FAST, FAST_EDITS)
    _replace(tools / pair.ENTRY, pair.LOOP_RANK if loop else pair.RANK, RANK_EDITS)
    reader = tools / "stack_adds_pair.py"
    source = base.LOOP_READER if loop else base.STOCK_READER
    # Rebind every original smoke path and scheduler guard together.
    _replace(reader, source, reader_edits(loop))
    reader.write_text(reader.read_text().replace("9513", "9608"))
    require(
        all(rerun.sha(tools / name) == digest for name, digest in pins(loop).items()),
        "Unexpected softmax timing helpers",
    )


def _fields(loop):
    return dict(
        stack_softmax_pair=True,
        original_mode="ordered",
        fused_mode="softmax",
        adds_smoke_job=9608,
        adds_rank_sha256=LOOP_RANK if loop else RANK,
        adds_fast_sha256=FAST,
        **{k + "_sha256": value[1] for k, value in smoke.PINS.items()},
    )


def validate_plan(plan):
    """Validate local fields and pass the original private-pair contract through."""
    require(type(plan) is dict, "Expected a softmax timing plan")
    loop = plan.get("receiver_loop") is True
    fields = _fields(loop)
    require(
        all(type(plan.get(k)) is type(v) and plan[k] == v for k, v in fields.items()),
        "Wrong softmax roles, sources or smoke",
    )
    original = {k: v for k, v in plan.items() if k not in fields}
    original.update({k: v for k, v in pair.fields(loop=loop).items() if k in fields})
    pair.validate_plan(original)


def adapt(root, plan):
    """Apply both timing overlays before the first private submission."""
    root = Path(root)
    base.adapt(root, plan)
    loop = plan.get("receiver_loop") is True
    pair.stage(root, plan)
    for side in ("baseline", "candidate"):
        src = root / side / "src"
        manifest = root / side / "preflight/helpers"
        keys = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
        _stage(src / smoke.TOOLS, loop)
        keys.add(f"{smoke.TOOLS}/{smoke.KERNEL[0]}")
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in keys})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    plan.update(_fields(loop))
    validate_plan(plan)
    pair.graph.sources(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
