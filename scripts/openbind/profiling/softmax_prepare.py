"""Prepare one private detached SM90 softmax replay on the 9513 live path.

The observed softmax still returns its original result. The extra kernel
runs only after the live backward and removal of all observation hooks.
The stock and ordered-addition controls retain their original comparisons.
"""

import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import graph_depth, rerun
from scripts.openbind.profiling.output_leaf_prepare import TOOLS, _replace

require = graph_depth.require
KERNEL = (
    "bias_softmax.py",
    "1a8e415e084baa9977d78859df2f113388118d388b26cac98d55ed64f5ff46b6",
)
CAPTURE_SHA = "47d847669c4084f14e99680bafc4154582691357d0b8e16f1bdd89598de7a813"
CONTROL_SHA = "188596acbeb9a72eaca84f2c2791070ccfe2c4c07399e579bed26db7dbfcddbe"
PINS = {
    "adds_verifier": ("verify_bias_adds.py", CAPTURE_SHA),
    "adds_control": ("verify_adds_control.py", CONTROL_SHA),
    "softmax_kernel": KERNEL,
}
COUNTS = dict(
    forwards=2,
    backwards=2,
    strided=2,
    probabilities=2,
    outputs=2,
    input_grads=6,
    score_grads=2,
    bias_grads=2,
)

CAPTURE = {
    "            return softmax(t, dim=dim)": """            prob = softmax(t, dim=dim)
            _check(prob, device, meta["scores_shape"], True, "live probabilities")
            _require(prob.is_contiguous(), "live probability layout")
            self.probabilities = _copy(prob)
            return prob"""
}

PROBABILITIES = """        if counts is None:
            prob = module.softmax_no_cast(logits, dim=-1)
        else:
            trial._equal(sample.logits, logits, "detached logits")
            prob = kernel.apply(raw, mask, bias)
        trial._equal(sample.probabilities, prob, "live probabilities")
        if counts is not None:
            counts["probabilities"] += 1
        output = torch.einsum("...qk, ...kc->...qc", prob, v)"""

DETACHED = """        del candidate, reference
        stats = kernel.validate(kernel.build())
        _require(all(v["local_bytes"] == 0 for v in stats.values()), "kernel spills")
        dispatch = []
        launch = kernel._launch

        def checked(which, *a, **kwargs):
            result = launch(which, *a, **kwargs)
            dispatch.append(which)
            return result

        with patch.object(kernel, "_launch", checked):
            direct = _replay(*args, policy, fused=True, counts=counts)
        # These are the actual strided and backward CUDA entry indices.
        _require(dispatch == [0, 2], "softmax dispatch")
        counts["strided"] += 1
        counts["forwards"] += 1
        counts["backwards"] += 1
        for name in FIELDS:
            trial._equal(live[name], direct[name], "softmax " + name)
        counts["outputs"] += 1
        counts["input_grads"] += 3
        counts["score_grads"] += 1
        counts["bias_grads"] += 1
"""

VALIDATE = """    counts = row["softmax"]
    _require(
        type(counts) is dict and counts == SOFTMAX
        and all(type(v) is int for v in counts.values()),
        "softmax coverage",
    )
    _require(
        all(r["enabled"] == 1 and r["dtype"] == 2
            for records in hooks.values() for r in records),
        "expected BF16 backward",
    )
    _require(row["eligible"] == _eligible(row) == 1, "parity decision")"""

CONTROL = {
    "from scripts.openbind.profiling import verify_bias_adds as trial": (
        "from scripts.openbind.profiling import bias_softmax as kernel\n"
        "from scripts.openbind.profiling import verify_bias_adds as trial\n\n"
        f'SOFTMAX = {COUNTS!r}\n_SOFTMAX = "{KERNEL[1]}"'
    ),
    rerun.ADDS_HELPERS["adds_verifier"][1]: CAPTURE_SHA,
    "        version=1,\n        crop=crop,": "        version=2,\n        crop=crop,",
    "            version=1,\n            crop=768,": (
        "            version=2,\n            crop=768,\n            softmax=counts,"
    ),
    '"comparisons", "eligible"}': '"comparisons", "eligible", "softmax"}',
    '    _require(row["eligible"] == _eligible(row), "parity decision")': VALIDATE,
    "policy, *, fused=False):": "policy, *, fused=False, counts=None):",
    """        output = torch.einsum(
            "...qk, ...kc->...qc", module.softmax_no_cast(logits, dim=-1), v
        )""": PROBABILITIES,
    "tracker, policy, totals):": "tracker, policy, totals, counts):",
    "        trial.adds.layout.same(before, trial.adds.layout.state(gpu))": (
        DETACHED
        + "        trial.adds.layout.same(before, trial.adds.layout.state(gpu))"
    ),
    "valid = 0": "counts = dict.fromkeys(SOFTMAX, 0)\n        valid = 0",
    "tracker, policies[pos], pairs\n": "tracker, policies[pos], pairs, counts\n",
    "    tracker = trial.install(model, crop, rank=rank, step=step)": (
        "    _require(\n"
        "        hashlib.sha256(Path(kernel.__file__).read_bytes())"
        ".hexdigest() == _SOFTMAX,\n"
        '        "softmax source",\n'
        "    )\n"
        "    tracker = trial.install(model, crop, rank=rank, step=step)"
    ),
}


def _stage(tools):
    originals = rerun.adds_helpers(True)
    rerun.adds_files(tools, control=True)
    for field, edits in (("adds_verifier", CAPTURE), ("adds_control", CONTROL)):
        name, digest = originals[field]
        _replace(tools / name, digest, edits)
    with (tools / KERNEL[0]).open("xb") as dst:
        dst.write((rerun.HERE / KERNEL[0]).read_bytes())
    require(
        all(rerun.sha(tools / name) == pin for name, pin in PINS.values()),
        "Unexpected detached softmax sources",
    )
    _replace(
        tools / "rerun.py",
        rerun.sha(rerun.HERE / "rerun.py"),
        {
            originals["adds_verifier"][1]: CAPTURE_SHA,
            originals["adds_control"][1]: CONTROL_SHA,
            "ADDS_HELPERS = {": f'ADDS_HELPERS = {{"softmax_kernel": {KERNEL!r}}} | {{',
            "    _validate_stack_probe(plan, loop=False, adds_check=True)": (
                '    if "adds_control_sha256" not in plan or '
                '"receiver_sha256" in plan:\n'
                '        raise ValueError("Expected an isolated softmax replay")\n'
                "    _validate_stack_probe(plan, loop=False, adds_check=True)"
            ),
        },
    )


def adapt(root, plan):
    """Adapt only a fresh five-update, eight-rank ordered-add control."""
    rerun.validate_adds(plan)
    require(
        plan.get("adds_control_sha256") == rerun.ADDS_CONTROL
        and "receiver_sha256" not in plan
        and not (root / "submission").exists()
        and plan["manifests"]["baseline/core"] == rerun.STACK_CONTROL_CORE
        and rerun.sha(root / "candidate.patch") == rerun.STACK_PLACEMENT_PATCH,
        "Expected a fresh ordered-add control",
    )
    graph_depth.sources(root, plan)
    for side in ("baseline", "candidate"):
        src = root / side / "src"
        manifest = root / side / "preflight/helpers"
        keys = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
        _stage(src / TOOLS)
        keys.add(f"{TOOLS}/{KERNEL[0]}")
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in keys})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    rerun.validate_adds(plan)
    plan.update({k + "_sha256": pin for k, (_, pin) in PINS.items()})
    graph_depth.sources(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
