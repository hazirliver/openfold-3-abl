"""Private, five-update gate replay on the unchanged head-joint live path.

Adapt a fresh head-joint smoke after normal preparation. The private verifier
requires separate receipts. The ordinary head-joint reader rejects these plans.
"""

import json
import sys
from pathlib import Path

if not __package__:  # Direct invocation of rerun.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.openbind.profiling import graph_depth, rerun

require = graph_depth.require
TOOLS = "scripts/openbind/profiling"
GATE = {
    "output_gate": (
        "output_gate.py",
        "cb2d6011f7cbe9a49b033971fe5f88994d97f801b7ba38ea23688719ed23b06e",
    ),
    "output_gate_vjp": (
        "output_gate_vjp.py",
        "ee7b4a8eff6cf58e7318b538ff078694488b7ea48e37b2aedd5935a85d615285",
    ),
    "output_gate_leaf": (
        "output_gate_leaf.py",
        "9737f172707d2e238c1768f204bead67aa371de529f963f7cea8ec00b6910888",
    ),
}
PINS = GATE | {
    "head_joint": (
        "verify_head_joint.py",
        "18262a6578b8ee38687c21df179fdc5ae50671ec01f8407060b7921a194f0ced",
    ),
    "head_replay": (
        "head_joint_replay.py",
        "b779946baf19bca174419f0813b5485b7e73ef5195bd7355f32e8527c44a45ef",
    ),
}


# Check the native five-dimensional result before any reshape could hide a
# layout copy. Each direct replay uses all three autograd edges of the gate.
DIRECT = """    if direct:
        from scripts.openbind.profiling import output_gate_leaf

        _require(
            out.shape == (1, n, n, 4, 32)
            and out.is_contiguous()
            and out.storage_offset() == 0
            and out.requires_grad and x.requires_grad and wg.requires_grad,
            "gate source",
        )
        flat = out.reshape_as(x)
        _require(
            flat.data_ptr() == out.data_ptr() and flat.stride() == x.stride(),
            "gate view",
        )
        gate_counts["gate_dense"] += 1
        gated = output_gate_leaf.project(x, flat, wg, "m64n128k128")
        _require(
            gated.requires_grad and gated.shape == x.shape
            and gated.dtype == x.dtype and gated.device == x.device
            and gated.stride() == x.stride() and gated.storage_offset() == 0
            and gated.data_ptr() not in (x.data_ptr(), flat.data_ptr()),
            "gate output",
        )
        gate_counts["gate_calls"] += 1
        return _linear(gated, wo)
"""
REPLAY = {
    "direct, adapter):": "direct, adapter, gate_counts):",
    "    out = out.reshape(1, n, n, 4, 32)": (
        DIRECT + "    out = out.reshape(1, n, n, 4, 32)"
    ),
    "backward_amp, direct, n, adapter\n": (
        "backward_amp, direct, n, adapter, gate_counts\n"
    ),
    "reverse, direct, adapter)\n": "reverse, direct, adapter, gate_counts)\n",
    "backward_amp, direct):": "backward_amp, direct, gate_counts):",
    "        direct=direct,": (
        "        direct=direct,\n        gate_counts=gate_counts,"
    ),
}
VERIFY = {
    "        version=1,\n        crop=n,": (
        "        version=2,\n        crop=n,\n"
        "        gate_calls=SAMPLES,\n        gate_dense=SAMPLES,\n"
        "        gate_vjp=SAMPLES,"
    ),
    "                version=1,": "                version=2,",
    '                direct=arm == "direct",': (
        '                direct=arm == "direct",\n'
        "                gate_counts=self.stats,"
    ),
    # The weight leaf has no other route. Count a VJP only after validating
    # the observed output, mixed input gradient and every parameter gradient.
    "            del y, dx, grads, value": (
        '            if arm == "direct":\n'
        '                self.stats["gate_vjp"] += 1\n'
        "            del y, dx, grads, value"
    ),
}


def _replace(path, digest, edits):
    require(
        not path.is_symlink()
        and path.is_file()
        and path.stat().st_nlink == 1
        and rerun.sha(path) == digest,
        "Expected a private original replay source",
    )
    text = path.read_text()
    for before, after in edits.items():
        require(text.count(before) == 1, "Unexpected replay anchor")
        text = text.replace(before, after)
    compile(text, path.name, "exec")
    path.write_text(text)


def _stage(tools):
    rerun.head_files(tools, joint=True)
    for field, edits in (("head_replay", REPLAY), ("head_joint", VERIFY)):
        name, digest = rerun.HEAD_JOINT[field]
        _replace(tools / name, digest, edits)
    for name, _ in GATE.values():
        with (tools / name).open("xb") as dst:
            dst.write((rerun.HERE / name).read_bytes())
    require(
        all(rerun.sha(tools / name) == digest for name, digest in PINS.values()),
        "Changed gate or private replay",
    )
    # Existing trace_rank and suite use this exact same table to check the
    # plan, both helper directories and the imported module at each end.
    _replace(
        tools / "rerun.py",
        rerun.sha(rerun.HERE / "rerun.py"),
        {
            "HEAD_JOINT = {": f"HEAD_JOINT = {GATE!r} | {{",
            **{old: PINS[key][1] for key, (_, old) in rerun.HEAD_JOINT.items()},
            "    _validate_stack_probe(plan, loop=False, head_check=True)": (
                '    if "head_joint_sha256" not in plan or "receiver_sha256" in plan:\n'
                '        raise ValueError("Expected an isolated output gate replay")\n'
                "    _validate_stack_probe(plan, loop=False, head_check=True)"
            ),
        },
    )


def adapt(root, plan):
    """Only replace the detached replay and its checks in disposable sources."""
    rerun.validate_head(plan)
    require(
        "head_joint_sha256" in plan
        and "receiver_sha256" not in plan
        and not (root / "submission").exists()
        and plan["manifests"]["baseline/core"] == rerun.STACK_CONTROL_CORE
        and rerun.sha(root / "candidate.patch") == rerun.STACK_PLACEMENT_PATCH,
        "Expected a fresh head-joint smoke",
    )
    graph_depth.sources(root, plan)
    for side in ("baseline", "candidate"):
        base = root / side
        src = base / "src"
        manifest = base / "preflight/helpers"
        keys = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
        _stage(src / TOOLS)
        keys.update(f"{TOOLS}/{name}" for name, _ in GATE.values())
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in keys})
        plan["manifests"][side + "/helpers"] = rerun.sha(manifest)
    rerun.validate_head(plan)
    plan.update({k + "_sha256": pin for k, (_, pin) in PINS.items()})
    graph_depth.sources(root, plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan
