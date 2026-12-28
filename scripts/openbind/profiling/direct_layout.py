"""Compare writing dQ, dK and dV directly in projection layout on 8138.

Use worker-N to rehearse, then --submit worker-N. The benchmark includes
the inverse view of each projection, and checks which reshapes alias. The
extension is private to this one exact, contiguous, full-width replay.
"""

import argparse
import inspect
import os
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import joint_counters, rerun
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.projection_store import (
    DIRECT_PIN,
    KEY,
    QUERY,
    as_logical,
    stores,
)
from scripts.openbind.profiling.stack_seed_stage import replace_once

MODES = dict(joint=-1, stream1024=1024, direct=-1, direct1024=1024)


def projections(grads, direct, check):
    q, k, v, bias = grads
    outputs = []
    for t in (q, k, v):
        view = t.transpose(-2, -3).reshape(1, 768, 768, 128)
        if check:
            require(t.shape == (1, 768, 4, 768, 32) and view.is_contiguous())
            require((t.data_ptr() == view.data_ptr()) == direct)
        outputs.append(view)
    return (*outputs, bias)


READ = """        original_backward = backward.turbopairformer_triangle_sr_backward
        direct = arm.startswith("direct")

        def logical(*args, **kwargs):
            grads = original_backward(*args, **kwargs)
            return as_logical(grads) if direct else grads

        with (
            patch.object(backward, "turbopairformer_triangle_sr_backward", logical),
"""
BUILD = """    packed = stores(src)
    require(hashlib.sha256(packed).hexdigest() == DIRECT_PIN)
    direct_kernel, dm = module(
        "backward", "joint", packed, sr.SOURCE, sr.ENTRY, "_direct")
"""


def render(folder):
    shell = joint_counters.render(folder, wave=True)
    dkv = (rerun.HERE / "tpf_dkv.py").read_text()
    dkv = replace_once(
        dkv,
        '        with (\n            patch.object(backward, "_EXTENSION", module),',
        READ + '            patch.object(backward, "_EXTENSION", module),',
    )
    call = "            grads = torch.autograd.grad(y, (q, k, v, bias), dy)"
    dkv = replace_once(
        dkv, call, call + "\n            grads = projections(grads, direct, verify)"
    )
    dkv += "\n" + inspect.getsource(as_logical) + "\n" + inspect.getsource(projections)
    compile(dkv, "tpf_dkv.py", "exec")
    (folder / "tpf_dkv.py").write_text(dkv)
    path = folder / "tpf_wave.py"
    module = path.read_text()
    for old, new in (
        (
            "MODES = dict(\n    joint=-1, serial=0, stream16=16, stream64=64, "
            "stream256=256, stream1024=1024\n)",
            f"MODES = {MODES!r}",
        ),
        (
            "def transform(source):",
            f"KEY = {KEY!r}\nQUERY = {QUERY!r}\nDIRECT_PIN = {DIRECT_PIN!r}\n"
            + inspect.getsource(stores)
            + "\n\ndef transform(source):",
        ),
        (
            "def module(direction, key, source, name, entry):",
            'def module(direction, key, source, name, entry, suffix=""):',
        ),
        ("folder = root / direction", "folder = root / (direction + suffix)"),
        (
            'direction + "_" + key, source, torch',
            'direction + "_" + key + suffix, source, torch',
        ),
        (
            "    original = attention._forward_extension()",
            BUILD + "    original = attention._forward_extension()",
        ),
        ("    def bind(arm, blocks):", "    def bind(arm, blocks, kernel):"),
        (
            "bind(k, v) for",
            'bind(k, v, direct_kernel if k.startswith("direct") else kernel) for',
        ),
        (
            "backward_machine=bm,",
            "backward_machine=bm, direct_machine=dm, direct_source=DIRECT_PIN,",
        ),
        (
            '    joint.verify_machine("backward", "joint", row["backward_machine"])',
            '    require(row["direct_source"] == DIRECT_PIN)\n'
            '    for k in ("backward_machine", "direct_machine"):\n'
            '        joint.verify_machine("backward", "joint", row[k])',
        ),
    ):
        module = replace_once(module, old, new)
    compile(module, path.name, "exec")
    path.write_text(module)
    shell = replace_once(
        shell,
        'cp "$OF3_COUNTER_OVERLAY/tpf_wave.py" "$tmp/$tools/"',
        'cp "$OF3_COUNTER_OVERLAY"/{tpf_wave,tpf_dkv}.py "$tmp/$tools/"',
    )
    return replace_once(shell, "of3-dq-wave", "of3-direct-qkv")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker")
    cli.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "bash",
                "-c",
                render(Path(tmp)),
                str(rerun.HERE / "hopper_probe.sh"),
                "submit" if args.submit else "dry",
                "tpf-joint",
                "8138",
                args.worker,
            ],
            env=dict(os.environ, OF3_COUNTER_OVERLAY=tmp),
            check=True,
        )


if __name__ == "__main__":
    main()
