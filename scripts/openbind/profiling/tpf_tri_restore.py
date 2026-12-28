"""Adapt only private copies of the 9727 restore workers for multiplication."""

import hashlib
import inspect
import json
from pathlib import Path

from scripts.openbind.profiling import rerun, tpf_tri_build, tpf_tri_prefix
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

COLD = "4dbd3a81e411be43ec7b9a50b3e2117fac2e015e14d54bcf2048c8828912463c"
PARALLEL = "175eb84c05649a56540950ecfae68b9e36b2f9c6f72b30270be86be3302e0516"
BUILDER = "629d194af7b0a57fc1856f13610f97b3c247fa8a94a4147a6d7c8dc5bfe768c2"
LOAD = (
    "builder.load(folder=folder, require_pinned=True)",
    "builder.load(folder=folder, expected=PINS, require_pinned=True)",
    1,
)


def _handshake(tags, expected, loading):
    """Report counts and fixed failure codes only. Never log GPU identities."""
    import re

    valid = [t for t in tags if re.fullmatch(rb"[0-9a-f]{64}", t)]
    empty = tags.count(b"")
    invalid = len(tags) - len(valid) - empty
    duplicates = len(valid) - len(set(valid))
    changed = (
        0
        if expected is None
        else sum(a != b for a, b in zip(tags, expected, strict=True))
    )
    if len(tags) == 8 and not (empty or invalid or duplicates or changed):
        return
    reason = next(
        (t.decode() for t in tags if re.fullmatch(rb"E[0-4]-[0-9]{1,4}", t)),
        "unknown",
    )
    phase = "preflight" if expected is None else ("load" if loading else "init")
    raise SystemExit(
        f"Handshake {phase} empty={empty} invalid={invalid} "
        f"duplicate={duplicates} changed={changed} code={reason}"
    )


def adapt(folder, pins):
    """Bind a disposable worker pair to the caller's calibrated 9711 pins."""
    folder = Path(folder)
    cold, parallel = folder / "tpf_build_restore.py", folder / "tpf_parallel_restore.py"
    for path, digest in (
        (cold, COLD),
        (parallel, PARALLEL),
        (folder / "tpf_tri_build.py", BUILDER),
    ):
        require(
            path.resolve(strict=True) == path
            and not path.is_relative_to(rerun.HERE)
            and path.is_file()
            and path.stat().st_nlink == 1
            and rerun.sha(path) == digest
        )
    tpf_tri_build._hashes(pins)
    proof = (
        rerun.ROOT / "docs/research/profiling/hopper-20261225/tpf-tri-build-768.json"
    )
    raw = proof.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == tpf_tri_prefix.PROOF)
    require(pins == json.loads(raw, object_pairs_hook=unique)["text_sha256"])

    text = cold.read_text()
    old = text[text.index("PINS = ") : text.index("\nFILES = ")]
    replace(
        cold,
        COLD,
        [
            (old, "PINS = " + json.dumps(pins, sort_keys=True, indent=4), 1),
            ("attention", "multiplication", 2),
            ("Attention", "Multiplication", 2),
            ("tpf_joint_build as builder", "tpf_tri_build as builder", 1),
            ("tpf_joint_build|tpf_joint", "tpf_tri_build|tpf_trimul_joint", 1),
            ("builder.dkv.TOOL", "builder.out.TOOL", 1),
            (
                '(image,) = Path(workspace).glob("*.cubin")',
                """(image,) = Path(workspace).iterdir()
            _require(image.is_file() and not image.is_symlink()
                     and image.name.endswith(".sm_90a.cubin"))""",
                1,
            ),
            (
                "builder.text_digest(image.read_bytes(), builder.SYMBOLS[k])",
                "builder.binary_text(image.read_bytes(), builder.VARIANTS[k].KERNEL)",
                1,
            ),
            LOAD,
        ],
    )
    # Check device initialization before spending time on a fresh compilation.
    # Preserve the original time limits and comparison order. Never send
    # exception text, UUIDs or worker stderr to the public failure channel.
    text = parallel.read_text()
    guard = text[
        text.index("            require(\n                len(set(tags))") : text.index(
            "            request = json.dumps(hashes)"
        )
    ]
    replace(
        parallel,
        PARALLEL,
        [
            (COLD, rerun.sha(cold), 1),
            (
                "def _worker():",
                inspect.getsource(_handshake)
                + """

def _worker():
    try:
        _session()
    except Exception as exc:
        tb, line = exc.__traceback__, 0
        while tb:
            if tb.tb_frame.f_code.co_name == "_session":
                line = tb.tb_lineno
            tb = tb.tb_next
        reason = {ValueError: 1, RuntimeError: 2, OSError: 3, ImportError: 4}
        os.write(1, f"E{reason.get(type(exc), 0)}-{line}".encode())
        raise SystemExit(1) from None


def _session():""",
                1,
            ),
            (guard, "            _handshake(tags, expected, hashes is not None)\n", 1),
            (
                "        source.mkdir(mode=0o700)",
                """        target.mkdir(mode=0o700)
        _, expected = _wave(target, devices, None, None, end)
        target.rmdir()
        source.mkdir(mode=0o700)""",
                1,
            ),
            ("        expected = None\n", "", 1),
            (
                "torch.cuda.set_device(0)",
                "torch.cuda.set_device(0)\n    cold.builder._device(torch)",
                1,
            ),
            LOAD,
        ],
    )
    return folder
