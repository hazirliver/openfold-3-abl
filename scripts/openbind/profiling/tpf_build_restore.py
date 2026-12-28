"""Time one private attention build and five same-job restores on one H100.

OF3_TPF_RESTORE is an empty job directory under local TMPDIR. Only this
process's fresh build can seed a restore. Cold and rank process times include
interpreter entry and exit. Staging runs outside the rank and includes tool,
CUDA text and byte checks. All files disappear before the single JSON report.
"""

import contextlib
import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from scripts.openbind.profiling import tpf_joint_build as builder

PINS = {
    "forward": "303f7585d66b8cac37f076e978adc3dfec61c4ef3e61a7410e72063489075ff6",
    "backward": "9ddec9c1a5e04feaef85344060de03155969e632e0be06fdae561d405d25cfaa",
}
FILES = {k: name + builder.SUFFIX for k, name in builder.NAMES.items()}
FILES["manifest"] = "build.json"
REPEATS = 5
COLD, WARM, LIMIT = 720, 60, 1140


def _require(ok):
    if not ok:
        raise ValueError("Invalid private attention restore")


class _ChildFailure(Exception):
    """Only phase, numeric status and the last builder source line are public."""


def _unique(items):
    data = dict(items)
    _require(len(data) == len(items))
    return data


def _seconds(x, cap=LIMIT):
    _require(type(x) is float and math.isfinite(x) and 0 < x <= cap)
    return x


def _hashes(hashes):
    _require(
        type(hashes) is dict
        and hashes.keys() == FILES.keys()
        and all(
            type(x) is str and re.fullmatch("[0-9a-f]{64}", x) for x in hashes.values()
        )
        and len(set(hashes.values())) == len(FILES)
    )


def validate(data):
    """Check the public timing row using only the standard library."""
    _require(
        type(data) is dict
        and data.keys()
        == {
            "version",
            "crop",
            "text_sha256",
            "file_sha256",
            "file_bytes",
            "cold_build_s",
            "cold_verify_s",
            "restores",
        }
        and type(data["version"]) is type(data["crop"]) is int
        and (data["version"], data["crop"]) == (1, 768)
        and data["text_sha256"] == PINS
    )
    _hashes(data["file_sha256"])
    sizes, rows = data["file_bytes"], data["restores"]
    _require(
        type(sizes) is dict
        and sizes.keys() == FILES.keys()
        and all(type(x) is int and 0 < x <= 2**29 for x in sizes.values())
        and type(rows) is list
        and len(rows) == REPEATS
    )
    elapsed = _seconds(data["cold_build_s"], COLD) + _seconds(data["cold_verify_s"])
    for i, r in enumerate(rows, 1):
        _require(
            type(r) is dict
            and r.keys()
            == {
                "trial",
                "stage_s",
                "process_s",
                "init_s",
                "verify_s",
                "load_s",
                "file_sha256",
            }
            and type(r["trial"]) is int
            and r["trial"] == i
            and r["file_sha256"] == data["file_sha256"]
            and sum(_seconds(r[k]) for k in ("init_s", "verify_s", "load_s"))
            <= _seconds(r["process_s"], WARM)
        )
        elapsed += _seconds(r["stage_s"]) + r["process_s"]
    _require(elapsed <= LIMIT)
    return data


def _digest(files):
    return {k: hashlib.sha256(body).hexdigest() for k, body in files.items()}


def _snapshot(folder, expected):
    """Read only the builder's three private, single-link, read-only files."""
    builder._private(folder)
    _require({p.name for p in folder.iterdir()} == set(FILES.values()))
    blobs = {}
    for k, name in FILES.items():
        path = folder / name
        info = path.lstat()
        _require(
            stat.S_ISREG(info.st_mode)
            and info.st_nlink == 1
            and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o400
            and 0 < info.st_size <= 2**29
        )
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            _require(os.fstat(stream.fileno()) == info)
            blobs[k] = stream.read(info.st_size + 1)
            _require(len(blobs[k]) == info.st_size)
    hashes = _digest(blobs)
    if expected is not None:
        _require(hashes == expected)
    manifest = json.loads(blobs["manifest"], object_pairs_hook=_unique)
    _require(
        type(manifest) is dict
        and manifest.keys() == {"receipt", "binary_sha256"}
        and manifest["binary_sha256"] == {k: hashes[k] for k in PINS}
    )
    builder.validate(manifest["receipt"], PINS)
    return blobs


def _timeout(end, seconds):
    remaining = end - perf_counter()
    if remaining <= 0:
        raise TimeoutError("Attention restore deadline")
    return min(remaining, seconds)


def _inspect(folder, end):
    """Verify the active tools and both cubins without loading the libraries."""
    tool = builder.dkv.TOOL
    for key, path in (("nvcc", builder.sr.NVCC), ("cuobjdump", tool)):
        version = subprocess.check_output(
            [path, "--version"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=_timeout(end, 20),
        )
        _require(re.findall(r"\bV(\d+\.\d+\.\d+)\b", version) == [builder.TOOLS[key]])
    for k, pin in PINS.items():
        with tempfile.TemporaryDirectory(dir=folder.parent) as workspace:
            subprocess.run(
                [tool, "--extract-elf", "all", folder / FILES[k]],
                check=True,
                cwd=workspace,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=_timeout(end, 60),
            )
            (image,) = Path(workspace).glob("*.cubin")
            _require(builder.text_digest(image.read_bytes(), builder.SYMBOLS[k]) == pin)


def _stage(source, target, pinned, hashes, end):
    builder._private(target)
    _require(not any(target.iterdir()))
    fresh = _snapshot(source, hashes)
    _require(fresh == pinned)
    for k, blob in fresh.items():
        fd = os.open(target / FILES[k], os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o400)
        with os.fdopen(fd, "wb") as stream:
            stream.write(blob)
    _require(_snapshot(target, hashes) == pinned)
    _inspect(target, end)


def _worker():
    """Internal isolated subprocess. No file names come from the input pipe."""
    folder = builder._private(Path.cwd())
    _require(folder.parent.parent == _root())
    pins = json.load(sys.stdin, object_pairs_hook=_unique)
    start = perf_counter()
    import torch

    _require(torch.cuda.device_count() == 1)
    if pins is None:
        builder.build(folder=folder, expected=PINS)
        result = dict(file_sha256=_digest(_snapshot(folder, None)))
    else:
        _hashes(pins)
        _require(torch.__version__ == builder.joint.PROTOCOL["torch"])
        torch.cuda.set_device(0)
        _require(
            torch.cuda.get_device_name() == builder.joint.PROTOCOL["gpu"]
            and torch.cuda.get_device_capability() == (9, 0)
        )
        torch.empty(1, device="cuda")
        torch.cuda.synchronize()
        ready = perf_counter()
        _snapshot(folder, pins)
        verified = perf_counter()
        modules = builder.load(folder=folder, require_pinned=True)
        torch.cuda.synchronize()
        loaded = perf_counter()
        _require(tuple(m.__name__ for m in modules) == tuple(builder.NAMES.values()))
        result = dict(
            init_s=ready - start,
            verify_s=verified - ready,
            load_s=loaded - verified,
            file_sha256=pins,
        )
    print(json.dumps(result, allow_nan=False))


def _process(folder, pins, end):
    # Ignore the cwd, user site and PYTHONPATH when importing Python code.
    # Only the verified staged source tree and installed runtime are needed.
    src = Path(__file__).resolve().parents[3]
    code = (
        f"import sys; sys.path.insert(0,{str(src)!r}); "
        "from scripts.openbind.profiling.tpf_build_restore import _worker; _worker()"
    )
    start = perf_counter()
    with subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=folder,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as child:
        try:
            raw, errors = child.communicate(
                json.dumps(pins).encode(),
                timeout=_timeout(end, COLD if pins is None else WARM),
            )
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)
            raise
        if child.returncode:
            phase = "cold build" if pins is None else "verified load"
            lines = re.findall(
                rb"/(tpf_build_restore|tpf_joint_build|tpf_joint|tpf_tune_sr)"
                rb'\.py", line (\d{1,5})',
                errors,
            )
            last = " ".join(s.decode() for s in lines[-1]) if lines else "unknown"
            raise _ChildFailure(f"{phase} exit {child.returncode}, source {last}")
    return json.loads(raw, object_pairs_hook=_unique), perf_counter() - start


def _root():
    scratch = builder._private(os.environ["OF3_TPF_RESTORE"])
    base = Path(os.environ["TMPDIR"])
    _require(scratch.parent == base and base.is_relative_to("/tmp"))
    return scratch


def run():
    """Run in a fresh empty scratch directory. Accept no cache or file input."""
    root = _root()
    _require(not any(root.iterdir()))
    end = perf_counter() + LIMIT
    with tempfile.TemporaryDirectory(dir=root) as work:
        source = Path(work) / "cold"
        source.mkdir(mode=0o700)
        cold, build_s = _process(source, None, end)
        start = perf_counter()
        _require(type(cold) is dict and cold.keys() == {"file_sha256"})
        hashes = cold["file_sha256"]
        _hashes(hashes)
        pinned = _snapshot(source, hashes)
        _inspect(source, end)
        verify_s = perf_counter() - start
        rows = []
        for trial in range(1, REPEATS + 1):
            start = perf_counter()
            with tempfile.TemporaryDirectory(dir=work) as raw:
                target = Path(raw)
                _stage(source, target, pinned, hashes, end)
                stage_s = perf_counter() - start
                row, process_s = _process(target, hashes, end)
                _require(type(row) is dict and row.get("file_sha256") == hashes)
                rows.append(
                    dict(**row, trial=trial, stage_s=stage_s, process_s=process_s)
                )
    _require(not any(root.iterdir()))
    return validate(
        dict(
            version=1,
            crop=768,
            text_sha256=dict(PINS),
            file_sha256=hashes,
            file_bytes={k: len(b) for k, b in pinned.items()},
            cold_build_s=build_s,
            cold_verify_s=verify_s,
            restores=rows,
        )
    )


if __name__ == "__main__":
    try:
        _require(len(sys.argv) == 1)
        print(json.dumps(run(), allow_nan=False), flush=True)
    except _ChildFailure as exc:
        sys.exit(str(exc))
    except Exception as exc:
        sys.exit(f"Attention restore failed ({type(exc).__name__})")
