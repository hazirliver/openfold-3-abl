"""Build both pinned CUDA pairs in a single private benchmark allocation.

The prebuild runs the two frozen compilers sequentially on device zero.
Each rank checks both manifests against the staged instruction hashes
before using either pair. Only sanitized build receipts leave scratch.
"""

import json
import os
import stat
import tempfile
from functools import lru_cache
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_joint_build as attention
from scripts.openbind.profiling import tpf_tri_build as triangle
from scripts.openbind.profiling.hopper_checks import require, unique

BUILDERS = dict(attention=attention, multiplication=triangle)


def _pins(expected):
    require(
        type(expected) is dict
        and expected.keys() == {"forward", "backward", "input", "output"}
    )
    pins = {}
    for name, builder in BUILDERS.items():
        pins[name] = {key: expected[key] for key in builder.KEYS}
        builder._hashes(pins[name])
    require(len(set(expected.values())) == 4)
    return pins


def validate(row, expected):
    """Check both complete public receipts, always requiring external pins."""
    pins = _pins(expected)
    require(type(row) is dict and row.keys() == BUILDERS.keys())
    for name, builder in BUILDERS.items():
        require(type(row[name]) is dict)
        try:
            builder.validate(row[name], pins[name])
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid paired CUDA receipt") from exc
    return row


def _root():
    return attention._private(os.environ.get("OF3_TPF_JOINT", ""))


def _verify(root, expected):
    """Bind both pairs to the actual read-only files before the first import."""
    require({p.name for p in root.iterdir()} == BUILDERS.keys())
    rows = {}
    for name, builder in BUILDERS.items():
        folder = builder._private(root / name)
        files = {k: folder / (v + builder.SUFFIX) for k, v in builder.NAMES.items()}
        manifest = folder / "build.json"
        require(set(folder.iterdir()) == {manifest, *files.values()})
        for path in (manifest, *files.values()):
            info = path.lstat()
            require(
                stat.S_ISREG(info.st_mode)
                and info.st_nlink == 1
                and info.st_uid == os.getuid()
                and stat.S_IMODE(info.st_mode) == 0o400
                and 0 < info.st_size <= (65536 if path == manifest else 2**29)
            )
        data = json.loads(manifest.read_bytes(), object_pairs_hook=unique)
        require(type(data) is dict and data.keys() == {"receipt", "binary_sha256"})
        builder._hashes(data["binary_sha256"])
        require(
            data["binary_sha256"] == {k: builder.sr.digest(p) for k, p in files.items()}
        )
        rows[name] = data["receipt"]
    return validate(rows, expected)


def build(*, expected):
    """Publish only after both builds and their manifests agree."""
    pins = _pins(expected)
    root = _root()
    require(not any(root.iterdir()))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        rows = {}
        for name, builder in BUILDERS.items():
            folder = work / name
            folder.mkdir(mode=0o700)
            rows[name] = builder.build(folder=folder, expected=pins[name])
            builder.validate(rows[name], pins[name])
        require(_verify(work, expected) == rows)
        for name in BUILDERS:
            (work / name).rename(root / name)
    require(_verify(root, expected) == rows)
    return rows


def load():
    """Load attention once through the existing attention route's rank cache."""
    root = _root()
    _verify(root, rerun.TPF_JOINT_TEXT)
    return attention.load(folder=root / "attention")


@lru_cache(maxsize=1)
def _multiplication(root, pins):
    expected = dict(pins)
    _verify(root, expected)
    return triangle.load(
        folder=root / "multiplication", expected=_pins(expected)["multiplication"]
    )


def multiplication():
    """Reuse one projection import per process, scratch directory and pin set."""
    expected = rerun.TPF_JOINT_TEXT
    _pins(expected)
    return _multiplication(_root(), tuple(sorted(expected.items())))
