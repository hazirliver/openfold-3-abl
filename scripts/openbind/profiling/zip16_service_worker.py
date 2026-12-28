"""Specialize a private lead_cpu_stage --overlap copy for Python ZIP service.

Foreground opens retain the bounded reader and fallback counters on both
arms. Only the overlap arm may serve an eligible prefix from memory. The
caller owns the paired counter checks and regeneration of the manifest.
"""

from hashlib import sha256
from pathlib import Path

STREAM, OVERLAP, COST = "zip_stream.py", "zip_overlap.py", "archive_cost.py"
PINS = {
    STREAM: "4cffab3229bbfe32b0fa3e718b0a1ec635f0ce221d8a5a962d3afebf4d7e7a50",
    OVERLAP: "d37dafde88730e2ad788a5974045c933b26e2604f9b56843135c85c0f8491673",
    # This staged layout validator distinguishes the private copy from source.
    COST: "e0c0286fc302744b0e90812ecdfa9ed2bf447a9a4efd7efefc614bf9d2023d63",
}
STAGED = {
    STREAM: "fe8519af9eb438804d2dcb7bf6f68e763a288aaa858c3bac928708c51ae99557",
    OVERLAP: "bdf1d685666e066dc4c05f7100356d4620129137d9ff0e526f53b794e2161fbe",
}


def _replace(text, old, new, *, until=None):
    """Replace one literal or pinned region up to a unique trailing anchor."""
    if text.count(old) != 1:
        raise ValueError("Unexpected ZIP replay source")
    left, right = text.split(old)
    if until is not None:
        if right.count(until) != 1:
            raise ValueError("Unexpected ZIP replay boundary")
        right = right[right.index(until) :]
    return left + new + right


def _stream(text):
    # Remove the loader and native decoder entirely. Keep local-header checks
    # on foreground misses even though eligibility never selects their codec.
    text = _replace(
        text,
        "Optional one-member staging for the CPU replay's bounded NPZ reader.",
        "Count bounded foreground ZIP opens, including speculative misses.",
    )
    text = _replace(text, "import ctypes as ct\n", "")
    text = _replace(text, "import cache, lru_cache", "import lru_cache")
    text = _replace(text, "@cache\ndef _library():", "", until="def _check(ok):")
    text = _replace(text, "def _decoder(", "def _eligible(")
    text = _replace(
        text,
        "    return _library() if cost._eligible(file, row) else None",
        "    return cost._eligible(file, row)\n\n\n",
        until="class _Buffer(",
    )
    return _replace(
        text,
        "                    lib = _decoder(source, member, info)",
        """                    _eligible(source, member, info)
                    kind = "fallback"
                    yield member
                    _finish(member, info)
""",
        until="                with lock:",
    )


def _overlap(text):
    text = _replace(
        text,
        "For a synchronous wide decoder control\n"
        "use `ctx.wrap(_BoundedArchive, wide=True)` so misses use that same decoder.",
        "Here wide=True\ncounts misses on the original bounded reader.",
    )
    text = _replace(
        text,
        "lib = zs._decoder(source, member, info)\n            if lib is None:",
        "if not zs._eligible(source, member, info):",
    )
    return _replace(
        text,
        "data = zs._inflate(lib, source[0], member._orig_compress_start, info)",
        """import numpy as np

            data = np.empty(info.file_size, dtype=np.uint8)
            with memoryview(data) as target:
                offset = 0
                while offset < len(target):
                    chunk = target[offset : offset + (1 << 20)]
                    n = member.readinto(chunk)
                    zs._check(type(n) is int and 0 < n <= len(chunk))
                    offset += n
            zs._finish(member, info)""",
    )


def adapt(root: Path):
    """Require untouched staged sources and verify both edits before writing."""
    sources = {}
    for name, digest in PINS.items():
        path = root / name
        if not path.is_file() or path.is_symlink() or path.stat().st_nlink != 1:
            raise ValueError("Expected private ZIP replay sources")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Unexpected ZIP replay source digest")
        sources[name] = raw.decode()
    edits = {STREAM: _stream(sources[STREAM]), OVERLAP: _overlap(sources[OVERLAP])}
    for name, text in edits.items():
        compile(text, name, "exec")
        if sha256(text.encode()).hexdigest() != STAGED[name]:
            raise ValueError("Unexpected bounded ZIP replay digest")
    for name, text in edits.items():
        (root / name).write_bytes(text.encode())
