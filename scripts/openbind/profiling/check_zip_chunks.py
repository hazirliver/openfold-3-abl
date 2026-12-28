"""CPU-only compressed request sweep on locally generated numeric NPZ objects.

Run python -B -m scripts.openbind.profiling.check_zip_chunks --measure.
Only the private ZipExtFile._read2 request size varies. Uncompressed readinto
calls retain the existing 1 MiB bound. No caller-supplied pickles are loaded.
"""

import argparse
import json
import statistics
import sys
import tempfile
import time
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path

from scripts.openbind.profiling.test_deflate_probe import (
    ARCHIVE_CAP,
    MIB,
    NATIVE_CAP,
    _bounded,
    _digest,
    _require,
)

CAPS_KIB = (0, 32, 64, 128, 256)  # 0 = current bounded reader
# The aggregate audit expanded 34.5x, with roughly 29x and 40x at the extremes.
CASES = ((1024, 19), (6144, 15), (6144, 12))


def fixture(path, rows, density):
    import numpy as np

    _require(0 < rows <= 6144 and 0 < density <= 100)
    rng = np.random.default_rng(42)
    shape = (rows, 768)
    values = rng.integers(0, 20, shape, dtype=np.int32)
    values[rng.integers(0, 100, shape, dtype=np.uint8) >= density] = 20
    flags = (rng.integers(0, 1000, shape, dtype=np.uint16) < 11).astype(np.int64)
    arrays = dict(payload=dict(values=values, flags=flags))
    np.savez_compressed(path, **arrays)
    return _digest(arrays)


class _Requests:
    """Wrap this one ZipExtFile, preserving stdlib decompression and CRC."""

    def __init__(self, archive, kib, audit):
        _require(kib in CAPS_KIB)
        self.archive = _bounded()(archive)
        self.limit = kib * 1024
        self.audit = audit
        self.opened = 0

    @contextmanager
    def open(self, name):
        self.opened += 1
        with self.archive.open(name) as member:
            stream = member._member
            read2 = stream._read2
            readinto = stream.readinto
            audit = self.audit
            limit = self.limit

            def limited(n):
                return read2(min(n, limit))

            def counted(n):
                tail = len(stream._decompressor.unconsumed_tail)
                data = limited(n) if limit else read2(n)
                audit["reads"] += bool(data)
                audit["compressed"] += len(data)
                audit["max_read"] = max(audit["max_read"], len(data))
                audit["max_tail"] = max(audit["max_tail"], tail)
                return data

            def bounded(target):
                _require(len(target) <= MIB)
                audit["max_readinto"] = max(audit["max_readinto"], len(target))
                return readinto(target)

            try:
                if audit is not None:
                    stream._read2 = counted
                    stream.readinto = bounded
                elif limit:
                    stream._read2 = limited
                yield member
                _require(
                    not member.read(1)
                    and stream._left == stream._compress_left == 0
                    and stream._decompressor.eof
                    and not stream._decompressor.unused_data
                    and not stream._decompressor.unconsumed_tail
                    and stream._running_crc == stream._expected_crc
                )
            finally:
                if audit is not None:
                    del stream.readinto
                if audit is not None or limit:
                    del stream._read2

    def __getattr__(self, name):
        return getattr(self.archive, name)


def parse(path, kib, audit=None):
    import numpy as np

    _require(0 < path.stat().st_size <= ARCHIVE_CAP)
    with np.load(path, allow_pickle=True) as archive:
        (info,) = archive.zip.infolist()
        _require(
            info.filename == "payload.npy"
            and info.compress_type == zipfile.ZIP_DEFLATED
            and info.flag_bits == 0
            and 0 < info.file_size <= NATIVE_CAP
            and 0 < info.compress_size <= NATIVE_CAP
        )
        archive.zip = _Requests(archive.zip, kib, audit)
        result = dict(payload=archive["payload"].item())
        _require(archive.zip.opened == 1)
        if audit is not None:
            _require(
                audit["compressed"] == info.compress_size
                and 0 < audit["max_readinto"] <= MIB
                and (not kib or audit["max_read"] <= kib * 1024)
            )
            audit["inflated"] = info.file_size
        return result


def verify(path, kib, expected):
    audit = dict(reads=0, compressed=0, max_read=0, max_tail=0, max_readinto=0)
    _require(_digest(parse(path, kib, audit)) == expected)
    return audit


def orders():
    # Balance position and forward/reverse ordering in ten paired rounds.
    for i in range(len(CAPS_KIB)):
        row = CAPS_KIB[i:] + CAPS_KIB[:i]
        yield row
        yield row[::-1]


def measure(path, rows, density):
    import numpy as np

    expected = fixture(path, rows, density)
    # Untimed passes verify actual I/O and warm the page cache for every arm.
    arms = {
        k: dict(**verify(path, k, expected), wall_ms=[], cpu_ms=[]) for k in CAPS_KIB
    }
    for order in orders():
        for k in order:
            cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            result = parse(path, k)
            wall_ms = (time.perf_counter_ns() - start) / 1e6
            cpu_ms = (time.process_time_ns() - cpu) / 1e6
            _require(_digest(result) == expected)
            del result
            arms[k]["wall_ms"].append(wall_ms)
            arms[k]["cpu_ms"].append(cpu_ms)
    for arm in arms.values():
        ratios = [
            ref / t for ref, t in zip(arms[0]["wall_ms"], arm["wall_ms"], strict=True)
        ]
        arm.update(
            median_ms=statistics.median(arm["wall_ms"]),
            median_cpu_ms=statistics.median(arm["cpu_ms"]),
            paired_speedup=statistics.median(ratios),
            wins=sum(r > 1 for r in ratios),
        )
    return dict(
        synthetic=True,
        python=sys.version.split()[0],
        numpy=np.__version__,
        zlib=zlib.ZLIB_RUNTIME_VERSION,
        sha256=expected,
        rows=rows,
        density_pct=density,
        expansion=arms[0]["inflated"] / arms[0]["compressed"],
        order_kib=list(orders()),
        arms_kib=arms,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true", required=True)
    parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for rows, density in CASES:
            record = measure(Path(tmp) / "fixture.npz", rows, density)
            print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
