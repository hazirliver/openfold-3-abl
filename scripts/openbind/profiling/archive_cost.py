"""Observe the bounded loader during an independently audited CPU replay.

The worker opens, verifies and decodes members exactly as before. Additional
positional reads inspect only local ZIP headers. Read time includes readinto,
excludes open and seek, and is measured outside the bounded wrapper. Archive
caps apply separately to bytes on disk and summed inflated bytes.
Raw read counters time the underlying buffered file's read() during member
reads, including cache hits. They are nested in ZIP read time and exclude
seeks, header probes and opens. They do not measure physical device I/O.
DEFLATE input includes bytes re-presented from an unconsumed tail. Limiting
each file read alone need not bound that tail.
The optional other_reasons histogram counts the first failed layout check
per OTHER member. Only fixed categories leave the worker, never raw headers.
"""

import ctypes
import io
import json
import os
import stat
import struct
import zipfile
from collections import Counter
from functools import wraps
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

RANKS = range(8)
STEPS = range(221, 245)
MIB = 1 << 20
READ_LIMIT = 64 << 10
OUTPUT_LIMIT = 256 * MIB
COMPRESSED_LIMIT = 64 * MIB
ARCHIVE_LIMIT = 512 * MIB
CAPS = (64, 128, 256)
MAX_ENTRIES = 8
HEADER = struct.Struct("<4s5H3I2H")
PLAIN, ZIP64, DESCRIPTOR, OTHER = range(4)
LAYOUTS = ("plain", "zip64", "descriptor", "other")
CODECS = {0: "stored", 8: "deflated", 12: "bzip2", 14: "lzma", 93: "zstd"}
CLASSES = ("within_64", "extra_128", "extra_256", "format", "archive_cap", "member_cap")
COST = ("compressed_bytes", "inflated_bytes", "read_ns")
TOTALS = (
    *COST,
    "read_calls",
    "readinto_calls",
    "readinto_ns",
    "seek_ns",
    "open_ns",
    "read_cpu_ns",
    "raw_observed",
    "raw_calls",
    "raw_bytes",
    "raw_ns",
    "raw_cpu_ns",
    "raw_large_calls",
    "raw_large_bytes",
    "deflate_observed",
    "deflate_calls",
    "deflate_input_bytes",
    "tail_bytes",
    "tail_large_calls",
    "tail_excess_bytes",
)
FIELDS = (
    *TOTALS,
    "codec",
    "flags",
    "layout",
    "npy",
    "reason",
    "raw_max_bytes",
    "tail_max_bytes",
)
OTHER_REASONS = (
    "no_fileno",
    "fileno_error",
    "fstat_error",
    "member_not_seekable",
    "missing_data_offset",
    "missing_entry_end",
    "missing_both_offsets",
    "header_read_error",
    "short_header",
    "signature",
    "flags",
    "method",
    "crc",
    "data_offset",
    "member_past_entry_end",
    "entry_end_past_file",
    "extra_read_error",
    "short_extra",
    "extra_length",
    "extra_timestamp",
    "extra_unix",
    "extra_ntfs",
    "extra_unknown",
    "zip64_length",
    "zip64_plus_extra",
    "zip64_size_sentinels",
    "zip64_packed_size",
    "zip64_inflated_size",
    "packed_size",
    "inflated_size",
    "zip64_duplicate_sizes",
    "zip64_local_mismatch",
    "zip64_extra_mismatch",
)


def _require(ok):
    if not ok:
        raise ValueError("Invalid bounded archive observations")


def _library_available():
    try:
        lib = ctypes.CDLL("libdeflate.so.0")
        return int(
            all(
                hasattr(lib, "libdeflate_" + name)
                for name in (
                    "alloc_decompressor",
                    "free_decompressor",
                    "deflate_decompress_ex",
                    "crc32",
                )
            )
        )
    except OSError:
        return 0


def _other(reason):
    # Zero is reserved for a recognized layout, including data descriptors.
    return OTHER, OTHER_REASONS.index(reason) + 1


def _layout(fd, disk, member, info, fd_reason="no_fileno"):
    if info.flag_bits & 8:
        return DESCRIPTOR, 0
    if fd is None:
        return _other(fd_reason)
    offset = getattr(member, "_orig_compress_start", None)
    end = getattr(info, "_end_offset", None)
    if offset is None:
        if end is None:
            return _other("missing_both_offsets")
        if getattr(member, "_seekable", None) is False:
            return _other("member_not_seekable")
        return _other("missing_data_offset")
    if end is None:
        return _other("missing_entry_end")
    # ZipFile.open already checked the signature and the entry name.
    try:
        raw = os.pread(fd, HEADER.size, info.header_offset)
    except OSError:
        return _other("header_read_error")
    if len(raw) != HEADER.size:
        return _other("short_header")
    sig, _, flags, method, _, _, crc, packed, size, n, extra = HEADER.unpack(raw)
    if sig != b"PK\x03\x04":
        return _other("signature")
    if flags != info.flag_bits:
        return _other("flags")
    if method != info.compress_type:
        return _other("method")
    if crc != info.CRC:
        return _other("crc")
    if info.header_offset + HEADER.size + n + extra != offset:
        return _other("data_offset")
    if offset + info.compress_size > end:
        return _other("member_past_entry_end")
    if end > disk:
        return _other("entry_end_past_file")
    if extra:
        if extra < 4:
            return _other("short_extra")
        # A single ZIP64 extra field is 20 bytes. Bound the diagnostic read
        # even for unfamiliar layouts. Never follow offsets from extra fields.
        count = 20 if extra == 20 else 4
        try:
            data = os.pread(fd, count, offset - extra)
        except OSError:
            return _other("extra_read_error")
        if len(data) != count:
            return _other("short_extra")
        tag, length = struct.unpack_from("<HH", data)
        if tag != 1:
            if length + 4 > extra:
                return _other("extra_length")
            if tag == 0x5455:
                return _other("extra_timestamp")
            if tag in (0x5855, 0x7855, 0x7875):
                return _other("extra_unix")
            if tag == 0x000A:
                return _other("extra_ntfs")
            return _other("extra_unknown")
        if length != 16 or extra < 20:
            return _other("zip64_length")
        if extra > 20:
            return _other("zip64_plus_extra")
        expanded = struct.unpack_from("<QQ", data, 4)
        if (size, packed) != (0xFFFFFFFF, 0xFFFFFFFF):
            # Still ineligible. Distinguish redundant metadata from disagreement
            # without changing the production reader or the eligibility test.
            if (size, packed) != (info.file_size, info.compress_size):
                return _other("zip64_local_mismatch")
            if expanded != (size, packed):
                return _other("zip64_extra_mismatch")
            return _other("zip64_duplicate_sizes")
        size, packed = expanded
    if packed != info.compress_size:
        return _other("zip64_packed_size" if extra else "packed_size")
    if size != info.file_size:
        return _other("zip64_inflated_size" if extra else "inflated_size")
    return (ZIP64 if extra else PLAIN), 0


class _FileReads:
    """Delegate the per-member shared handle's file, never ZipFile.fp itself."""

    def __init__(self, source, row):
        self.source, self.row = source, row

    def __getattr__(self, name):
        return getattr(self.source, name)

    def read(self, *args, **kwargs):
        start = perf_counter_ns()
        cpu = thread_time_ns()
        result = self.source.read(*args, **kwargs)
        used = thread_time_ns() - cpu
        elapsed = perf_counter_ns() - start
        size = len(result)
        row = self.row
        row["raw_ns"] += elapsed
        row["raw_cpu_ns"] += used
        row["raw_calls"] += 1
        row["raw_bytes"] += size
        row["raw_max_bytes"] = max(row["raw_max_bytes"], size)
        if size > READ_LIMIT:
            row["raw_large_calls"] += 1
            row["raw_large_bytes"] += size
        return result


class _Deflate:
    """Measure byte lengths on the original zlib decoder without copying data."""

    def __init__(self, decoder, row):
        self.decoder, self.row = decoder, row

    def __getattr__(self, name):
        return getattr(self.decoder, name)

    def decompress(self, data, *args, **kwargs):
        result = self.decoder.decompress(data, *args, **kwargs)
        tail = len(self.decoder.unconsumed_tail)
        row = self.row
        row["deflate_calls"] += 1
        row["deflate_input_bytes"] += len(data)
        row["tail_bytes"] += tail
        row["tail_max_bytes"] = max(row["tail_max_bytes"], tail)
        if tail > READ_LIMIT:
            row["tail_large_calls"] += 1
            row["tail_excess_bytes"] += tail - READ_LIMIT
        return result


class _TimedMember:
    """Time the outer bounded stream once, including its nested decoder I/O."""

    def __init__(self, member, row):
        self.member = member
        self.row = row
        row["raw_max_bytes"] = row["tail_max_bytes"] = 0
        stream = getattr(member, "_member", None)
        self.stream = stream if isinstance(stream, zipfile.ZipExtFile) else None
        shared = getattr(self.stream, "_fileobj", None)
        self.shared = shared if hasattr(shared, "_file") else None
        row["raw_observed"] = int(self.shared is not None)
        row["deflate_observed"] = int(
            getattr(self.stream, "_compress_type", None) == zipfile.ZIP_DEFLATED
            and hasattr(getattr(self.stream, "_decompressor", None), "unconsumed_tail")
        )

    def __enter__(self):
        self.member.__enter__()
        return self

    def __exit__(self, *args):
        return self.member.__exit__(*args)

    def __getattr__(self, name):
        operation = getattr(self.member, name)
        if name not in {
            "read",
            "read1",
            "readinto",
            "readinto1",
            "readline",
            "readlines",
            "peek",
            "seek",
        }:
            return operation

        def measured(*args, **kwargs):
            if name == "seek":
                start = perf_counter_ns()
                result = operation(*args, **kwargs)
                self.row["seek_ns"] += perf_counter_ns() - start
                return result
            # Seek may recreate the decoder, so observe just this operation.
            # No class hooks, additional payload reads or changes to chunking.
            row = self.row
            if self.shared is not None:
                source = self.shared._file
            if row["deflate_observed"]:
                decoder = self.stream._decompressor
            try:
                if self.shared is not None:
                    self.shared._file = _FileReads(source, row)
                if row["deflate_observed"]:
                    self.stream._decompressor = _Deflate(decoder, row)
                start = perf_counter_ns()
                cpu = thread_time_ns()
                result = operation(*args, **kwargs)
                used = thread_time_ns() - cpu
                elapsed = perf_counter_ns() - start
            finally:
                if self.shared is not None:
                    self.shared._file = source
                if row["deflate_observed"]:
                    self.stream._decompressor = decoder
            row["read_cpu_ns"] += used
            row["read_calls"] += 1
            row["read_ns"] += elapsed
            if name in ("readinto", "readinto1"):
                row["readinto_calls"] += 1
                row["readinto_ns"] += elapsed
            return result

        return measured


def _distinct_arrays(names):
    """Require a 1:1 mapping between NPZ keys and raw ZIP entries."""
    keys = {name.removesuffix(".npy") for name in names}
    return (
        len(keys) == len(names)
        and all(name.endswith(".npy") for name in names)
        and not keys.intersection(names)
        and "" not in keys
    )


def _observe(base, files):
    class Observed(base):
        def __init__(self, archive):
            super().__init__(archive)
            self.fd = None
            regular = False
            disk = 0
            self.fd_reason = "no_fileno"
            try:
                fd = archive.fp.fileno()
            except (AttributeError, io.UnsupportedOperation):
                pass
            except OSError:
                self.fd_reason = "fileno_error"
            else:
                try:
                    attributes = os.fstat(fd)
                    disk = attributes.st_size
                    regular = stat.S_ISREG(attributes.st_mode)
                    self.fd = fd
                except OSError:
                    self.fd_reason = "fstat_error"
            members = archive.infolist()
            self.record = dict(
                disk=disk,
                source_ok=int(
                    regular and _distinct_arrays([m.filename for m in members])
                ),
                entries=len(members),
                inflated=sum(m.file_size for m in members),
                compressed=sum(m.compress_size for m in members),
                rows=[],
            )
            files.append(self.record)

        def open(self, name, *args, **kwargs):
            start = perf_counter_ns()
            member = super().open(name, *args, **kwargs)
            elapsed = perf_counter_ns() - start
            info = name if isinstance(name, zipfile.ZipInfo) else self.getinfo(name)
            layout, reason = _layout(
                self.fd, self.record["disk"], member, info, self.fd_reason
            )
            row = dict.fromkeys(TOTALS, 0)
            row.update(
                compressed_bytes=info.compress_size,
                inflated_bytes=info.file_size,
                open_ns=elapsed,
                codec=info.compress_type,
                flags=info.flag_bits,
                npy=int(info.filename.endswith(".npy")),
                layout=layout,
                reason=reason,
            )
            self.record["rows"].append(row)
            return _TimedMember(member, row)

    return Observed


def _totals(files):
    rows = [r for file in files for r in file["rows"]]
    return dict(
        files=len(files),
        members=len(rows),
        **{field: sum(r[field] for r in rows) for field in TOTALS},
    )


def _path(folder, rank, step):
    return folder / f"rank-{rank}-{step}.json"


def install(worker_id, *, original, folder, rank):
    """Seed the sole loader worker and observe draws 21–44 in this process."""
    _require(worker_id == 0 and type(rank) is int and rank in RANKS)
    original(worker_id)
    from openfold3.core.data.framework.single_datasets.base_of3 import BaseOF3Dataset

    msa = import_module("openfold3.core.data.io.sequence.msa")
    base = msa._BoundedArchive
    method = BaseOF3Dataset.create_msa_features
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    library = _library_available()
    step = 200

    @wraps(method)
    def observed(*args, **kwargs):
        nonlocal step
        step += 1
        if step not in STEPS:
            return method(*args, **kwargs)
        files = []
        with patch.object(msa, "_BoundedArchive", _observe(base, files)):
            start = perf_counter_ns()
            result = method(*args, **kwargs)
            elapsed = perf_counter_ns() - start
        receipt = dict(
            rank=rank,
            step=step,
            library=library,
            elapsed_ns=elapsed,
            files=files,
            totals=_totals(files),
        )
        with _path(folder, rank, step).open("x") as stream:
            json.dump(receipt, stream, separators=(",", ":"))
        if step == STEPS[-1]:
            BaseOF3Dataset.create_msa_features = method
        return result

    BaseOF3Dataset.create_msa_features = observed


def _bucket(file, row):
    if (
        row["codec"] != zipfile.ZIP_DEFLATED
        or row["flags"]
        or not row["npy"]
        or row["layout"] not in (PLAIN, ZIP64)
        or not row["compressed_bytes"]
        or not row["inflated_bytes"]
    ):
        return "format"
    return _capacity(file, row)


def _capacity(file, row):
    """Size-only upper bound even if the format is currently unsupported."""
    member = max(row["compressed_bytes"], row["inflated_bytes"])
    archive = max(file["disk"], file["inflated"])
    if (
        file["entries"] <= MAX_ENTRIES
        and file["disk"] > 0
        and all(r["compressed_bytes"] > 0 for r in file["rows"])
    ):
        for cap, name in zip(CAPS, CLASSES[:3], strict=True):
            if member <= cap * MIB and archive <= 2 * cap * MIB:
                return name
    return "member_cap" if member > CAPS[-1] * MIB else "archive_cap"


def _numeric(data, keys):
    _require(all(type(data[k]) is int and data[k] >= 0 for k in keys))


def _check_reads(row):
    _require(
        row["raw_observed"] <= 1
        and row["raw_ns"] <= row["read_ns"]
        and row["raw_cpu_ns"] <= row["read_cpu_ns"]
        and row["raw_large_calls"] <= row["raw_calls"]
        and row["raw_max_bytes"] <= row["raw_bytes"]
        and row["raw_large_bytes"] <= row["raw_bytes"]
        and (row["raw_max_bytes"] > READ_LIMIT) == bool(row["raw_large_calls"])
        and bool(row["raw_large_calls"]) == bool(row["raw_large_bytes"])
        and row["raw_large_bytes"] >= (READ_LIMIT + 1) * row["raw_large_calls"]
        and row["deflate_observed"] <= int(row["codec"] == zipfile.ZIP_DEFLATED)
        and row["tail_large_calls"] <= row["deflate_calls"]
        and row["tail_max_bytes"] <= row["tail_bytes"] <= row["deflate_input_bytes"]
        and (row["tail_max_bytes"] > READ_LIMIT) == bool(row["tail_large_calls"])
        and bool(row["tail_large_calls"]) == bool(row["tail_excess_bytes"])
        and row["tail_excess_bytes"] + READ_LIMIT * row["tail_large_calls"]
        <= row["tail_bytes"]
    )
    if not row["raw_observed"] or not row["raw_calls"]:
        _require(
            not any(
                v
                for k, v in row.items()
                if k.startswith("raw_") and k != "raw_observed"
            )
        )
    if not row["deflate_observed"] or not row["deflate_calls"]:
        _require(
            not any(
                v
                for k, v in row.items()
                if k.startswith(("tail_", "deflate_")) and k != "deflate_observed"
            )
        )


def _validate(item, rank, step):
    _require(set(item) == {"rank", "step", "library", "elapsed_ns", "files", "totals"})
    _numeric(item, ("rank", "step", "library", "elapsed_ns"))
    _require(
        item["rank"] == rank
        and item["step"] == step
        and item["library"] <= 1
        and item["elapsed_ns"] > 0
        and isinstance(item["files"], list)
    )
    for file in item["files"]:
        _require(
            set(file)
            == {"disk", "entries", "compressed", "inflated", "rows", "source_ok"}
        )
        _numeric(file, ("disk", "entries", "compressed", "inflated", "source_ok"))
        _require(file["source_ok"] <= 1)
        rows = file["rows"]
        _require(isinstance(rows, list) and len(rows) == file["entries"])
        for row in rows:
            _require(row.keys() == set(FIELDS))
            _numeric(row, FIELDS)
            _check_reads(row)
            _require(
                row["layout"] in range(len(LAYOUTS))
                and row["reason"] <= len(OTHER_REASONS)
                and (row["layout"] == OTHER) == bool(row["reason"])
                and (row["layout"] == DESCRIPTOR) == bool(row["flags"] & 8)
                and row["npy"] <= 1
                and max(row["codec"], row["flags"]) <= 65535
                and row["read_calls"] > 0
                and row["read_ns"] > 0
                and row["readinto_calls"] <= row["read_calls"]
                and row["readinto_ns"] <= row["read_ns"]
                and bool(row["readinto_calls"]) == bool(row["readinto_ns"])
            )
        _require(
            sum(r["compressed_bytes"] for r in rows) == file["compressed"]
            and sum(r["inflated_bytes"] for r in rows) == file["inflated"]
        )
    totals = _totals(item["files"])
    _require(totals == item["totals"])
    _numeric(item["totals"], totals)
    _require(
        totals["read_ns"] + totals["open_ns"] + totals["seek_ns"] <= item["elapsed_ns"]
    )


def _ratio(value, total):
    return round(value / total, 6) if total else None


def _stats(values):
    """Nearest-rank percentiles across members or complete archives."""
    ordered = sorted(values)
    if not ordered:
        return dict(p95=None, max=None)
    return dict(p95=ordered[(95 * len(ordered) - 1) // 100], max=ordered[-1])


def _sizes(pairs):
    return dict(
        compressed_bytes=_stats(c for c, _ in pairs),
        inflated_bytes=_stats(u for _, u in pairs),
        expansion=_stats(_ratio(u, c) for c, u in pairs if c),
    )


def _eligible(file, row):
    """Joint upper bound for a sequential decoder, including duplicate sizes."""
    return (
        file["source_ok"]
        and 0 < file["entries"] <= MAX_ENTRIES
        and 0 < file["disk"] <= ARCHIVE_LIMIT
        and file["inflated"] <= ARCHIVE_LIMIT
        and all(r["compressed_bytes"] > 0 for r in file["rows"])
        and 0 < row["compressed_bytes"] <= COMPRESSED_LIMIT
        and 0 < row["inflated_bytes"] <= OUTPUT_LIMIT
        and row["codec"] == zipfile.ZIP_DEFLATED
        and not row["flags"]
        and row["npy"]
        and (
            row["layout"] in (PLAIN, ZIP64)
            or (
                row["layout"] == OTHER
                and row["reason"] == OTHER_REASONS.index("zip64_duplicate_sizes") + 1
            )
        )
    )


def _budget(file, row):
    """Size-only bound on payloads. Preserve entry count and file guards."""
    if (
        file["entries"] > MAX_ENTRIES
        or not file["disk"]
        or not all(r["compressed_bytes"] for r in file["rows"])
    ):
        return "archive_other"
    for scope, inflated, compressed in (
        ("member", row["inflated_bytes"], row["compressed_bytes"]),
        ("archive", file["inflated"], file["compressed"]),
    ):
        if inflated > OUTPUT_LIMIT and compressed > COMPRESSED_LIMIT:
            return scope + "_both"
        if inflated > OUTPUT_LIMIT:
            return scope + "_inflated"
        if compressed > COMPRESSED_LIMIT:
            return scope + "_compressed"
    return "fits"


def _read_summary(totals, rows):
    read = totals["read_ns"]
    raw = totals["raw_ns"]
    cpu = totals["read_cpu_ns"]
    raw_cpu = totals["raw_cpu_ns"]
    complete = totals["raw_observed"] == totals["members"]

    # The members with large reads and large tails may overlap. Their full
    # read times are opportunity bounds, never additive or predicted savings.
    def affected(key):
        hits = [r for r in rows if r[key]]
        return dict(members=len(hits), read_ns=sum(r["read_ns"] for r in hits))

    return dict(
        zip_cpu_to_wall=_ratio(cpu, read),
        file_cpu_to_wall=_ratio(raw_cpu, raw),
        file_share_wall=_ratio(raw, read) if complete else None,
        file_share_cpu=_ratio(raw_cpu, cpu) if complete else None,
        limit_bytes=READ_LIMIT,
        raw_max_bytes_per_member=_stats(
            r["raw_max_bytes"] for r in rows if r["raw_observed"]
        ),
        tail_max_bytes_per_member=_stats(
            r["tail_max_bytes"] for r in rows if r["deflate_observed"]
        ),
        raw_over_limit=affected("raw_large_calls"),
        tail_over_limit=affected("tail_large_calls"),
        tail_share_input=_ratio(totals["tail_bytes"], totals["deflate_input_bytes"]),
    )


def summarize(folder):
    """Return numeric aggregates over exactly 192 draws, including empty ones."""
    folder = Path(folder)
    paths = {_path(folder, r, s): (r, s) for r in RANKS for s in STEPS}
    _require(set(folder.iterdir()) == paths.keys())
    totals = Counter()
    library = {}
    layouts, codecs = Counter(), Counter()
    reasons = Counter()
    classes = {key: Counter(dict.fromkeys(("members", *COST), 0)) for key in CLASSES}
    by_size = {key: group.copy() for key, group in classes.items()}
    rows, sizes = [], []
    budget = {}
    eligible = Counter(dict.fromkeys(("members", *COST), 0))
    ranked = [
        dict(
            rank=r,
            feature_ns=0,
            read_ns=0,
            raw_ns=0,
            member_fit_ns=0,
            archive_fit_ns=0,
            eligible_ns=0,
            large_read_ns=0,
            tail_excess_bytes=0,
        )
        for r in RANKS
    ]
    zero = multi = 0
    for path, (rank, step) in paths.items():
        _require(path.is_file() and not path.is_symlink())
        item = json.loads(path.read_bytes())
        _validate(item, rank, step)
        _require(library.setdefault(rank, item["library"]) == item["library"])
        totals.update(item["totals"])
        totals["feature_ns"] += item["elapsed_ns"]
        entry = ranked[rank]
        entry["feature_ns"] += item["elapsed_ns"]
        for key in ("read_ns", "raw_ns", "tail_excess_bytes"):
            entry[key] += item["totals"][key]
        zero += item["totals"]["members"] == 0
        multi += len(item["files"]) > 1
        for file in item["files"]:
            sizes.append((file["compressed"], file["inflated"]))
            for row in file["rows"]:
                rows.append(row)
                status = _budget(file, row)
                if status != "archive_other" and not status.startswith("member_"):
                    entry["member_fit_ns"] += row["read_ns"]
                if status == "fits":
                    entry["archive_fit_ns"] += row["read_ns"]
                if item["library"] and _eligible(file, row):
                    entry["eligible_ns"] += row["read_ns"]
                    eligible.update(members=1, **{k: row[k] for k in COST})
                if row["raw_large_calls"]:
                    entry["large_read_ns"] += row["read_ns"]
                layouts[LAYOUTS[row["layout"]]] += 1
                if row["reason"]:
                    reasons[OTHER_REASONS[row["reason"] - 1]] += 1
                codecs[CODECS.get(row["codec"], "other")] += 1
                for group in (
                    classes[_bucket(file, row)],
                    by_size[_capacity(file, row)],
                    budget.setdefault(status, Counter()),
                ):
                    group.update(members=1, **{k: row[k] for k in COST})
    _require(
        all(
            sum(group[k] for group in groups.values()) == totals[k]
            for groups in (classes, by_size, budget)
            for k in ("members", *COST)
        )
    )
    _require(sum(reasons.values()) == layouts["other"])
    cumulative = Counter()
    sized = Counter()
    size_only = []
    coverage = []
    for cap, name in zip(CAPS, CLASSES[:3], strict=True):
        cumulative.update(classes[name])
        coverage.append(dict(member_mib=cap, archive_mib=2 * cap, **cumulative))
        sized.update(by_size[name])
        _require(all(cumulative[k] <= sized[k] <= totals[k] for k in cumulative))
        size_only.append(dict(member_mib=cap, archive_mib=2 * cap, **sized))
    return dict(
        ranks=len(RANKS),
        first_update=STEPS[0],
        last_update=STEPS[-1],
        samples=len(paths),
        libdeflate_ranks=sum(library.values()),
        zero_member_samples=zero,
        multi_file_samples=multi,
        max_entries=MAX_ENTRIES,
        totals=dict(totals),
        layouts=dict(layouts),
        other_reasons=dict(reasons),
        compression=dict(codecs),
        classes=classes,
        coverage=coverage,
        size_only=size_only,
        size_only_excluded={k: by_size[k] for k in ("member_cap", "archive_cap")},
        sizes=dict(
            member=_sizes([(r["compressed_bytes"], r["inflated_bytes"]) for r in rows]),
            archive=_sizes(sizes),
            expansion=_ratio(totals["inflated_bytes"], totals["compressed_bytes"]),
        ),
        reads=_read_summary(totals, rows),
        size_budget=dict(
            sequential=dict(archive_mib=ARCHIVE_LIMIT // MIB, **eligible),
            inflated_mib=OUTPUT_LIMIT // MIB,
            compressed_mib=COMPRESSED_LIMIT // MIB,
            classes=budget,
            by_rank=ranked,
        ),
    )
