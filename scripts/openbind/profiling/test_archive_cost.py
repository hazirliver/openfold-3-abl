"""CPU-only tests with synthetic bytes and the exact bounded reader wrappers."""

import ast
import importlib.util
import io
import json
import pickle
import random
import struct
import sys
import tempfile
import unittest
import zipfile
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import archive_cost as ac
from scripts.openbind.profiling.test_msa_readinto import patched

DATASET = "openfold3.core.data.framework.single_datasets.base_of3"
READER = "openfold3.core.data.io.sequence.msa"
PRIVATE = "private-synthetic-contents"


def _reader():
    module = ModuleType(READER)
    nodes = [
        n
        for n in ast.parse(patched()).body
        if (
            isinstance(n, ast.ClassDef)
            and n.name in {"_BoundedArchive", "_BoundedMember"}
        )
        or (
            isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "_MSA_READ_CHUNK"
        )
    ]
    exec(compile(ast.Module(nodes, type_ignores=[]), "<bounded>", "exec"), vars(module))
    return module


def _seed(worker_id, seen):
    seen.append(worker_id)


class ArchiveCostTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.msa = _reader()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "observations"
        self.path = self.root / f"{PRIVATE}.npz"
        with zipfile.ZipFile(
            self.path, mode="w", compression=zipfile.ZIP_DEFLATED
        ) as z:
            z.writestr("plain.npy", PRIVATE)
            with z.open("zip64.npy", mode="w", force_zip64=True) as f:
                f.write(PRIVATE.encode())
            z.writestr("stored.npy", PRIVATE, compress_type=zipfile.ZIP_STORED)

    def _run(self):
        msa = self.msa
        base = msa._BoundedArchive
        for rank in ac.RANKS:

            class Synthetic:
                def create_msa_features(self, paths):
                    values = []
                    for path in paths:
                        with zipfile.ZipFile(path) as z:
                            archive = msa._BoundedArchive(z)
                            for info in z.infolist():
                                with archive.open(info.filename) as stream:
                                    values.append(stream.read(3))
                                    stream.seek(0)
                                    target = bytearray(info.file_size)
                                    stream.readinto(target)
                                    values.append(bytes(target))
                    return values

            target = ModuleType(DATASET)
            target.BaseOF3Dataset = Synthetic
            method = Synthetic.create_msa_features
            init = partial(
                ac.install,
                original=partial(_seed, seen=[]),
                rank=rank,
                folder=self.folder,
            )
            init = pickle.loads(pickle.dumps(init))
            with patch.dict(sys.modules, {READER: msa, DATASET: target}):
                init(0)
            self.assertEqual(init.keywords["original"].keywords["seen"], [0])
            for step in range(201, 247):
                paths = [self.path] * (0 if step == 221 else 2 if step == 222 else 1)
                self.assertEqual(
                    Synthetic().create_msa_features(paths),
                    [PRIVATE.encode()[:3], PRIVATE.encode()] * 3 * len(paths),
                )
                self.assertIs(msa._BoundedArchive, base)
                if step >= 244:
                    self.assertIs(Synthetic.create_msa_features, method)

    def test_full_grid(self):
        self._run()
        report = ac.summarize(self.folder)
        self.assertEqual(report["samples"], 192)
        self.assertEqual(report["zero_member_samples"], 8)
        self.assertEqual(report["multi_file_samples"], 8)
        self.assertEqual(report["layouts"], {"plain": 384, "zip64": 192})
        self.assertEqual(report["other_reasons"], {})
        self.assertEqual(report["compression"], {"deflated": 384, "stored": 192})
        totals = report["totals"]
        self.assertEqual(totals["files"], 192)
        self.assertEqual(totals["members"], 576)
        self.assertEqual(totals["inflated_bytes"], 576 * len(PRIVATE))
        self.assertEqual(totals["read_calls"], 1152)
        self.assertEqual(totals["readinto_calls"], 576)
        self.assertGreater(totals["read_ns"], totals["readinto_ns"])
        self.assertEqual(totals["raw_observed"], 576)
        self.assertEqual(totals["deflate_observed"], 384)
        self.assertGreater(totals["read_cpu_ns"], totals["raw_cpu_ns"])
        self.assertGreater(totals["raw_cpu_ns"], 0)
        self.assertEqual(totals["raw_bytes"], totals["compressed_bytes"])
        self.assertEqual(totals["tail_bytes"], 0)
        self.assertEqual(report["reads"]["limit_bytes"], 65536)
        self.assertEqual(report["reads"]["raw_over_limit"]["members"], 0)
        for key in ("file_share_wall", "file_share_cpu"):
            self.assertTrue(0 < report["reads"][key] <= 1)
        self.assertEqual(
            report["sizes"]["member"]["inflated_bytes"]["p95"], len(PRIVATE)
        )
        self.assertEqual(
            report["sizes"]["archive"]["inflated_bytes"]["max"], 3 * len(PRIVATE)
        )
        self.assertEqual(report["size_budget"]["classes"]["fits"]["members"], 576)
        ranks = report["size_budget"]["by_rank"]
        sequential = report["size_budget"]["sequential"]
        self.assertEqual(sequential["members"], 48 * report["libdeflate_ranks"])
        self.assertEqual(sum(r["eligible_ns"] for r in ranks), sequential["read_ns"])
        self.assertEqual([r["rank"] for r in ranks], list(range(8)))
        self.assertEqual(sum(r["member_fit_ns"] for r in ranks), totals["read_ns"])
        self.assertEqual(sum(r["archive_fit_ns"] for r in ranks), totals["read_ns"])
        for key in ("read_ns", "feature_ns", "raw_ns", "tail_excess_bytes"):
            self.assertEqual(sum(r[key] for r in ranks), totals[key])
        # Every member fits but each three-member archive exceeds the budget.
        with patch.object(ac, "OUTPUT_LIMIT", len(PRIVATE)):
            budget = ac.summarize(self.folder)["size_budget"]
            self.assertEqual(budget["classes"]["archive_inflated"]["members"], 576)
            for entry in budget["by_rank"]:
                self.assertEqual(entry["archive_fit_ns"], 0)
                self.assertEqual(entry["member_fit_ns"], entry["read_ns"])
        self.assertEqual(report["classes"]["format"]["members"], 192)
        for group in report["size_only"]:
            self.assertEqual(group["members"], 576)
            self.assertEqual(group["read_ns"], totals["read_ns"])
        for group in report["coverage"]:
            self.assertEqual(group["members"], 384)
            self.assertEqual(group["inflated_bytes"], len(PRIVATE) * 384)
            self.assertEqual(
                group["read_ns"], report["classes"]["within_64"]["read_ns"]
            )
        raw = json.dumps(report) + "".join(p.read_text() for p in self.folder.iterdir())
        for token in (PRIVATE, ".npz", ".npy", str(self.root)):
            self.assertNotIn(token, raw)

    def test_invalid_grid_and_counters(self):
        self._run()
        path = ac._path(self.folder, 0, 223)
        saved = path.read_bytes()
        extra = self.folder / "extra"
        extra.touch()
        with self.assertRaises(ValueError):
            ac.summarize(self.folder)
        extra.unlink()
        for mutate in (
            lambda d: d.update(rank=1),
            lambda d: d.update(step=222),
            lambda d: d["totals"].update(members=4),
            lambda d: d["files"][0].update(inflated=1),
            lambda d: d["files"][0]["rows"].pop(),
            lambda d: d["files"][0]["rows"][0].update(readinto_ns=10**12),
            lambda d: d["files"][0]["rows"][0].update(raw_ns=10**12),
            lambda d: d["files"][0]["rows"][0].update(raw_cpu_ns=10**12),
            lambda d: d["files"][0]["rows"][0].update(raw_observed=0),
            lambda d: d["files"][0]["rows"][0].update(tail_large_calls=1),
            lambda d: d["files"][0]["rows"][0].update(raw_max_bytes=10**12),
            lambda d: d["files"][0]["rows"][0].update(flags=True),
            lambda d: d["files"][0]["rows"][0].update(flags=8),
            lambda d: d["files"][0]["rows"][0].update(reason=True),
            lambda d: d["files"][0]["rows"][0].update(reason=1),
            lambda d: d["files"][0]["rows"][0].update(layout=ac.OTHER),
            lambda d: d["files"][0]["rows"][0].update(
                layout=ac.OTHER, reason=len(ac.OTHER_REASONS) + 1
            ),
            lambda d: d["files"][0]["rows"][0].pop("reason"),
            lambda d: d["files"][0]["rows"][0].update(name=PRIVATE),
        ):
            item = json.loads(saved)
            mutate(item)
            path.write_text(json.dumps(item))
            with self.assertRaises(ValueError):
                ac.summarize(self.folder)
        path.unlink()
        with self.assertRaises(ValueError):
            ac.summarize(self.folder)

    def test_other_grid_and_header_only_reads(self):
        # A valid but unfamiliar extra field, followed by one known ZIP64
        # member. The diagnostic must not read the unknown field's contents.
        info = zipfile.ZipInfo("extra.npy")
        info.extra = struct.pack("<HH", 0x5455, 5) + bytes(5)
        with zipfile.ZipFile(self.path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr(info, PRIVATE, compress_type=zipfile.ZIP_DEFLATED)
            with z.open("zip64.npy", "w", force_zip64=True) as stream:
                stream.write(PRIVATE.encode())
            z.writestr("plain.npy", PRIVATE)
        with patch.object(ac.os, "pread", wraps=ac.os.pread) as reads:
            self._run()
        self.assertEqual(
            [call.args[1] for call in reads.call_args_list],
            [ac.HEADER.size, 4, ac.HEADER.size, 20, ac.HEADER.size] * 192,
        )
        result = ac.summarize(self.folder)
        self.assertEqual(result["other_reasons"], {"extra_timestamp": 192})
        self.assertEqual(result["layouts"], {"plain": 192, "zip64": 192, "other": 192})
        self.assertEqual(result["classes"]["format"]["members"], 192)
        self.assertEqual(result["coverage"][0]["members"], 384)
        self.assertNotIn(PRIVATE, json.dumps(result))

    def test_missing_fd_and_failed_stat(self):
        class MissingFile(io.BytesIO):
            def fileno(self):
                raise OSError(PRIVATE)

        for source, reason in (
            (io.BytesIO(self.path.read_bytes()), "no_fileno"),
            (MissingFile(self.path.read_bytes()), "fileno_error"),
            (self.path, "fstat_error"),
        ):
            files = []
            with (
                zipfile.ZipFile(source) as z,
                patch.object(ac.os, "fstat", side_effect=OSError(PRIVATE)),
            ):
                archive = ac._observe(self.msa._BoundedArchive, files)(z)
                with archive.open("plain.npy") as stream:
                    self.assertEqual(stream.read(), PRIVATE.encode())
            row = files[0]["rows"][0]
            self.assertEqual((row["layout"], row["reason"]), ac._other(reason))
            self.assertNotIn(PRIVATE, json.dumps(files))

    def test_layout_failure_categories(self):
        def classify(
            *, extra=b"", offset=None, end=100, header=None, fd=1, reads=None, **fields
        ):
            args = dict(
                sig=b"PK\x03\x04",
                version=20,
                flags=0,
                method=8,
                time=0,
                date=0,
                crc=1,
                packed=9,
                size=10,
                n=0,
                extra=len(extra),
            )
            args.update(fields)
            if header is None:
                header = ac.HEADER.pack(*args.values())

            def pread(fd, count, start):
                if reads and start in reads:
                    raise OSError(PRIVATE)
                return (header + extra)[start : start + count]

            info = SimpleNamespace(
                header_offset=0,
                flag_bits=0,
                compress_type=8,
                CRC=1,
                compress_size=9,
                file_size=10,
                _end_offset=end,
            )
            member = SimpleNamespace(
                _orig_compress_start=ac.HEADER.size + len(extra)
                if offset is None
                else offset,
            )
            with patch.object(ac.os, "pread", side_effect=pread):
                return ac._layout(fd, 100, member, info)

        base = SimpleNamespace(flag_bits=0)
        self.assertEqual(
            ac._layout(0, 0, object(), base), ac._other("missing_both_offsets")
        )
        base._end_offset = 50
        self.assertEqual(
            ac._layout(0, 0, object(), base), ac._other("missing_data_offset")
        )
        self.assertEqual(
            ac._layout(0, 0, SimpleNamespace(_seekable=False), base),
            ac._other("member_not_seekable"),
        )
        base.flag_bits = 8
        self.assertEqual(ac._layout(None, 0, object(), base), (ac.DESCRIPTOR, 0))

        def zip64(size=10, packed=9):
            return struct.pack("<HHQQ", 1, 16, size, packed)

        sentinel = dict(packed=0xFFFFFFFF, size=0xFFFFFFFF)
        for reason, kwargs in (
            ("no_fileno", dict(fd=None)),
            ("missing_entry_end", dict(end=None)),
            ("header_read_error", dict(reads=[0])),
            ("extra_read_error", dict(extra=bytes(4), reads=[ac.HEADER.size])),
            ("short_header", dict(header=b"!")),
            ("signature", dict(sig=b"xxxx")),
            ("flags", dict(flags=1)),
            ("method", dict(method=0)),
            ("crc", dict(crc=9)),
            ("data_offset", dict(offset=40)),
            ("member_past_entry_end", dict(end=31)),
            ("entry_end_past_file", dict(end=101)),
            ("short_extra", dict(extra=b"abc")),
            ("extra_length", dict(extra=struct.pack("<HH", 2, 1))),
            ("extra_unix", dict(extra=struct.pack("<HH", 0x7875, 0))),
            ("extra_ntfs", dict(extra=struct.pack("<HH", 10, 0))),
            ("extra_unknown", dict(extra=struct.pack("<HH", 2, 0))),
            ("zip64_length", dict(extra=struct.pack("<HH", 1, 0))),
            ("zip64_plus_extra", dict(extra=zip64() + bytes(4))),
            ("zip64_duplicate_sizes", dict(extra=zip64())),
            ("zip64_local_mismatch", dict(extra=zip64(), packed=0xFFFFFFFF)),
            ("zip64_extra_mismatch", dict(extra=zip64(size=2))),
            ("zip64_packed_size", dict(extra=zip64(packed=2), **sentinel)),
            ("zip64_inflated_size", dict(extra=zip64(size=2), **sentinel)),
            ("packed_size", dict(packed=8)),
            ("inflated_size", dict(size=11)),
        ):
            with self.subTest(reason=reason):
                self.assertEqual(classify(**kwargs), ac._other(reason))

    def test_sequential_budget(self):
        self.assertTrue(ac._distinct_arrays(["a.npy", "b.npy"]))
        for names in (
            ["a.npy", "a.npy"],
            ["a.npy", "a.npy.npy"],
            ["a", "a.npy"],
            [".npy"],
        ):
            self.assertFalse(ac._distinct_arrays(names))
        row = dict(
            codec=8,
            flags=0,
            npy=1,
            layout=ac.OTHER,
            reason=ac.OTHER_REASONS.index("zip64_duplicate_sizes") + 1,
            compressed_bytes=ac.COMPRESSED_LIMIT,
            inflated_bytes=ac.OUTPUT_LIMIT,
        )
        file = dict(
            entries=2,
            source_ok=1,
            disk=ac.ARCHIVE_LIMIT,
            inflated=ac.ARCHIVE_LIMIT,
            rows=[row, row],
        )
        self.assertTrue(ac._eligible(file, row))
        for key, value in (
            ("reason", ac.OTHER_REASONS.index("zip64_local_mismatch") + 1),
            ("reason", ac.OTHER_REASONS.index("zip64_extra_mismatch") + 1),
            ("flags", 8),
            ("codec", 0),
            ("npy", 0),
            ("compressed_bytes", ac.COMPRESSED_LIMIT + 1),
            ("inflated_bytes", ac.OUTPUT_LIMIT + 1),
        ):
            self.assertFalse(ac._eligible(file, {**row, key: value}))
        for key, value in (
            ("disk", ac.ARCHIVE_LIMIT + 1),
            ("inflated", ac.ARCHIVE_LIMIT + 1),
            ("source_ok", 0),
            ("entries", ac.MAX_ENTRIES + 1),
        ):
            self.assertFalse(ac._eligible({**file, key: value}, row))

    def test_caps(self):
        row = dict(
            codec=8,
            flags=0,
            layout=ac.ZIP64,
            npy=1,
            compressed_bytes=123,
            inflated_bytes=64 * ac.MIB,
        )
        file = dict(entries=1, disk=500, inflated=64 * ac.MIB, rows=[row])
        self.assertEqual(ac._bucket(file, row), "within_64")
        for size, expected in (
            (65, "extra_128"),
            (129, "extra_256"),
            (257, "member_cap"),
        ):
            self.assertEqual(
                ac._bucket(
                    dict(file, inflated=size * ac.MIB),
                    dict(row, inflated_bytes=size * ac.MIB),
                ),
                expected,
            )
        for field in ("disk", "inflated"):
            for size, expected in (
                (129, "extra_128"),
                (257, "extra_256"),
                (513, "archive_cap"),
            ):
                self.assertEqual(
                    ac._bucket({**file, field: size * ac.MIB}, row), expected
                )
        self.assertEqual(ac._bucket(dict(file, entries=9), row), "archive_cap")
        self.assertEqual(ac._bucket(file, dict(row, flags=8)), "format")
        self.assertEqual(ac._bucket(file, dict(row, layout=ac.OTHER)), "format")

    def test_no_double_count(self):
        payload = b"a" * (2 * ac.MIB + 7)
        row = dict.fromkeys(ac.TOTALS, 0)
        inner = self.msa._BoundedMember(io.BytesIO(payload))
        with (
            ac._TimedMember(inner, row) as measured,
            patch.object(ac, "perf_counter_ns", side_effect=[1, 9, 10, 40]),
        ):
            self.assertEqual(measured.read(1), b"a")
            target = bytearray(len(payload) - 1)
            self.assertEqual(measured.readinto(target), len(target))
            self.assertEqual(target, payload[1:])
        self.assertEqual(row["read_ns"], 38)
        self.assertEqual(row["readinto_ns"], 30)
        self.assertEqual(row["read_calls"], 2)
        self.assertEqual(row["raw_observed"], 0)
        self.assertIsNone(
            ac._read_summary(dict(row, members=1), [row])["file_share_wall"]
        )

    def test_member_and_archive_budgets(self):
        row = dict(compressed_bytes=64 * ac.MIB, inflated_bytes=256 * ac.MIB)
        file = dict(
            entries=1,
            rows=[row],
            disk=65 * ac.MIB,
            compressed=64 * ac.MIB,
            inflated=256 * ac.MIB,
        )
        self.assertEqual(ac._budget(file, row), "fits")
        for extra_c, extra_u, reason in (
            (1, 0, "compressed"),
            (0, 1, "inflated"),
            (1, 1, "both"),
        ):
            larger = dict(
                file,
                compressed=file["compressed"] + extra_c,
                inflated=file["inflated"] + extra_u,
            )
            self.assertEqual(ac._budget(larger, row), "archive_" + reason)
            member = dict(
                compressed_bytes=larger["compressed"], inflated_bytes=larger["inflated"]
            )
            self.assertEqual(ac._budget(larger, member), "member_" + reason)
        self.assertEqual(ac._budget(dict(file, entries=9), row), "archive_other")
        self.assertEqual(ac._stats(range(1, 101)), dict(p95=95, max=100))
        self.assertIsNone(ac._sizes([(0, 0)])["expansion"]["max"])
        self.assertEqual(ac._sizes([(1, 100), (5, 25)])["expansion"]["max"], 100)

    def test_large_tails_and_crc_propagation(self):
        # High expansion followed by incompressible bytes leaves an observable
        # tail when the bounded reader requests its first MiB of output.
        payload = bytes(2 * ac.MIB) + random.Random(0).randbytes(2 * ac.MIB)
        with zipfile.ZipFile(self.path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("large.npy", payload)
        files = []
        with zipfile.ZipFile(self.path) as z:
            original = z.fp
            archive = ac._observe(self.msa._BoundedArchive, files)(z)
            with archive.open("large.npy") as stream:
                target = bytearray(len(payload))
                self.assertEqual(stream.readinto(target), len(payload))
                self.assertEqual(target, payload)
            row = files[0]["rows"][0]
            ac._check_reads(row)
            self.assertEqual(row["raw_bytes"], row["compressed_bytes"])
            self.assertGreater(row["raw_large_calls"], 0)
            self.assertGreater(row["tail_large_calls"], 0)
            self.assertGreater(row["tail_excess_bytes"], 0)
            self.assertEqual(
                row["deflate_input_bytes"] - row["tail_bytes"], row["raw_bytes"]
            )
            summary = ac._read_summary(ac._totals(files), [row])
            self.assertGreater(summary["tail_share_input"], 0)
            self.assertEqual(summary["tail_over_limit"]["read_ns"], row["read_ns"])
            self.assertEqual(summary["raw_over_limit"]["members"], 1)
            with archive.open("large.npy") as stream:
                raw = stream.member._member
                decoder = raw._decompressor
                raw._expected_crc ^= 1
                with self.assertRaises(zipfile.BadZipFile):
                    stream.readinto(target)
                self.assertIs(raw._decompressor, decoder)
                self.assertIs(raw._fileobj._file, original)
            self.assertIs(z.fp, original)
        self.assertNotIn(PRIVATE, json.dumps(files))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Needs NumPy")
    def test_numpy_reads(self):
        import numpy as np

        expected = np.arange(400000, dtype=np.int64)
        np.savez_compressed(self.path, payload={"array": expected})
        files = []
        with np.load(self.path, allow_pickle=True) as original:
            original.zip = ac._observe(self.msa._BoundedArchive, files)(original.zip)
            actual = original["payload"].item()["array"]
        np.testing.assert_array_equal(expected, actual)
        row = files[0]["rows"][0]
        ac._check_reads(row)
        self.assertEqual(row["layout"], ac.ZIP64)
        self.assertGreater(row["readinto_ns"], 0)
        self.assertEqual(row["raw_bytes"], row["compressed_bytes"])
        self.assertGreater(row["deflate_calls"], 1)
        self.assertGreater(row["tail_excess_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
