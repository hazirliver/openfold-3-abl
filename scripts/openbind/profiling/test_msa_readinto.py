"""CPU checks for msa-readinto.patch on the archived OpenFold3 training code.

Run python -B -m scripts.openbind.profiling.test_msa_readinto in the OF3 env.
Add --measure stock or --measure candidate in separate fresh Linux processes.
The benchmark includes archive parsing and main MSA processing on synthetic
compressed data. It excludes pairing, structure, collation and GPU work.
"""

import argparse
import ast
import hashlib
import importlib.util
import io
import json
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SOURCE = "openfold3/core/data/io/sequence/msa.py"
BASE = "3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569"


def patched():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / SOURCE
        path.parent.mkdir(parents=True)
        path.write_bytes(
            subprocess.check_output(["git", "show", f"{BASE}:{SOURCE}"], cwd=HERE)
        )
        subprocess.run(
            ["git", "apply", HERE / "msa-readinto.patch"], cwd=tmp, check=True
        )
        return path.read_bytes()


def modules():
    from openfold3.core.data.io.sequence import msa as stock

    expected = subprocess.check_output(["git", "show", f"{BASE}:{SOURCE}"], cwd=HERE)
    if Path(stock.__file__).read_bytes() != expected:
        raise AssertionError("Expected an unmodified OF3 parser")
    spec = importlib.util.spec_from_loader("_readinto_msa", loader=None)
    candidate = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: candidate}):
        exec(compile(patched(), SOURCE, "exec"), vars(candidate))
    return stock, candidate


class ReaderTest(unittest.TestCase):
    def test_bounded_reads(self):
        # Exercise the actual stream wrapper even without the full OF3 environment.
        text = patched()
        compile(text, SOURCE, "exec")
        nodes = [
            n
            for n in ast.parse(text).body
            if (isinstance(n, ast.ClassDef) and n.name == "_BoundedMember")
            or (
                isinstance(n, ast.Assign)
                and ast.unparse(n.targets[0]) == "_MSA_READ_CHUNK"
            )
        ]
        ctx = {}
        exec(compile(ast.Module(nodes, type_ignores=[]), SOURCE, "exec"), ctx)
        limit = ctx["_MSA_READ_CHUNK"]
        self.assertEqual(limit, 1 << 20)

        class Member(io.BytesIO):
            def readinto(self, target):
                requests.append(len(target))
                return super().readinto(target)

        for n in [0, 1, limit - 1, limit, limit + 1, 2 * limit + 13]:
            for available in [n, max(0, n - 7)]:
                requests = []
                source = b"x" * available
                dest = bytearray(b"_" * n)
                with ctx["_BoundedMember"](Member(source)) as stream:
                    self.assertEqual(stream.readinto(dest), available)
                    self.assertEqual(dest, source + b"_" * (n - available))
                    self.assertLessEqual(max(requests), limit)
                    self.assertEqual(stream.readinto(dest), 0)
                self.assertTrue(stream.closed)


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("pandas"),
    "Requires the OpenFold3 environment",
)
class ArchiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock, cls.candidate = modules()

    def setUp(self):
        import numpy as np

        tmp = tempfile.TemporaryDirectory()
        self.root = Path(tmp.name)
        self.addCleanup(tmp.cleanup)
        self.rng = np.random.default_rng(42)

    def test_training(self):
        import numpy as np
        import torch

        from openfold3.core.data.pipelines.sample_processing.msa import (
            MsaSampleProcessorTrain,
        )
        from scripts.openbind.profiling.check_msa_parallel import (
            equal,
            inputs,
            make_member,
            run,
        )

        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        cfg = self.stock.MSASettings(max_rows=12, max_rows_paired=4)
        original = self.candidate._BoundedMember.readinto
        for roda in (False, True):
            for rep in "BAR":
                path = (
                    self.root / rep / "alignment.npz"
                    if roda
                    else self.root / f"{rep}.npz"
                )
                path.parent.mkdir(exist_ok=True)
                np.savez_compressed(
                    path,
                    uniprot_hits=make_member(self.rng, 16, 550),
                    uniref90_hits=make_member(self.rng, 513, 550),
                )
            opts = dict(
                alignment_array_directory=self.root, use_roda_monomer_format=roda
            )
            worker = MsaSampleProcessorTrain(cfg, **opts)
            sample = inputs("BARBA")
            expected = run(worker, sample)
            worker.msa_sample_parser = self.candidate.MsaSampleParserTrain(cfg, **opts)
            sizes = []

            def record(stream, dest, sizes=sizes):
                sizes.append(len(dest))
                return original(stream, dest)

            with patch.object(self.candidate._BoundedMember, "readinto", record):
                result = run(worker, sample)
            self.assertGreater(max(sizes), self.candidate._MSA_READ_CHUNK)
            for a, b in zip(expected, result, strict=True):
                equal(a, b)

    def test_duplicate_keys_and_default_parser(self):
        import numpy as np

        from scripts.openbind.profiling.check_msa_parallel import equal, make_member

        paths = [self.root / f"{i}.npz" for i in range(2)]
        np.savez_compressed(
            paths[0], second=make_member(self.rng), first=make_member(self.rng)
        )
        replacement = make_member(self.rng, 517, 537)
        np.savez(paths[1], second=replacement)
        results = []
        for module, opts in [
            (self.stock, {}),
            (self.candidate, {"bounded_readinto": True}),
        ]:
            with warnings.catch_warnings(record=True) as msgs:
                warnings.simplefilter("always")
                data = module.parse_msas_preparsed(paths, **opts)
            self.assertEqual(list(data), ["second", "first"])
            self.assertEqual(data["second"].msa.shape, replacement["msa"].shape)
            self.assertEqual(len(msgs), 1)
            results.append((data, msgs[0].category, str(msgs[0].message)))
        equal(results[0][0], results[1][0])
        self.assertEqual(results[0][1:], results[1][1:])
        with patch.object(
            self.candidate, "_BoundedArchive", side_effect=AssertionError
        ):
            equal(
                self.stock.parse_msas_preparsed(paths[:1]),
                self.candidate.parse_msas_preparsed(paths[:1]),
            )

    def test_corrupt_and_invalid(self):
        import numpy as np

        from scripts.openbind.profiling.check_msa_parallel import make_member

        path = self.root / "input.npz"

        def compare_failure(error):
            # Keep ownership when a malformed ZIP fails inside np.load itself.
            with path.open("rb") as stream, self.assertRaises(error) as a:
                self.stock.parse_msas_preparsed([stream])
            with path.open("rb") as stream, self.assertRaises(error) as b:
                self.candidate.parse_msas_preparsed([stream], bounded_readinto=True)
            self.assertEqual(str(a.exception), str(b.exception))

        valid = make_member(self.rng, 517, 537)
        np.savez_compressed(path, source=valid)
        raw = bytearray(path.read_bytes())
        path.write_bytes(raw[:-24])
        compare_failure(zipfile.BadZipFile)
        # Only corrupt the expected CRC in the central directory. Never load
        # altered pickle opcodes or any externally supplied test data.
        start = raw.rindex(zipfile.stringCentralDir)
        raw[start + 16] ^= 1
        path.write_bytes(raw)
        compare_failure(zipfile.BadZipFile)
        for item, error in [
            (np.zeros(3), ValueError),
            ({**valid, "msa": np.zeros((2, 2))}, ValueError),
            (
                dict(msa=valid["msa"], deletion_matrix=valid["deletion_matrix"]),
                KeyError,
            ),
        ]:
            np.savez_compressed(path, source=item)
            compare_failure(error)


def measure(arm):
    import numpy as np

    from openfold3.core.data.pipelines.sample_processing.msa import (
        MsaSampleProcessorTrain,
    )
    from scripts.openbind.profiling.check_msa_parallel import inputs

    stock, candidate = modules()
    module = stock if arm == "stock" else candidate
    rows, cols = 6144, 768
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "A.npz"
        cfg = stock.MSASettings()
        worker = MsaSampleProcessorTrain(cfg, alignment_array_directory=path.parent)
        parser = module.MsaSampleParserTrain(cfg, alignment_array_directory=path.parent)
        sample = inputs("A")
        for fraction in (0.1, 0.75):
            rng = np.random.default_rng(42)
            alphabet = np.array(list("ACDEFGHIKLMNPQRSTVWY-"))
            idx = rng.integers(0, len(alphabet), (rows, cols), dtype=np.uint8)
            idx[rng.random(idx.shape) > fraction] = len(alphabet) - 1
            member = dict(
                msa=alphabet[idx],
                deletion_matrix=(rng.random(idx.shape) > 0.989).astype(np.int64),
                metadata=np.array(
                    ["query"] + [f"tr|A{i}|A{i}_S{i}/1-9" for i in range(rows - 1)]
                ),
            )
            np.savez_compressed(path, uniref90_hits=member)
            del member, idx
            with zipfile.ZipFile(path) as archive:
                inflated = archive.infolist()[0].file_size
            recordings = []
            for i in range(6):
                np.random.seed(17)
                usage = resource.getrusage(resource.RUSAGE_SELF)
                cpu = time.process_time()
                start = time.perf_counter()
                parsed = parser(sample)
                midpoint = time.perf_counter()
                main, profiles, means = worker.create_main_msa(sample, parsed, {})
                end = time.perf_counter()
                elapsed_cpu = time.process_time() - cpu
                faults = (
                    resource.getrusage(resource.RUSAGE_SELF).ru_minflt - usage.ru_minflt
                )
                if i:
                    recordings.append(
                        (
                            (midpoint - start) * 1000,
                            (end - start) * 1000,
                            elapsed_cpu * 1000,
                            faults,
                        )
                    )
                del parsed
                data = main["0"]
                digest = hashlib.sha256()
                for array in (
                    data.msa,
                    data.deletion_matrix,
                    profiles["0"],
                    means["0"],
                ):
                    digest.update(array.tobytes())
                del main, data, profiles, means
            parse, total, cpu, faults = map(
                statistics.median, zip(*recordings, strict=True)
            )
            print(
                json.dumps(
                    dict(
                        arm=arm,
                        synthetic=True,
                        shape=[rows, cols],
                        fraction=fraction,
                        numpy=np.__version__,
                        python=sys.version.split()[0],
                        compressed_bytes=path.stat().st_size,
                        inflated_bytes=inflated,
                        repeats=len(recordings),
                        median_parse_ms=parse,
                        median_parse_main_ms=total,
                        median_cpu_ms=cpu,
                        median_minor_faults=faults,
                        output_sha256=digest.hexdigest(),
                    )
                )
            )


if __name__ == "__main__":
    if "--measure" in sys.argv:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--measure", choices=["stock", "candidate"], required=True)
        measure(cli.parse_args().measure)
    else:
        unittest.main()
