"""Check the bounded histogram patch on an unmodified OF3 source tree.

Use `python -m scripts.openbind.profiling.test_msa_profile_tiles` in the
OF3 environment. Add --measure stock or --measure tiled in separate processes
to compare synthetic wall times and process high-water RSS on Linux.
"""

import ast
import json
import resource
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shutil import copyfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
SOURCE = Path("openfold3/core/data/primitives/sequence/msa.py")


def patched():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / SOURCE
        path.parent.mkdir(parents=True)
        copyfile(HERE.parents[2] / SOURCE, path)
        subprocess.run(
            ["git", "apply", HERE / "msa-profile-tiles.patch"], cwd=tmp, check=True
        )
        text = path.read_text()
    compile(text, str(path), "exec")
    return next(
        f
        for f in ast.parse(text).body
        if isinstance(f, ast.FunctionDef) and f.name == "calculate_profile"
    )


def functions():
    from openfold3.core.data.primitives.sequence import msa

    context = vars(msa).copy()
    method = patched()
    exec(compile(ast.Module([method], type_ignores=[]), str(SOURCE), "exec"), context)
    return msa, context[method.name]


class ProfileTest(unittest.TestCase):
    def test_patch(self):
        self.assertEqual(patched().name, "calculate_profile")

    def test_exact(self):
        try:
            import numpy as np
            import pandas  # noqa: F401
        except ImportError:
            self.skipTest("Requires OF3 NumPy and pandas")
        msa, tiled = functions()
        rng = np.random.default_rng(42)
        for shape, chunk in [
            ((1, 1), 1000),
            ((17, 14), 3),
            ((503, 1003), 1000),
            ((4000, 384), 384),
            ((11, 0), 1000),
        ]:
            # Include gaps, unknowns, T/U, and non-ASCII low-byte folding.
            matrix = rng.integers(42, 96, shape, dtype=np.uint32).view("<U1")
            if matrix.size:
                matrix[0, 0] = "Ĕ"
            for x in (matrix, matrix[:, ::-1], matrix[::2, ::2]):
                x.flags.writeable = False
                for alphabet in (msa.MoleculeType.PROTEIN, msa.MoleculeType.RNA):
                    with self.subTest(shape=x.shape, chunk=chunk, alphabet=alphabet):
                        baseline = msa.calculate_profile(x, alphabet, chunk)
                        actual = tiled(x, alphabet, chunk)
                        self.assertEqual(actual.dtype, baseline.dtype)
                        self.assertEqual(actual.shape, baseline.shape)
                        self.assertEqual(actual.tobytes(), baseline.tobytes())
        for shape in ((1, 2), (3, 0)):
            with self.assertRaises(ValueError):
                tiled(np.zeros(shape, dtype=np.uint8), msa.MoleculeType.PROTEIN, 1000)


def measure(arm):
    import numpy as np

    msa, tiled = functions()
    fn = {"stock": msa.calculate_profile, "tiled": tiled}[arm]
    rng = np.random.default_rng(42)
    for shape in [(64, 128), (512, 384), (4096, 640), (16384, 384), (16384, 1000)]:
        x = rng.integers(65, 91, shape, dtype=np.uint32).view("<U1")
        x.flags.writeable = False
        times = []
        for _ in range(5):
            start = perf_counter()
            fn(x, msa.MoleculeType.PROTEIN, 1000)
            times.append((perf_counter() - start) * 1000)
        print(
            json.dumps(
                dict(
                    arm=arm,
                    shape=shape,
                    median_ms=statistics.median(times),
                    process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            )
        )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--measure":
        measure(sys.argv[2])
    else:
        unittest.main()
