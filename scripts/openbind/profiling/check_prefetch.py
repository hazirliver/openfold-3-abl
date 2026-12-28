"""Check the isolated prefetch patches on CPU with the installed OF3 environment.

Run `python -m scripts.openbind.profiling.check_prefetch` in a clean checkout
before applying any candidate. This synthetic replay checks ordering, worker
random streams and loader settings. Retain the real training sample audit.
"""

import ast
import io
import random
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SOURCE = Path("openfold3/core/data/framework/data_module.py")


class Draws:
    def __len__(self):
        return 32

    def __getitem__(self, index):
        import numpy as np
        import torch

        return {
            "index": torch.tensor([index]),
            "values": torch.tensor(
                [random.random(), np.random.random(), torch.rand(1).item()],
                dtype=torch.float64,
            ),
        }


def candidate(dm, depth):
    """Compile just the changed method with the original importable worker hooks."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / SOURCE
        path.parent.mkdir(parents=True)
        copyfile(dm.__file__, path)
        subprocess.run(
            ["git", "apply", HERE / f"prefetch-{depth}.patch"], cwd=tmp, check=True
        )
        module = ast.parse(path.read_text())
    cls = next(
        c for c in module.body if isinstance(c, ast.ClassDef) and c.name == "DataModule"
    )
    method = next(
        f
        for f in cls.body
        if isinstance(f, ast.FunctionDef) and f.name == "generate_dataloader"
    )
    namespace = vars(dm).copy()
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace[method.name]


class PrefetchTest(unittest.TestCase):
    def test_order_and_random_streams(self):
        from openfold3.core.data.framework import data_module as dm

        self.assertEqual(Path(dm.__file__).resolve(), HERE.parents[2] / SOURCE)
        mode = dm.DatasetMode

        def build(method, target, **kwargs):
            config = dict(
                num_workers=1,
                persistent_workers=False,
                num_workers_validation=0,
                prefetch_factor_validation=None,
                prefetch_factor=None,
                batch_size=1,
                global_rank=3,
                next_data_seed=42,
                generators={},
                datasets_by_mode={key: Draws() for key in mode},
                multiprocessing_context="openfold-default",
                multi_dataset_config=SimpleNamespace(
                    modes=[mode.train, mode.validation]
                ),
            )
            config.update(kwargs)
            with redirect_stdout(io.StringIO()) as capture:
                loader = method(SimpleNamespace(**config), target)
            return loader, capture.getvalue().strip()

        baseline = dm.DataModule.generate_dataloader
        for depth in (2, 4, 8, 12):
            method = baseline if depth == 2 else candidate(dm, depth)
            loader, marker = build(method, mode.train)
            self.assertEqual(loader.prefetch_factor, depth)
            self.assertEqual(loader.num_workers, 1)
            self.assertFalse(loader.persistent_workers)
            self.assertTrue(loader.in_order)
            if depth != 2:
                self.assertEqual(
                    marker,
                    f"OF3_PREFETCH rank=3 workers=1 depth={depth} persistent=False",
                )
                for invalid in (
                    dict(num_workers=0),
                    dict(num_workers=2),
                    dict(persistent_workers=True),
                ):
                    with self.assertRaisesRegex(ValueError, "one nonpersistent worker"):
                        build(method, mode.train, **invalid)
            for target in mode:
                if target != mode.train:
                    other, message = build(method, target, prefetch_factor=3)
                    self.assertEqual(message, "")
                    self.assertEqual(
                        other.prefetch_factor, None if target == mode.validation else 3
                    )
            draws = [(b["index"].item(), b["values"].tolist()) for b in loader]
            self.assertEqual([i for i, _ in draws], list(range(len(Draws()))))
            if depth == 2:
                reference = draws
            else:
                self.assertEqual(draws, reference)
            print(
                f"Matched {len(draws)} ordered draws at prefetch depth {depth}",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
