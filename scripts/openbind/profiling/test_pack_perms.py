"""CPU tests for pack-perms.patch against the archived training source.

Run python -B -m unittest scripts.openbind.profiling.test_pack_perms in the
OpenFold3 environment. No training data or patched working checkout required.
"""

import copy
import hashlib
import importlib.util
import random
import subprocess
import sys
import tempfile
import unittest
from multiprocessing import reduction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = "3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569"
SOURCE = "openfold3/core/data/framework/data_module.py"
FIELD = "ref_space_uid_to_perm"


def archived(root, *layers):
    path = root / SOURCE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        subprocess.check_output(["git", "show", f"{BASE}:{SOURCE}"], cwd=HERE)
    )
    for name in layers:
        subprocess.run(["git", "apply", HERE / f"{name}.patch"], cwd=root, check=True)
    return path


class PatchTest(unittest.TestCase):
    def test_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for layers, expected in [
                (
                    ("pack-perms",),
                    "a1cd8bb65d4ededf6efba7238b45e266d362c51d6518f9b437436d07d665e52f",
                ),
                (
                    ("pack-perms", "prefetch-8"),
                    "e9d87525390f56748dbb2bf0ad3e80f717c5dc60b9e8290749645241499b066b",
                ),
            ]:
                for order in {layers, layers[::-1]}:
                    contents = archived(root, *order).read_bytes()
                    self.assertEqual(hashlib.sha256(contents).hexdigest(), expected)
                    compile(contents, SOURCE, "exec")


def sample(count, size):
    import torch

    mapping = {}
    for key in reversed(range(count)):
        identity = torch.arange(1 + key % 9, dtype=torch.int32)
        rows = [identity] if key % 3 else [identity, identity.flip(0)]
        mapping[key] = torch.stack(rows)
    return {
        "pdb_id": "synthetic",
        "tokens": torch.arange(size),
        FIELD: mapping,
        "ground_truth": {"mask": torch.ones(size, 1)},
    }


def rng():
    import numpy as np
    import torch

    name, keys, idx, cached, value = np.random.get_state()
    return (
        random.getstate(),
        (name, keys.tobytes(), idx, cached, value),
        torch.get_rng_state().numpy().tobytes(),
    )


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("pytorch_lightning"),
    "Requires the OpenFold3 environment",
)
class CollationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        for name, layers in (("stock", ()), ("packed", ("pack-perms",))):
            path = archived(Path(tmp.name) / name, *layers)
            spec = importlib.util.spec_from_file_location(f"_perms_{name}", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            cls.addClassCleanup(sys.modules.pop, spec.name)
            spec.loader.exec_module(module)
            setattr(cls, name, module)

    def assert_exact(self, a, b):
        import torch

        self.assertIs(type(a), type(b))
        if isinstance(a, dict):
            self.assertEqual(list(a), list(b))
            for key in a:
                self.assert_exact(a[key], b[key])
        elif isinstance(a, list):
            for x, y in zip(a, b, strict=True):
                self.assert_exact(x, y)
        elif isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0, check_stride=True)
        else:
            self.assertEqual(a, b)

    def worker(self, samples):
        with patch("torch.utils.data.get_worker_info", return_value=object()):
            return self.packed._training_batch_collator(samples)

    def test_exact_independent_views(self):
        originals = [sample(12, 7), sample(7, 4)]
        samples = copy.deepcopy(originals)
        expected = self.stock.openfold_batch_collator(copy.deepcopy(originals))
        before = rng()
        result = self.worker(samples)
        self.assertEqual(before, rng())
        self.assert_exact(result, expected)
        storages = set()
        for mapping in result[FIELD]:
            offset = 0
            for value in mapping.values():
                self.assertTrue(value.is_contiguous())
                self.assertEqual(value.storage_offset(), offset)
                offset += value.numel()
                storages.add(value.untyped_storage().data_ptr())
            self.assertEqual(value.untyped_storage().nbytes(), offset * 4)
        self.assertEqual(len(storages), 2)
        result[FIELD][0][4].fill_(-1)
        expected[FIELD][0][4].fill_(-1)
        self.assert_exact(result, expected)
        self.assert_exact(samples, originals)

    def test_descriptor_reductions(self):
        import torch

        if torch.multiprocessing.get_sharing_strategy() != "file_descriptor":
            self.skipTest("Requires the Linux file_descriptor strategy")
        stock = self.stock.openfold_batch_collator([sample(300, 384)])
        packed = self.worker([sample(300, 384)])
        self.assert_exact(stock, packed)
        # Use Torch's registered reducers. Stop at DupFd to avoid opening a
        # local resource-sharer socket or keeping 300 duplicated handles alive.
        for batch, expected in [(stock, 300), (packed, 1)]:
            with patch.object(reduction, "DupFd", return_value=None) as duplicate:
                reduction.ForkingPickler.dumps(batch[FIELD])
                self.assertEqual(duplicate.call_count, expected)

    def test_loader_modes(self):
        dm = self.packed
        mode = dm.DatasetMode
        for target in mode:
            for workers in (0, 1):
                config = SimpleNamespace(
                    num_workers=workers,
                    persistent_workers=False,
                    num_workers_validation=workers,
                    prefetch_factor_validation=None,
                    prefetch_factor=None,
                    batch_size=1,
                    global_rank=0,
                    next_data_seed=42,
                    generators={},
                    datasets_by_mode={target: [sample(3, 4)]},
                    multiprocessing_context="openfold-default",
                    multi_dataset_config=SimpleNamespace(modes=list(mode)),
                )
                loader = dm.DataModule.generate_dataloader(config, target)
                expected = (
                    dm._training_batch_collator
                    if target == mode.train and workers
                    else dm.openfold_batch_collator
                )
                self.assertIs(loader.collate_fn, expected)
                samples = loader.dataset
                mapping = samples[0][FIELD]
                self.assertIs(loader.collate_fn(samples)[FIELD][0], mapping)

    def test_fallbacks(self):
        import torch

        plain = sample(2, 3)
        del plain[FIELD]
        self.assertNotIn(FIELD, self.worker([plain]))
        value = torch.arange(6, dtype=torch.int32).view(2, 3)
        cases = [
            None,
            {},
            {1: value},
            {"1": value, 2: value.clone()},
            {1: value, 2: value.view_as(value)},
            {1: value, 2: value.long()},
            {1: value, 2: value.flatten().clone()},
            {1: value, 2: value.clone().T},
            {1: value, 2: value.to_sparse()},
            {1: value, 2: value.to("meta")},
            {1: value, 2: value.new_empty(1, 0)},
            {1: value, 2: object()},
        ]
        for i, mapping in enumerate(cases):
            with self.subTest(i=i):
                batch = self.worker([{**plain, FIELD: mapping}])
                self.assertIs(batch[FIELD][0], mapping)


if __name__ == "__main__":
    unittest.main()
