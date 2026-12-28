"""Public receipt checks and synthetic CPU coverage comparisons."""

import importlib.util
import json
import unittest

from scripts.openbind.profiling import tile_coverage as coverage


def expected(n, first, second):
    union = first | second
    result = dict(
        height=n,
        active_0=len(first),
        active_1=len(second),
        active=len(union),
        density=len(union) / n**2,
    )
    for size in (16, 32, 64, 128):
        tiles = {(i // size, j // size) for i, j in union}
        result[f"tiles_{size}"] = len(tiles)
        result[f"covered_{size}"] = sum(
            min(size, n - size * i) * min(size, n - size * j) for i, j in tiles
        )
    return result


class Receipts(unittest.TestCase):
    def test_fields_and_counts(self):
        valid = expected(33, {(1, 1), (32, 0)}, {(1, 1), (32, 32)})
        self.assertEqual(coverage.validate(json.loads(json.dumps(valid)), 33), valid)
        for changes in (
            {"active": True},
            {"active_0": -1},
            {"active_0": 4},
            {"active_0": 0},
            {"density": float("nan")},
            {"density": 0},
            {"density": 0.5},
            {"tiles_16": 3.0},
            {"tiles_16": 4},
            {"covered_16": 273 + 1},
            {"covered_32": 1},
            {"tiles_64": 0},
            {"covered_128": 128**2},
            {"samples": []},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                coverage.validate(valid | changes, 33)
        for bad in (0, -1, 33.0, True, 32):
            with self.assertRaises(ValueError):
                coverage.validate(valid, bad)
        del valid["density"]
        with self.assertRaises(ValueError):
            coverage.validate(valid, 33)

    def test_aligned_and_nested(self):
        valid = expected(128, {(16 * j, 0) for j in range(8)}, set())
        for changes in (
            dict(covered_16=2049),
            dict(covered_32=1024, tiles_32=1),
            dict(covered_64=3 * 64**2, tiles_64=3, covered_32=2048, tiles_32=2),
        ):
            with self.assertRaises(ValueError):
                coverage.validate(valid | changes, 128)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU torch")
class Observer(unittest.TestCase):
    def test_directed_union_and_edges(self):
        import torch

        for n in (1, 16, 17, 32, 63, 128, 129, 513, 1025):
            with self.subTest(n=n):
                # Strided views include overlap, a masked nonzero and a masked-in zero.
                first = {(0, n - 1), (n - 1, n - 1), (n // 2, n // 2)}
                second = {(n - 1, 0), (0, n - 1)}
                c = torch.ones(1, 1, n, n).mT
                m = torch.zeros(1, 2, n, n, dtype=torch.bool).mT
                for k, points in enumerate((first, second)):
                    for i, j in points:
                        m[0, k, i, j] = True
                if n > 1:
                    m[0, :, 0, 0] = True
                    c[0, 0, 0, 0] = 0
                    c[0, 0, 0, -1] = -2
                versions = c._version, m._version
                state = torch.get_rng_state()
                result = coverage.observe((object(), c, m, object()))
                self.assertEqual(result, expected(n, first, second))
                self.assertEqual((c._version, m._version), versions)
                self.assertTrue(torch.equal(state, torch.get_rng_state()))
                self.assertTrue(torch.is_grad_enabled())

    def test_dense_and_empty(self):
        import torch

        n = 49
        dense = {(i, j) for i in range(n) for j in range(n)}
        for bit, points in ((False, set()), (True, dense)):
            c = torch.ones(1, 1, n, n)
            m = torch.full((1, 2, n, n), bit)
            self.assertEqual(
                coverage.observe((None, c, m, None)), expected(n, points, points)
            )

    def test_reject_invalid_tensors(self):
        import torch

        c = torch.ones(1, 1, 7, 7)
        m = torch.zeros(1, 2, 7, 7, dtype=torch.bool)
        for coef, mask in (
            (c.double(), m),
            (c, m.float()),
            (c[0], m),
            (c[:, :, :-1], m),
            (c, m[:, :1]),
            (c, m[..., :-1]),
            (c.clone().requires_grad_(), m),
            (None, m),
            (c[..., :0, :0], m[..., :0, :0]),
            (c * float("nan"), m),
            (c * float("inf"), m),
        ):
            with self.assertRaises(ValueError):
                coverage.observe((None, coef, mask, None))
        for bad in ((c, m), [None, c, m, None]):
            with self.assertRaises(ValueError):
                coverage.observe(bad)
