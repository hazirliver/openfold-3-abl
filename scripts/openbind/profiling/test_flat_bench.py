"""Check full-layout timing schema independently of torch and the cluster."""

import unittest

from scripts.openbind.profiling import flat_bench as bench


class Timing(unittest.TestCase):
    def test_sparse_results_keep_parameter_count(self):
        rows = [
            dict(
                order=list(order),
                incumbent=[40, 39, 3000],
                flat=[15, 14, 0],
                buckets=[20, 18, 0],
            )
            for order in bench.ORDERS
        ]
        data = dict(
            parameters=4147,
            elements=368293788,
            sparse_parameters=243,
            placement=[1, 8],
            buckets=dict(flat=1, buckets=12),
        )
        for key in bench.TASKS:
            data[key] = dict(
                samples=rows,
                summary=bench.summarize(rows),
                parity={name: [0, 0, 0] for name in bench.SIZES},
            )
        checked = bench.validate(data)
        self.assertEqual(checked["sparse"]["summary"]["flat"]["median_saved_ms"], 25)
        with self.assertRaises(ValueError):
            bench.validate(dict(data, sparse_parameters=data["sparse"]))
        rows[4]["order"].reverse()
        with self.assertRaises(ValueError):
            bench.validate(data)
