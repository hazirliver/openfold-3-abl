"""Portable receipt fixtures and unpaced, CPU-only ZIP worker checks."""

import json
import random
import subprocess
import sys
import threading
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import zip_overlap_worker as worker


def synthetic(scratch):
    root = Path(scratch) / "overlap"
    root.mkdir(exist_ok=True)
    for side in worker.SIDES:
        hit = int(side == "candidate")
        for rank in worker.RANKS:
            per_draw = dict.fromkeys(worker.FIELDS, 0)
            per_draw.update(
                count=1,
                attempts=1,
                successes=1,
                planned=1,
                parsed=1,
                matched=1,
                paths=2,
                archives=2,
                members=3,
                input_bytes=30,
                output_bytes=60,
                elapsed_ns=200 + rank,
                cpu_ns=200,
                plan_ns=2,
                lead_ns=100,
                parse_ns=70,
                zip_ns=50,
                native_members=2 - hit,
                native_input_bytes=10 * (2 - hit),
                native_output_bytes=20 * (2 - hit),
                native_ns=25,
                fallback_members=1,
                fallback_input_bytes=10,
                fallback_output_bytes=20,
                fallback_ns=10,
                overlap_hits=hit,
                overlap_staged=hit,
                overlap_fallback=2 * hit,
                overlap_input_bytes=10 * hit,
                overlap_output_bytes=20 * hit,
                overlap_service_ns=65 * hit,
                overlap_before_ns=60 * hit,
                overlap_wait_ns=5 * hit,
                overlap_cleanup_ns=hit,
            )
            for n in worker.POINTS:
                row = {k: v * n for k, v in per_draw.items()}
                row.update(rank=rank, peak_kib=1000 + rank + n)
                (root / f"{side}-{rank}-{n}.json").write_text(json.dumps(row))


def example():
    with TemporaryDirectory() as scratch:
        synthetic(scratch)
        return worker.summarize(scratch)


class Receipts(unittest.TestCase):
    def test_standalone(self):
        with TemporaryDirectory() as scratch:
            synthetic(scratch)
            text = subprocess.check_output(
                [
                    sys.executable,
                    "-BS",
                    "-c",
                    "import json,sys,zip_overlap_worker as w; "
                    "print(json.dumps(w.summarize(sys.argv[1])))",
                    scratch,
                ],
                cwd=Path(worker.__file__).parent,
                text=True,
            )
            result = worker.validate(json.loads(text))
            self.assertEqual(result, example())
            self.assertEqual(
                result["221_400"]["candidate"]["total"]["overlap_hits"], 2880
            )
            self.assertNotIn(scratch, text)

    def test_data_drift(self):
        with TemporaryDirectory() as scratch:
            synthetic(scratch)
            p = Path(scratch) / "overlap/candidate-2-44.json"
            old = json.loads(p.read_bytes())
            for field in (
                "matched",
                "rank",
                "retries",
                "overlap_staged",
                "overlap_hits",
                "overlap_before_ns",
                "fallback_members",
                "peak_kib",
                "attempts",
                "output_bytes",
                "extra",
            ):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    p.write_text(json.dumps(old | {field: 10**8}))
                    worker.summarize(scratch)
            p.unlink()
            with self.assertRaises(ValueError):
                worker.summarize(scratch)

    def test_invalid_summary(self):
        data = example()
        for k in ("overlap_errors", "count", "lead_ns", "cpu_ns", "matched", "private"):
            row = json.loads(json.dumps(data))
            row["221_400"]["candidate"]["total"][k] = True
            with self.assertRaises(ValueError):
                worker.validate(row)
        data["201_400"]["candidate"]["wait_ns_by_rank"][0] += 1
        with self.assertRaises(ValueError):
            worker.validate(data)

    def test_initializer_contract(self):
        fixed = dict(original=self.fail, side="baseline", rank=0, folder=".")
        for change in (
            dict(rank=16),
            dict(rank=True),
            dict(side="extra"),
            dict(stop=44),
        ):
            with self.assertRaises(ValueError):
                worker.install(0, **(fixed | change))
        with self.assertRaises(ValueError):
            worker.install(1, **fixed)


@unittest.skipUnless(find_spec("numpy"), "NumPy required")
class Fixture(unittest.TestCase):
    def setUp(self):
        import numpy as np

        from scripts.openbind.profiling.test_deflate_probe import _bounded

        self.np = np
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.msa = SimpleNamespace(_BoundedArchive=_bounded())
        for i, key in enumerate(("a", "b")):
            np.savez_compressed(self.root / f"{key}.npz", array=np.arange(256) + i)
        self.addCleanup(worker.zip_stream._worker.cache_clear)

    def run_worker(self, side, *, n=1, fail=None, drift=False):
        msa, root, np = self.msa, self.root, self.np
        worker.zip_stream._worker.cache_clear()
        main = threading.current_thread()
        calls, created = [], []

        def input_plan(**kwargs):
            self.assertIs(threading.current_thread(), main)
            created.append(1)
            return kwargs["atom_array"]

        class Parser:
            alignment_array_directory = root
            use_roda_monomer_format = False

            def create_maps(self, input):
                return SimpleNamespace(chain_id_to_rep_id=input)

            def parse_msas(self, maps):
                values = []
                for key in sorted(set(maps.chain_id_to_rep_id.values())):
                    with np.load(root / f"{key}.npz") as f:
                        f.zip = msa._BoundedArchive(f.zip)
                        values.append(int(f["array"][0]))
                return values

        parser = Parser()

        class Data:
            dataset_cache = SimpleNamespace(structure_data={"private": object()})
            single_moltype = None
            msa_sample_processor_train = SimpleNamespace(msa_sample_parser=parser)

            def create_all_features(self, *, pdb_id):
                calls.append(pdb_id)
                crop, _ = base.separate_cropped_and_gt()
                if fail and len(calls) == 1:
                    raise fail
                if drift:
                    crop = {0: "b"}
                return parser.parse_msas(
                    maps=parser.create_maps(input=input_plan(atom_array=crop))
                )

        class Sampler:
            def __getitem__(self, index_tuple):
                try:
                    return Data().create_all_features(pdb_id="private")
                except TimeoutError:
                    # Only the original dataset owns the retry decision.
                    return Data().create_all_features(pdb_id="private")

        base = SimpleNamespace(
            BaseOF3Dataset=Data,
            separate_cropped_and_gt=lambda: ({0: "b", 1: "a", 2: "a"}, None),
            MsaSampleProcessorInputTrain=SimpleNamespace(
                create_from_dataset_cache_entry=input_plan
            ),
        )
        old = (
            Sampler.__getitem__,
            Data.create_all_features,
            base.separate_cropped_and_gt,
            parser.parse_msas,
            msa._BoundedArchive,
        )
        rng = random.getstate()
        np_rng = np.random.get_state()
        with patch.object(worker, "POINTS", (n,)):
            worker._attach(Sampler, base, msa, root, 0, side)
            try:
                for i in range(n):
                    self.assertEqual(Sampler()[0, i], [1] if drift else [0, 1])
            finally:
                self.assertEqual(
                    old,
                    (
                        Sampler.__getitem__,
                        Data.create_all_features,
                        base.separate_cropped_and_gt,
                        parser.parse_msas,
                        msa._BoundedArchive,
                    ),
                )
                self.assertNotIn("parse_msas", vars(parser))
        self.assertEqual(rng, random.getstate())
        np.testing.assert_equal(np_rng, np.random.get_state())
        self.assertEqual(len(created), 2 * n + int(bool(fail)))
        data = (root / f"{side}-0-{n}.json").read_text()
        self.assertNotIn("private", data)
        self.assertNotIn(str(root), data)
        row = json.loads(data)
        self.assertEqual(row.pop("rank"), 0)
        self.assertGreater(row.pop("peak_kib"), 0)
        return row

    def test_unpaced(self):
        rows = {s: self.run_worker(s, n=200) for s in worker.SIDES}
        for side, row in rows.items():
            worker._verify(row, side, 200)
            self.assertEqual(row["members"], 400)
        worker._same(rows)
        if worker.zip_stream._library():
            self.assertEqual(rows["candidate"]["overlap_hits"], 400)
            self.assertEqual(rows["baseline"]["native_members"], 400)

    @unittest.skipUnless(
        all(find_spec(m) for m in ("torch", "pandas", "biotite", "rdkit")),
        "Full CPU environment required",
    )
    def test_original_path_construction(self):
        from openfold3.core.data.framework.single_datasets import base_of3
        from openfold3.core.data.framework.stochastic_sampler_dataset import (
            SamplerDataset,
        )
        from scripts.openbind.profiling.check_msa_parallel import (
            inputs,
            make_member,
            rng_state,
        )
        from scripts.openbind.profiling.test_msa_readinto import modules

        np = self.np
        _, bounded = modules()
        parser = bounded.MsaSampleParserTrain(
            bounded.MSASettings(), alignment_array_directory=self.root
        )
        # All rows are generated here. Repeat B and omit uncropped C to verify
        # both deduplication and filtering by the installed mapper.
        entry = SimpleNamespace(chains=inputs("BABC").msa_chain_data)
        cropped = SimpleNamespace(chain_id=np.array(["0", "1", "1", "2"]))
        rng = np.random.default_rng(12)
        for rep in "BA":
            np.savez_compressed(self.root / f"{rep}.npz", example=make_member(rng))

        class Data:
            dataset_cache = SimpleNamespace(structure_data={"key": entry})
            single_moltype = None
            msa_sample_processor_train = SimpleNamespace(msa_sample_parser=parser)

            def set_current_datapoint_index(self, index):
                self.current = index

            def __getitem__(self, index):
                return self.create_all_features(pdb_id="key")

            def create_all_features(self, pdb_id):
                atom_array, _ = base.separate_cropped_and_gt()
                request = (
                    base.MsaSampleProcessorInputTrain.create_from_dataset_cache_entry(
                        dataset_cache_entry=entry, atom_array=atom_array
                    )
                )
                maps = parser.parse_msas(maps=parser.create_maps(input=request))
                return {k: v.tobytes() for k, v in maps.rep_id_to_query_seq.items()}

        base = SimpleNamespace(
            BaseOF3Dataset=Data,
            separate_cropped_and_gt=lambda: (cropped, None),
            MsaSampleProcessorInputTrain=base_of3.MsaSampleProcessorInputTrain,
        )
        loader = SamplerDataset([Data()], epoch_len=1)
        expected = loader[0, 0]
        self.assertEqual(list(expected), ["A", "B"])
        initial = rng_state()
        original = SamplerDataset.__getitem__
        for side in worker.SIDES:
            worker.zip_stream._worker.cache_clear()
            with patch.object(worker, "POINTS", (1,)):
                worker._attach(SamplerDataset, base, bounded, self.root, 0, side)
                self.assertEqual(loader[0, 0], expected)
                self.assertIs(SamplerDataset.__getitem__, original)
                self.assertEqual(initial, rng_state())
            row = json.loads((self.root / f"{side}-0-1.json").read_bytes())
            self.assertEqual((row["paths"], row["archives"], row["matched"]), (2, 2, 1))
            self.assertNotIn("parse_msas", vars(parser))

    def test_budget_miss_uses_same_decoder(self):
        cls = worker.zip_overlap.Overlap
        with patch.object(
            worker.zip_overlap, "Overlap", lambda paths: cls(paths, budget=1)
        ):
            row = self.run_worker("candidate")
        worker._verify(row, "candidate", 1)
        self.assertEqual(row["overlap_over_budget"], 1)
        if worker.zip_stream._library():
            self.assertEqual(row["native_members"], 2)

    def test_cancel_on_drift(self):
        row = self.run_worker("candidate", drift=True)
        self.assertEqual((row["overlap_hits"], row["matched"]), (0, 0))
        with self.assertRaises(ValueError):
            worker._verify(row, "candidate", 1)

    def test_exception_and_retry(self):
        row = self.run_worker("candidate", fail=TimeoutError())
        self.assertEqual(row["count"], 1)
        self.assertEqual(
            [
                row[k]
                for k in ("attempts", "successes", "failures", "timeouts", "retries")
            ],
            [2, 1, 1, 1, 1],
        )
        with self.assertRaises(ValueError):
            worker._verify(row, "candidate", 1)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            self.run_worker("baseline", fail=RuntimeError("abort"))
