"""Exercise the two-thread training parser against the installed stock code on CPU.

Run python -B -m scripts.openbind.profiling.check_msa_parallel in the OF3 env.
Optional --measure stock or --measure parallel uses a larger synthetic fixture.
Run each arm in a fresh process for independent Linux high-water RSS readings.
"""

import argparse
import dataclasses
import importlib.util
import json
import random
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from openfold3.core.data.io.sequence import msa as stock
from openfold3.core.data.pipelines.sample_processing.msa import MsaSampleProcessorTrain
from openfold3.core.data.resources.residues import MoleculeType, _get_residue_idx_lut


def candidate():
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "openfold3/core/data/io/sequence/msa.py"
        source.parent.mkdir(parents=True)
        shutil.copyfile(stock.__file__, source)
        delta = Path(__file__).resolve().with_name("msa-parallel.patch")
        subprocess.run(["git", "apply", delta], cwd=tmp, check=True)
        spec = importlib.util.spec_from_file_location("parallel_msa", source)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: module}):
            spec.loader.exec_module(module)
        return module


def equal(a, b):
    """Check keys in iteration order and compare the exact bytes of every array."""
    if type(a) is not type(b):
        raise AssertionError("Different types")
    if dataclasses.is_dataclass(a):
        equal(vars(a), vars(b))
    elif isinstance(a, dict):
        if tuple(a) != tuple(b):
            raise AssertionError("Different keys or ordering")
        for key in a:
            equal(a[key], b[key])
    elif isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    elif isinstance(a, np.ndarray):
        if (a.dtype, a.shape, a.strides) != (b.dtype, b.shape, b.strides):
            raise AssertionError("Different array metadata")
        if a.tobytes() != b.tobytes():
            raise AssertionError("Different array values")
    elif a != b:
        raise AssertionError("Different values")


def inputs(reps):
    return stock.MsaSampleProcessorInputTrain(
        msa_chain_data={
            str(i): dict(
                molecule_type=MoleculeType.RNA if rep == "R" else MoleculeType.PROTEIN,
                alignment_representative_id=rep,
            )
            for i, rep in enumerate(reps)
        }
    )


def make_member(rng, rows=24, cols=16):
    return {
        "msa": rng.choice(list("aCDeFGHikLMTU-"), size=(rows, cols)),
        "deletion_matrix": rng.integers(0, 5, (rows, cols), dtype=np.int16),
        "metadata": np.array(
            ["query"] + [f"tr|A{i}|A{i}_S{i}/1-9" for i in range(1, rows)]
        ),
    }


def rng_state():
    generator, keys, index, gauss, last = np.random.get_state()
    return (
        random.getstate(),
        generator,
        keys.tobytes(),
        index,
        gauss,
        last,
        torch.random.get_rng_state().numpy().tobytes(),
    )


def run(processor, sample):
    random.seed(13)
    np.random.seed(17)
    torch.random.default_generator.manual_seed(19)
    before = rng_state()
    parsed = processor.msa_sample_parser(sample)
    if before != rng_state():
        raise AssertionError("Parsing changed RNG state")
    processed = processor(sample)
    if before == rng_state() or not processed.chain_id_to_paired_msa:
        raise AssertionError("Fixture missed sampling or pairing")
    return parsed, processed, rng_state()


def check_order(module, parser, sample, ref):
    """Force the second read to finish first and track unconsumed futures."""
    ready = threading.Event()
    read = module.parse_msas_preparsed
    submitted = []
    live = 0

    def inverted(file_list):
        name = file_list[0].stem
        if name == "A" and not ready.wait(5):
            raise AssertionError("Reads did not overlap")
        result = read(file_list)
        if name == "B":
            ready.set()
        return result

    class TwoReads(ThreadPoolExecutor):
        def submit(self, fn, rep):
            nonlocal live
            live += 1
            if live > 2:
                raise AssertionError("More than two reads queued")
            submitted.append(rep)
            future = super().submit(fn, rep)
            original = future.result

            def consume():
                nonlocal live
                value = original()
                live -= 1
                return value

            future.result = consume
            return future

    with (
        patch.object(module, "ThreadPoolExecutor", TwoReads),
        patch.object(module, "parse_msas_preparsed", inverted),
    ):
        equal(ref, parser(sample))
    if submitted != sorted(ref.rep_id_to_main_msa) or live:
        raise AssertionError("Unexpected archive submission or consumption order")


def smoke(module, root):
    rng = np.random.default_rng(6)
    sample = inputs("CBARBDA")
    config = stock.MSASettings(max_rows=12, max_rows_paired=4)
    luts = {m: _get_residue_idx_lut(m).copy() for m in config.moltypes}
    before = config.model_dump(), sample.model_dump()
    for roda in (False, True):
        for rep in "ABCDR":
            path = root / rep / "alignment.npz" if roda else root / f"{rep}.npz"
            path.parent.mkdir(exist_ok=True)
            # Deliberately nonalphabetical file order and repeated representatives.
            np.savez_compressed(
                path,
                uniprot_hits=make_member(rng),
                mgnify_hits=make_member(rng),
                uniref90_hits=make_member(rng),
            )
        opts = dict(alignment_array_directory=root, use_roda_monomer_format=roda)
        ref = MsaSampleProcessorTrain(config, **opts)
        new = MsaSampleProcessorTrain(config, **opts)
        new.msa_sample_parser = module.MsaSampleParserTrain(config, **opts)
        expected, processed, state = run(ref, sample)
        if not roda:
            check_order(module, new.msa_sample_parser, sample, expected)
        actual, features, other = run(new, sample)
        equal(expected, actual)
        equal(processed, features)
        equal(state, other)
        actual.rep_id_to_main_msa["A"]["mgnify_hits"].msa.fill("X")
        equal(expected, new.msa_sample_parser(sample))
        with patch.object(module, "ThreadPoolExecutor", side_effect=AssertionError):
            for reps in ("", "AA"):
                one = inputs(reps)
                equal(ref.msa_sample_parser(one), new.msa_sample_parser(one))

    # Raw and indexed sources remain serial even for distinct representatives.
    blob = b">query\nACGT\n>hit\nACGT\n"
    index = {}
    (root / "db").write_bytes(blob)
    for rep in "AB":
        name = "uniref90_hits.a3m"
        index[rep] = dict(db="db", files=[(name, 0, len(blob))])
        directory = root / "raw" / rep
        directory.mkdir(parents=True)
        (directory / name).write_bytes(blob)
    with patch.object(module, "ThreadPoolExecutor", side_effect=AssertionError):
        for paths in (
            dict(alignments_directory=root / "raw"),
            dict(alignment_db_directory=root, alignment_index=index),
        ):
            equal(
                stock.MsaSampleParserTrain(config, **paths)(inputs("BA")),
                module.MsaSampleParserTrain(config, **paths)(inputs("BA")),
            )
    equal(before, (config.model_dump(), sample.model_dump()))
    for m, lut in luts.items():
        equal(lut, _get_residue_idx_lut(m))

    # Earlier query extraction failure must win over a later malformed archive.
    np.savez_compressed(root / "B.npz")
    (root / "C.npz").write_bytes(b"corrupt")
    failures = []
    for implementation in (stock, module):
        parser = implementation.MsaSampleParserTrain(
            config, alignment_array_directory=root
        )
        maps = parser.create_maps(sample)
        try:
            parser.parse_msas(maps)
        except IndexError as exc:
            failures.append((str(exc), tuple(maps.rep_id_to_main_msa)))
        else:
            raise AssertionError("Missing expected parse error")
    if failures[0] != failures[1] or failures[0][1] != ("A", "B"):
        raise AssertionError("Failure order changed")
    print(
        json.dumps(
            dict(
                exact=True,
                formats=2,
                overlap=True,
                max_pending=2,
                ordered_errors=True,
                rng=True,
                state=True,
            )
        )
    )


def measure(module, root, arm):
    # Equal-length independent files are a controlled overlap test. Actual
    # representative lengths, compression ratios and contention will differ.
    rng = np.random.default_rng(42)
    reps = "ABCDEFGHI"
    keys = ("uniprot_hits", "mgnify_hits", "uniref90_hits", "bfd_uniref_hits")
    data = {k: make_member(rng, 2048, 384) for k in keys}
    np.savez_compressed(root / "A.npz", **data)
    del data
    for rep in reps[1:]:
        shutil.copyfile(root / "A.npz", root / f"{rep}.npz")
    parser = module.MsaSampleParserTrain(
        stock.MSASettings(), alignment_array_directory=root
    )
    sample = inputs(reps)
    parser(sample)
    wall, cpu = [], []
    for _ in range(5):
        start, clock = perf_counter(), process_time()
        parsed = parser(sample)
        wall.append((perf_counter() - start) * 1000)
        cpu.append((process_time() - clock) * 1000)
        del parsed
    print(
        json.dumps(
            dict(
                synthetic=True,
                arm=arm,
                reps=len(reps),
                members=4,
                member_shape=[2048, 384],
                wall_ms=statistics.median(wall),
                cpu_ms=statistics.median(cpu),
                process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--measure", choices=["stock", "parallel"])
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.measure:
            measure(
                stock if args.measure == "stock" else candidate(),
                Path(tmp),
                args.measure,
            )
        else:
            smoke(candidate(), Path(tmp))
