"""Round-trip archived measurements and exercise private-stage rejection paths."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import hopper_checks as checks
from scripts.openbind.profiling import tpf_replay_cache
from scripts.openbind.profiling.test_bias_adds import example as bias_adds_sample
from scripts.openbind.profiling.test_bias_layout import example as bias_layout_sample
from scripts.openbind.profiling.test_bias_out import example as bias_out_sample
from scripts.openbind.profiling.test_bias_sdpa import example as sdpa_sample
from scripts.openbind.profiling.test_bmm_pack import example as pack_sample
from scripts.openbind.profiling.test_check_compile_restart import (
    example as restart_sample,
)
from scripts.openbind.profiling.test_check_gate_bf16 import example as gate_sample
from scripts.openbind.profiling.test_check_head_projection import example as head_sample
from scripts.openbind.profiling.test_check_projection_gate import (
    example as projection_sample,
)
from scripts.openbind.profiling.test_pair_groups import example as pair_group_sample
from scripts.openbind.profiling.test_residual_bf16 import example as residual_sample
from scripts.openbind.profiling.test_shape_power import example as shape_power_sample
from scripts.openbind.profiling.test_shape_sustain import (
    example as shape_sustain_sample,
)
from scripts.openbind.profiling.test_tpf_dkv import example as dkv_sample
from scripts.openbind.profiling.test_tpf_joint import example as joint_sample
from scripts.openbind.profiling.test_tpf_pv import example as pv_sample
from scripts.openbind.profiling.test_transition_tiles import example as tiled_sample

ARCHIVE = (
    Path(__file__).resolve().parents[3] / "docs/research/profiling/hopper-20261225"
)


def archived(name):
    return json.loads((ARCHIVE / (name + ".json")).read_text())


def stage(root, data):
    folder = root / f"results-{data['job_id']}"
    folder.mkdir()
    (folder / "verified").touch()
    exp = data["experiment"]
    target = data.get("capture_job", data.get("crop", data.get("atoms", "full")))
    (root / "id").write_text(str(data["job_id"]) + "\n")
    (root / "selection").write_text(f"{exp} {target} worker-23\n")
    (root / "job.log").write_text(
        "PRIVATE\nNVIDIA H100 80GB HBM3, 580.173.02, 700.00 W\n"
    )
    names = ["pyproject.toml", "openfold3/__init__.py", "scripts/openbind/turbo.py"]
    names.extend(
        "scripts/openbind/profiling/" + n
        for n in ["hopper.sbatch", *checks.SOURCES[exp].split()]
    )
    manifest = root / "hopper.sha256"
    with manifest.open("w") as stream:
        for name in names:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.name in (
                "check_head_projection.py",
                "head_projection.py",
                "check_projection_gate.py",
                "projection_power.py",
                "check_compile_restart.py",
                "check_bias_layout.py",
                "check_bias_adds.py",
                "check_bias_out.py",
                "check_bias_sdpa.py",
                "check_gate_bf16.py",
                "check_residual_bf16.py",
                "check_transition_tiles.py",
                "check_bmm_pack.py",
                "check_shape_power.py",
                "check_shape_sustain.py",
            ):
                path.write_bytes(Path(__file__).with_name(path.name).read_bytes())
            else:
                path.write_text("PRIVATE " + name)
            stream.write(
                hashlib.sha256(path.read_bytes()).hexdigest() + "  " + name + "\n"
            )
    if exp in ("pair-norm", "pair-bf16", "pair-grad"):
        (folder / "input.sha256").write_text(data["input_sha256"] + "\n")
        rows = data["records"]
    elif exp in (
        "shadow-delta",
        "sr-bound",
        "sr-banks",
        "sr-stats",
        "tpf-replay-cache",
        "tpf-pv",
        "tpf-dkv",
        "tpf-joint",
    ):
        (folder / "input.sha256").write_text(data["input_sha256"] + "\n")
        metadata = {"job_id", "capture_job", "experiment", "manifest_sha256"}
        rows = [{k: v for k, v in data.items() if k not in metadata}]
    else:
        rows = data["records"]
    # The standalone replay reader requires one complete JSON document.
    prefix = "" if exp == "tpf-replay-cache" else "PRIVATE\n"
    (folder / "check.log").write_text(prefix + "\n".join(map(json.dumps, rows)))
    return folder


def full(ema, *, clipping=False):
    device = dict(torch=checks.TORCH, device=checks.GPU, parameters=4147)
    if ema:
        header = dict(
            scope="EMA parity",
            device="cuda",
            exact=True,
            mixed_buffers=True,
            subsets=True,
            restoration=True,
        )
        info = dict(
            **device,
            scope="synthetic OpenFold3 EMA.update",
            state_fields=4890,
            state_bytes=10**9,
            chunks=41,
            max_chunk_bytes=10**7,
        )
        experiment, arm = "ema-foreach", "foreach"
        stats = dict(pairs=6, median_paired_speedup=2.0, exact=True)
    elif clipping:
        header = dict(toy_cases=8, optimizer_exact=True)
        info = dict(
            **device,
            scope="clip_and_accumulate plus reset_accumulator",
            elements=368293788,
            sparse=243,
            clip=10.0,
            exact=True,
        )
        experiment, arm = "grad-foreach", "foreach"
        stats = dict(pairs=8, median_saved_ms=3.0)
    else:
        header = dict(toy_cases=8, optimizer_exact=True)
        info = dict(
            **device,
            scope="sync_and_average_grads without transport",
            runs=3,
            sparse=10,
            exact=True,
        )
        experiment, arm = "grad-runs", "runs"
        stats = dict(pairs=8, median_saved_ms=3.0)
    stats["median_wall_ms"] = {"stock": 6.0, arm: 3.0}
    rows = [header, info]
    for i in range(stats["pairs"] + 2):
        order = ["stock", arm][:: 1 if i % 2 == 0 else -1]
        rows.append(
            dict(
                order=order,
                warmup=i < 2,
                wall_ms=stats["median_wall_ms"],
                extra_peak_mib=dict.fromkeys(order, 0.0),
                **(dict(exact=True, speedup=2.0) if ema else {}),
                **(dict(disabled=243 if (i // 2) % 2 else 0) if clipping else {}),
            )
        )
    return dict(job_id=99, experiment=experiment, records=[*rows, stats])


def denoise():
    rows = [
        dict(
            scope=(
                "synthetic SampleDiffusion.forward, fresh denoiser capture per rollout"
            ),
            tokens=384,
            blocks=24,
            steps=20,
            matmul="high",
            simulated=False,
            device=checks.GPU,
            torch=checks.TORCH,
        )
    ]
    times = dict(stock=6.0, token=4.0, token_gather=2.0, denoise=3.0)
    for i, j in enumerate([None, None, 0, 2, 1, 3, 2, 0, 3, 1]):
        arms = list(times)
        order = ["stock", "repeat", *arms[1:]] if j is None else arms[j:] + arms[:j]
        rows.append(
            dict(
                seed=42 + i,
                atoms=1000 + i % 2,
                order=order,
                timed=i >= 2,
                rng_equal=True,
                relative_l2={a: 0.002 for a in order if a != "stock"},
                wall_ms={a: times.get(a, 6.0) for a in order},
                capture_host_ms=1.0,
                extra_peak_mib=dict.fromkeys(order, 1.0),
            )
        )
    rows.append(
        dict(
            median_wall_ms=times,
            median_capture_host_ms=1.0,
            median_paired_savings_vs_token_ms=dict(token_gather=2.0, denoise=1.0),
            denoise_wins_vs_token=8,
            denoise_wins_vs_token_gather=0,
        )
    )
    return dict(job_id=99, experiment="denoise-graph", crop=384, records=rows)


def bounded_sr():
    from scripts.openbind.profiling import tpf_tune_sr as sr

    timing = dict(
        warmup_trios=4,
        orders=list(map(list, sr.ORDERS)) * 4,
        columns_ms=["forward", "backward", "total"],
        samples_ms={arm: [[1.0, 3.0, 4.0] for _ in range(24)] for arm in sr.ARMS},
        median_ms={arm: [1.0, 3.0, 4.0] for arm in sr.ARMS},
        median_paired_speedup=dict(
            bounded_vs_wheel=[1.0] * 3, bounded_vs_stock=[1.0] * 3
        ),
    )
    return dict(
        job_id=99,
        experiment="sr-bound",
        capture_job=8192,
        input_sha256=checks.CAPTURES[8192][1],
        crop=640,
        step=236,
        tpf="0.1.3.post1",
        torch=checks.TORCH,
        gpu=checks.GPU,
        exact_bitwise_parity=list(sr.LABELS),
        sr_dispatch_verified=list(sr.ARMS),
        build=dict(
            arch="sm_90a",
            nvcc="12.8.93",
            cxx11_abi=True,
            source_sha256=dict(stock=sr.STOCK, bounded=sr.BOUNDED),
            binary_sha256=dict(wheel=sr.WHEEL, stock="1" * 64, bounded="2" * 64),
        ),
        timings=timing,
    )


def bank_sr():
    data = json.loads(json.dumps(bounded_sr()).replace("bounded", "banks"))
    data.update(
        experiment="sr-banks",
        crop=768,
        capture_job=8138,
        input_sha256=checks.CAPTURES[8138][1],
        rng_unchanged=True,
        scratch_words=[65, 68],
    )
    digest = "813e89ea402699ea971c3bb81333bc6eb64edb6c5b4d8e738430acb8e998af39"
    data["build"]["source_sha256"]["banks"] = digest
    return data


def pair_dispatch():
    return dict(
        job_id=1003,
        experiment="pair-dispatch",
        records=[
            dict(
                tokens=n,
                transposed=t,
                dtype=d,
                relative_l2=[1e-6, 1e-6, 1e-6, 0.0],
                checkpoint_calls=2,
                recycle_exact=True,
            )
            for n in (384, 640, 768)
            for d in ("torch.float32", "torch.bfloat16")
            for t in (False, True)
        ],
    )


def loss_compile(atoms):
    """Independent timing fixture with slow warmups and unequal paired deltas."""
    rows = [
        dict(
            scope="synthetic dynamic chunk",
            device="NVIDIA H100 80GB HBM3",
            torch="2.10.0+cu128",
            atoms=atoms,
            samples=32,
            chunk=2,
            fallbacks=True,
            backend="inductor",
        )
    ]
    parity = dict(
        stock_exact=True,
        rng_equal=True,
        calls=32,
        graphs=1,
        loss_max_abs=1e-5,
        grad_max_abs=1e-7,
        loss_l2=1e-6,
        grad_l2=0.0,
        within_tolerance=True,
    )
    arms = ("stock2", "reuse2", "compiled2")
    for order, stock, reuse, compiled in (
        ("012", 100, 200, 300),
        ("210", 150, 250, 350),
        ("012", 10, 6, 4),
        ("021", 12, 11, 5),
        ("102", 20, 9, 6),
        ("120", 15, 14, 2),
        ("201", 17, 20, 13),
        ("210", 8, 10, 9),
    ):
        times = dict(
            stock2=float(stock), reuse2=float(reuse), compiled2=float(compiled)
        )
        rows.append(
            dict(
                order=[arms[int(i)] for i in order],
                warmup=len(rows) <= 2,
                forward_ms={k: v / 4 for k, v in times.items()},
                backward_ms={k: v * 3 / 4 for k, v in times.items()},
                wall_ms=times,
                extra_peak_mib={k: v * 2 for k, v in times.items()},
                **parity,
            )
        )
    rows.append(dict(probe_atoms=atoms - 37, masked=False, **parity))
    rows.append(
        dict(
            parity,
            probe_atoms=73,
            masked=True,
            loss_max_abs=0.0,
            grad_max_abs=0.0,
            loss_l2=0.0,
        )
    )
    rows.append(
        dict(
            pairs=6,
            median_forward_ms=dict(stock2=3.375, reuse2=2.625, compiled2=1.375),
            median_backward_ms=dict(stock2=10.125, reuse2=7.875, compiled2=4.125),
            median_wall_ms=dict(stock2=13.5, reuse2=10.5, compiled2=5.5),
            median_extra_peak_mib=dict(stock2=27.0, reuse2=21.0, compiled2=11.0),
            median_vs_stock_ms=6.5,
            median_vs_reuse_ms=4.5,
            within_tolerance=True,
        )
    )
    return dict(job_id=99, experiment="loss-compile", atoms=atoms, records=rows)


def pair_norm(job=8180, *, bf16=False, grad=False):
    n, norm, digest = checks.NORM_CAPTURES[job]
    times = dict(
        native=dict(forward_ms=2, backward_ms=1, total_ms=3),
        fused=dict(forward_ms=1, backward_ms=1, total_ms=2),
    )
    errors = dict(output=1e-6, input=1e-6, weight=1e-6, bias=0)
    if bf16:
        times = dict(
            cast=dict(no_grad_ms=1.8, **times["native"]),
            direct=dict(no_grad_ms=0.9, **times["fused"]),
        )
        if grad:
            times = dict(direct=times["cast"], grad=times["direct"])
            errors["output"] = 0
    rows = []
    for i, swap in enumerate((0, 1, 1)):
        stride = [n * n * 128, n * 128, 128, 1]
        if swap:
            stride[1], stride[2] = stride[2], stride[1]
        rows.append(
            dict(
                tokens=n,
                transposed=swap,
                step=236,
                grad_norm=norm,
                eps=1e-5,
                amp=0,
                shape=[1, n, n, 128],
                stride=stride,
                grad_stride=rows[0]["stride"] if i == 2 else stride,
                capture_input_grad=0,
                capture_exact=1,
                inputs_unchanged=1,
                rng_unchanged=1,
                repeat_exact=dict(native=1, fused=1),
                relative_l2=errors.copy(),
                max_abs=errors.copy(),
                warmup=4,
                pairs=20,
                samples=[dict(first=i % 2, **times) for i in range(20)],
                medians=times,
                median_paired_speedup=1.5,
            )
        )
    if bf16:
        for row in rows:
            row.update(
                public_bf16=1,
                no_grad_exact=1,
                input_roundtrip=1,
                grad_roundtrip=0,
                repeat_exact=dict.fromkeys(times, 1),
                bitwise=dict(output=int(grad), input=0, weight=0, bias=1),
            )
            if grad:
                row.update(grad_roundtrip=1, within_tolerance=True)
    return dict(
        job_id=1002,
        experiment="pair-grad" if grad else "pair-bf16" if bf16 else "pair-norm",
        capture_job=job,
        input_sha256=digest,
        crop=n,
        records=rows,
    )


def group_index():
    arms = ["stock", "candidate"]
    times = {"stock": 12.0, "candidate": 8.0}
    return dict(
        experiment="group-index",
        job_id=1001,
        crop=384,
        records=[
            dict(
                scope="synthetic group indexing",
                tokens=384,
                device=checks.GPU,
                torch=checks.TORCH,
                simulated=False,
                layout=layout,
                rows=4416,
                multiple_choices=96,
                exact=True,
                inputs_unchanged=True,
                rng_equal=True,
                dispatch=dict(helper=2, fallback=0 if layout == "sorted" else 2),
                samples=[
                    dict(
                        warmup=i < 2,
                        order=arms if i % 2 == 0 else arms[::-1],
                        wall_ms=times,
                    )
                    for i in range(10)
                ],
                median_wall_ms=times,
                median_paired_speedup=1.5,
                median_saved_ms=4.0,
            )
            for layout in ("sorted", "unsorted")
        ],
    )


def pair_swiglu():
    arms = ["native", "fused"]
    fields = [
        "output",
        "input",
        "layer_norm.weight",
        "layer_norm.bias",
        "swiglu.linear_a.weight",
        "swiglu.linear_b.weight",
        "linear_out.weight",
    ]
    rows = []
    for dtype in ("float32", "bfloat16"):
        rows.append(
            dict(
                tokens=640,
                scope="checkpointed pair SwiGLU",
                device=checks.GPU,
                torch=checks.TORCH,
                input_dtype=dtype,
                matmul="high",
                simulated=False,
                autocast="bfloat16",
                dispatch=dict(native=0, fused=2),
                masked_zero=True,
                inputs_unchanged=True,
                exact=False,
                within_tolerance=True,
                limit=0.02,
                native_repeat_l2=dict.fromkeys(fields, 0.0),
                relative_l2=dict.fromkeys(fields, 0.005),
                max_abs=dict.fromkeys(fields, 0.01),
                samples=[
                    dict(
                        order=arms if i % 2 == 0 else arms[::-1],
                        warmup=i < 4,
                        wall_ms=dict(native=4.0, fused=2.0),
                        extra_peak_mib=dict(native=8.0, fused=6.0),
                    )
                    for i in range(24)
                ],
                median_wall_ms=dict(native=4.0, fused=2.0),
                max_extra_peak_mib=dict(native=8.0, fused=6.0),
                median_paired_speedup=2.0,
            )
        )
    return dict(job_id=99, experiment="pair-swiglu", crop=640, records=rows)


class TestHopperChecks(unittest.TestCase):
    def test_pair_dispatch(self):
        rows = pair_dispatch()["records"]
        checks.records(rows, "pair-dispatch", None)
        for wrong in (
            rows[1:],
            rows[::-1],
            rows + rows,
            [dict(rows[0], checkpoint_calls=1), *rows[1:]],
            [dict(rows[0], relative_l2=[0, 0, 0, 0.002]), *rows[1:]],
            [dict(rows[0], recycle_exact=1), *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                checks.records(wrong, "pair-dispatch", None)

    def test_norm(self):
        for job, (n, _, digest) in checks.NORM_CAPTURES.items():
            data = pair_norm(job)
            rows = data["records"]
            self.assertEqual(checks.pair_norm(rows, job, digest), n)
            with self.assertRaises(ValueError):
                checks.pair_norm(rows, job, "0" * 64)
            with self.assertRaises(ValueError):
                checks.pair_norm(rows[::-1], job, digest)
            with self.assertRaises(ValueError):
                checks.pair_norm(rows[:2], job, digest)
            with self.assertRaises(ValueError):
                checks.pair_norm([*rows[:2], rows[1]], job, digest)
            for key, bad in (
                ("grad_norm", 0),
                ("median_paired_speedup", 2),
                ("step", 237),
                ("capture_input_grad", 1),
                ("stride", rows[1]["stride"]),
                ("override", 1),
            ):
                with self.assertRaises(ValueError):
                    checks.pair_norm([{**rows[0], key: bad}, *rows[1:]], job, digest)
            rows[0]["samples"][0]["native"]["total_ms"] = 8
            with self.assertRaises(ValueError):
                checks.pair_norm(rows, job, digest)

    def test_group_index(self):
        rows = group_index()["records"]
        checks.group_index(rows, 384)
        for key, value in (
            ("rng_equal", False),
            ("dispatch", {"helper": 2, "fallback": 0}),
            ("exact", 1),
            ("median_paired_speedup", 1.4),
            ("median_saved_ms", 4.1),
            ("private", "unrecognized"),
        ):
            with self.assertRaises(ValueError):
                checks.group_index([rows[0], {**rows[1], key: value}], 384)
        rows[0]["samples"][3]["warmup"] = True
        with self.assertRaises(ValueError):
            checks.group_index(rows, 384)

    def test_swiglu_guard(self):
        rows = pair_swiglu()["records"]
        rows[1]["relative_l2"]["input"] = 0.03
        with self.assertRaises(ValueError):
            checks.pair_swiglu(rows, 640)
        rows[1]["within_tolerance"] = False
        checks.pair_swiglu(rows, 640)
        for key, value in (
            ("input_dtype", "float32"),
            ("median_paired_speedup", 1.5),
            ("exact", True),
            ("simulated", True),
        ):
            with self.subTest(key), self.assertRaises(ValueError):
                checks.pair_swiglu([rows[0], {**rows[1], key: value}], 640)

    def test_bounded_sr(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = bounded_sr()
            folder = stage(Path(tmp), data)
            log = folder / "check.log"
            original = log.read_text()
            for old, new in (
                ("12.8.93", "private"),
                ("dbias", "dQ"),
                ("4.0", "9.0"),
                ("1" * 64, "2" * 64),
                ("1.0, 1.0", "1.0, 1.2"),
            ):
                self.assertIn(old, original)
                log.write_text(original.replace(old, new, 1))
                with self.assertRaises(ValueError):
                    checks.extract(folder)

    def test_sr_banks(self):
        from scripts.openbind.profiling import tpf_tune_sr as sr

        data = bank_sr()
        digest = data["build"]["source_sha256"]["banks"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = stage(Path(tmp), data)
            receipt = checks.extract(folder)
            del receipt["manifest_sha256"]
            self.assertEqual(receipt, data)
            log = folder / "check.log"
            original = log.read_text()
            for old, new in (
                (digest, sr.BOUNDED),
                ("[65, 68]", "[65, 66]"),
                ("true", "false"),
                ('"rng_unchanged": true', '"rng_unchanged": 1'),
                ('"stock", "banks"', '"banks", "stock"'),
                ('"banks_vs_wheel"', '"bounded_vs_wheel"'),
                ("1.0, 3.0, 4.0", "1.0, 3.0, 4.5"),
            ):
                self.assertIn(old, original)
                log.write_text(original.replace(old, new, 1))
                with self.subTest(old), self.assertRaises(ValueError):
                    checks.extract(folder)
            log.write_text(original)
            (folder / "input.sha256").write_text(checks.CAPTURES[8192][1])
            with self.assertRaises(ValueError):
                checks.extract(folder)

    def test_loss_reuse(self):
        for atoms in (4401, 14388):
            for index, key, invalid in [
                (0, "atoms", 55),
                (3, "warmup", True),
                (5, "exact", False),
                (7, "rng_equal", False),
                (9, "median_saved_ms", 0),
            ]:
                data = archived(f"loss-reuse-{atoms}")["records"]
                data[index][key] = invalid
                with self.assertRaises(ValueError):
                    checks.loss_reuse(data, atoms)

    def test_loss_compile(self):
        self.assertEqual(
            checks.SOURCES["loss-compile"],
            "check_loss_compile.py check_loss_reuse.py loss-reuse.patch",
        )
        rows = loss_compile(4401)["records"]
        for wrong in (rows[:-1], rows + rows, [*rows[:9], rows[10], rows[9], rows[-1]]):
            with self.assertRaises(ValueError):
                checks.loss_compile(wrong, 4401)
        for atoms in (384, 14388):
            with self.assertRaises(ValueError):
                checks.loss_compile(rows, atoms)
        for i, fields in (
            (0, dict(backend="eager")),
            (0, dict(fallbacks=1)),
            (1, dict(order=rows[2]["order"])),
            (2, dict(warmup=False)),
            (3, dict(order=rows[4]["order"])),
            (4, dict(warmup=True)),
            (5, dict(rng_equal=False)),
            (6, dict(calls=31)),
            (7, dict(graphs=True)),
            (8, dict(stock_exact=False)),
            (9, dict(probe_atoms=4401)),
            (9, dict(graphs=2)),
            (9, dict(loss_max_abs=float("inf"))),
            (9, dict(grad_l2=float("nan"))),
            (9, dict(loss_l2=-1e-9)),
            (9, dict(grad_max_abs=0)),
            (9, dict(within_tolerance=1)),
            (10, dict(masked=False)),
            (10, dict(grad_l2=1e-12)),
            (10, dict(private="PRIVATE")),
            (11, dict(pairs=8)),
            (11, dict(median_vs_stock_ms=8.0)),
            (11, dict(median_vs_reuse_ms=5.0)),
            (11, dict(within_tolerance=False)),
        ):
            with self.subTest(row=i, fields=fields), self.assertRaises(ValueError):
                changed = rows.copy()
                changed[i] = dict(rows[i], **fields)
                checks.loss_compile(changed, 4401)
        for metric in ("forward_ms", "backward_ms", "wall_ms", "extra_peak_mib"):
            with self.subTest(metric=metric):
                changed = loss_compile(4401)["records"]
                changed[-1][f"median_{metric}"]["compiled2"] += 1
                with self.assertRaises(ValueError):
                    checks.loss_compile(changed, 4401)
                changed = loss_compile(4401)["records"]
                changed[1][metric]["stock2"] = -1 if metric == "extra_peak_mib" else 1.0
                with self.assertRaises(ValueError):
                    checks.loss_compile(changed, 4401)

    def test_loss_compile_preserves_diagnostic_failures(self):
        for i, key in (
            (1, "loss_max_abs"),
            (2, "grad_max_abs"),
            (7, "loss_l2"),
            (9, "grad_l2"),
        ):
            with self.subTest(row=i, key=key):
                rows = loss_compile(14388)["records"]
                rows[i][key] = 1.01e-5
                with self.assertRaises(ValueError):
                    checks.loss_compile(rows, 14388)
                rows[i]["within_tolerance"] = False
                with self.assertRaises(ValueError):
                    checks.loss_compile(rows, 14388)
                rows[-1]["within_tolerance"] = False
                checks.loss_compile(rows, 14388)

    def test_bf16_replay_checks_all_outputs(self):
        report = pair_norm(8181, bf16=True)
        args = (report["records"], 8181, report["input_sha256"])
        self.assertEqual(checks.pair_norm(*args, bf16=True), 768)
        with self.assertRaises(ValueError):
            checks.pair_norm(*args)
        report["records"][2]["bitwise"]["output"] = 1
        with self.assertRaises(ValueError):
            checks.pair_norm(*args, bf16=True)

    def test_backward_replay_drift_and_roundtrip(self):
        for key in ("input", "weight", "bias"):
            report = pair_norm(8181, bf16=True, grad=True)
            rows = report["records"]
            args = (rows, 8181, report["input_sha256"])
            rows[0]["relative_l2"][key] = 1.01e-4 if key == "input" else 1.01e-5
            rows[0]["bitwise"][key] = 0
            with self.assertRaises(ValueError):
                checks.pair_norm(*args, bf16=True, grad=True)
            rows[0]["within_tolerance"] = False
            self.assertEqual(checks.pair_norm(*args, bf16=True, grad=True), 768)
            rows[1]["grad_roundtrip"] = 0
            with self.assertRaises(ValueError):
                checks.pair_norm(*args, bf16=True, grad=True)

    def test_roundtrip(self):
        cases = [
            full(True),
            full(False),
            full(False, clipping=True),
            denoise(),
            dict(
                job_id=107,
                experiment="compile-restart",
                atoms=4401,
                records=[restart_sample()],
            ),
            dict(
                job_id=108,
                experiment="projection-gate",
                crop=768,
                records=[projection_sample()],
            ),
            dict(
                job_id=109,
                experiment="head-projection",
                crop=768,
                records=[head_sample()],
            ),
            loss_compile(4401),
            loss_compile(14388),
            bounded_sr(),
            bank_sr(),
            group_index(),
            pair_norm(),
            pair_norm(bf16=True),
            pair_norm(bf16=True, grad=True),
            pair_dispatch(),
            pair_swiglu(),
            dict(job_id=102, experiment="shape-power", records=[shape_power_sample()]),
            dict(
                job_id=103, experiment="shape-sustain", records=[shape_sustain_sample()]
            ),
            dict(job_id=106, experiment="gate-bf16", crop=768, records=[gate_sample()]),
            dict(
                job_id=99,
                experiment="residual-bf16",
                crop=768,
                records=[residual_sample()],
            ),
            dict(
                job_id=104,
                experiment="bmm-pack",
                crop=768,
                records=[pack_sample()],
            ),
            dict(
                job_id=100,
                experiment="transition-tiles",
                crop=768,
                records=[tiled_sample()],
            ),
            dict(
                job_id=101,
                experiment="transition-sweep",
                crop=768,
                records=[tiled_sample(sweep=True)],
            ),
            dict(
                job_id=99,
                experiment="pair-groups",
                crop=384,
                records=[pair_group_sample()],
            ),
            dict(
                job_id=99,
                experiment="bias-layout",
                crop=768,
                records=[bias_layout_sample()],
            ),
            dict(
                job_id=99,
                experiment="bias-out",
                crop=768,
                records=[bias_out_sample()],
            ),
            dict(
                job_id=99,
                experiment="bias-adds",
                crop=768,
                records=[bias_adds_sample()],
            ),
            dict(
                job_id=99,
                experiment="bias-sdpa",
                crop=768,
                records=[sdpa_sample()],
            ),
        ]
        amp = archived("rollout-replay-384")
        amp["experiment"] = "rollout-amp"
        amp["records"][0]["scope"] += ", CUDA BF16 then FP32 autocast"
        cases.append(amp)
        nested = denoise()
        nested["experiment"] = "denoise-amp"
        nested["records"][0]["scope"] += ", CUDA BF16 then FP32 autocast"
        cases.append(nested)
        cases.append(
            dict(job_id=116, experiment="tpf-pv", capture_job=8138, **pv_sample())
        )
        cases.append(
            dict(job_id=118, experiment="tpf-joint", capture_job=8138, **joint_sample())
        )
        from scripts.openbind.profiling.test_tpf_joint_build import (
            example as build_sample,
        )

        record = build_sample()
        cases.append(
            dict(job_id=119, experiment="tpf-joint-build", crop=768, records=[record])
        )
        cases.append(
            dict(job_id=117, experiment="tpf-dkv", capture_job=8138, **dkv_sample())
        )
        cases.extend(
            result
            for p in ARCHIVE.glob("*.json")
            if not p.name.endswith("-smoke.json")
            if isinstance(result := archived(p.stem), dict)
            and result.get("experiment") in checks.SOURCES
        )
        self.assertTrue(set(checks.SOURCES) <= {d["experiment"] for d in cases})
        for data in cases:
            with self.subTest(data["experiment"]), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                reader = (
                    tpf_replay_cache
                    if data["experiment"] == "tpf-replay-cache"
                    else checks
                )
                actual = reader.extract(stage(root, data))
                digest = hashlib.sha256(
                    (root / "hopper.sha256").read_bytes()
                ).hexdigest()
                self.assertEqual(actual, dict(data, manifest_sha256=digest))
                for text in ("PRIVATE", "worker-23", tmp):
                    self.assertNotIn(text, json.dumps(actual))

    def test_staged_validation(self):
        cases = [("bias-layout", n, bias_layout_sample(n)) for n in (384, 640, 768)]
        cases.append(("bias-sdpa", 768, sdpa_sample()))
        cases.append(("bias-adds", 768, bias_adds_sample()))
        cases.append(("bias-out", 768, bias_out_sample()))
        cases.append(("compile-restart", None, restart_sample()))
        cases.append(("projection-gate", 768, projection_sample()))
        cases.append(("head-projection", 768, head_sample()))
        cases.append(("gate-bf16", 768, gate_sample()))
        cases.append(("residual-bf16", 768, residual_sample()))
        cases.append(("transition-tiles", 768, tiled_sample()))
        cases.append(("bmm-pack", 768, pack_sample()))
        cases.append(("transition-sweep", 768, tiled_sample(sweep=True)))
        cases.append(("shape-power", None, shape_power_sample()))
        cases.append(("shape-sustain", None, shape_sustain_sample()))
        for experiment, crop, sample in cases:
            with (
                self.subTest(experiment, crop=crop),
                tempfile.TemporaryDirectory() as tmp,
            ):
                data = dict(
                    job_id=99,
                    experiment=experiment,
                    records=[sample],
                )
                if crop is not None:
                    data["crop"] = crop
                if experiment == "compile-restart":
                    data["atoms"] = 4401
                folder = stage(Path(tmp), data)
                expected = checks.extract(folder)
                # The login-side extractor has only the staged files and stdlib.
                result = subprocess.run(
                    [sys.executable, "-B", "-S", "-", folder.name],
                    cwd=tmp,
                    env={"PYTHONPATH": tmp},
                    capture_output=True,
                    input=Path(checks.__file__).read_bytes(),
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout), expected)

    def test_bias_adds_requires_single_record_at_768(self):
        row = bias_adds_sample()
        for crop, rows in ((384, [row]), (768, []), (768, [row, row])):
            with (
                self.subTest(crop=crop, count=len(rows)),
                self.assertRaises(ValueError),
            ):
                checks.records(rows, "bias-adds", crop)

    def test_bias_layout_reject_invalid(self):
        row = bias_layout_sample()
        for crop, rows in (
            (768, []),
            (768, [row, row]),
            (128, [row]),
            (640, [row]),
            (768, [dict(row, path="PRIVATE")]),
        ):
            with (
                self.subTest(crop=crop, count=len(rows)),
                self.assertRaises(ValueError),
            ):
                checks.records(rows, "bias-layout", crop)

    def test_sdpa_reject_invalid(self):
        row = sdpa_sample()
        for crop, rows in (
            (768, []),
            (768, [row, row]),
            (640, [row]),
            (768, [dict(row, path="PRIVATE")]),
            (768, [bias_layout_sample()]),
        ):
            with self.subTest(crop=crop), self.assertRaises(ValueError):
                checks.records(rows, "bias-sdpa", crop)

    def test_residual_reject_invalid(self):
        row = residual_sample()
        for crop, rows in (
            (768, []),
            (768, [row, row]),
            (640, [row]),
            (768, [dict(row, path="PRIVATE")]),
        ):
            with self.subTest(crop=crop), self.assertRaises(ValueError):
                checks.records(rows, "residual-bf16", crop)

    def test_pack_scope(self):
        for rows, n in [([], 768), ([pack_sample()] * 2, 768), ([pack_sample()], 384)]:
            with self.assertRaises(ValueError):
                checks.records(rows, "bmm-pack", n)

    def test_transition_tiles_reject_invalid(self):
        sample = tiled_sample()
        with self.assertRaises(ValueError):
            checks.records([sample], "transition-sweep", 768)
        with self.assertRaises(ValueError):
            checks.records([tiled_sample(sweep=True)], "transition-tiles", 768)
        for n, rows in ((640, [sample]), (768, []), (768, [sample, sample])):
            with self.subTest(n=n), self.assertRaises(ValueError):
                checks.records(rows, "transition-tiles", n)

    def test_stage_integrity(self):
        for name, invalid in (
            ("verified", None),
            ("../id", "99"),
            ("input.sha256", "a" * 64),
            ("../selection", "shadow-delta 8192 worker-23"),
            ("../selection", "shadow-delta 8137 PRIVATE"),
            ("../job.log", "PRIVATE"),
            ("../pyproject.toml", "tampered"),
            ("../hopper.sha256", ""),
            ("../scripts/openbind/profiling/hopper.sbatch", ""),
        ):
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                folder = stage(Path(tmp), archived("shadow-delta-384"))
                path = folder / name
                if invalid is None:
                    path.unlink()
                else:
                    path.write_text(invalid)
                with self.assertRaises(ValueError):
                    checks.extract(folder)

    def test_reject_incomplete_or_invalid(self):
        for study, index, fields in (
            ("packed-qkv", -1, dict(starting=True)),
            ("rollout-bias", 2, dict(rng_equal=False)),
            ("rollout-bias", 4, dict(relative_l2=float("nan"))),
            ("rollout-graph", -1, dict(setup_break_even_rollouts=1.0)),
            ("rollout-graph", 3, dict(batch=True)),
            ("rollout-replay", 0, dict(torch="/PRIVATE")),
            ("rollout-replay", 8, dict(order=["graph", "stock"])),
            ("rollout-replay", 9, dict(speedup=1.0)),
            ("rollout-replay", 16, dict(pairs=1)),
        ):
            with self.subTest(study, fields=fields):
                rows = archived(study + "-384")["records"]
                rows[index].update(fields)
                with self.assertRaises(ValueError):
                    checks.records(rows, study, 384)
        for case in (full(True), full(False), full(False, clipping=True), denoise()):
            rows = case["records"]
            rows[-1]["median_wall_ms"]["stock"] = -1.0
            with self.assertRaises(ValueError):
                checks.records(rows, case["experiment"], case.get("crop"))
            with self.assertRaises(ValueError):
                checks.records(rows[:-1], case["experiment"], case.get("crop"))

    def test_bad_events(self):
        for mutate in (
            lambda t: t["samples_ms"]["stock"].pop(),
            lambda t: t["samples_ms"]["specialized"][0].__setitem__(2, 0.1),
            lambda t: t["median_ms"]["stock"].__setitem__(0, 1.0),
            lambda t: t.update(path="PRIVATE"),
        ):
            data = archived("shadow-delta-384")
            mutate(data["timings"]["attention"])
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                checks.extract(stage(Path(tmp), data))

    def test_stdin_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = stage(Path(tmp), archived("rollout-bias-384"))

            def run():
                return subprocess.run(
                    [sys.executable, "-B", "-", folder.name],
                    cwd=tmp,
                    capture_output=True,
                    input=Path(checks.__file__).read_bytes(),
                    check=False,
                )

            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["experiment"], "rollout-bias")
            with (folder / "check.log").open("a") as stream:
                stream.write('\n{"PRIVATE":0,"PRIVATE":1}')
            result = run()
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertNotIn(b"PRIVATE", result.stderr)
            self.assertNotIn(tmp.encode(), result.stderr)


if __name__ == "__main__":
    unittest.main()
