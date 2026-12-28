"""Verify diagnostic prefix against the matching CPU audit and original metrics."""

import json
import math
import os
import sys
from pathlib import Path

from scripts.openbind.check_audit import FIELDS, compare, load_audit, require


def read(path, rank):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    require(
        rows[0]["step"] == 200 and all(r["rank"] == rank for r in rows),
        f"Unexpected rank or step in {path}",
    )
    return rows[0], [r for r in rows if r["event"] == "update"]


def phase_runner(config, source, nodes, per_node):
    """Validate the three generated values before comparing every other line."""
    fields = {
        "  output_dir": ("experiment_settings:", source.resolve()),
        "  devices": ("pl_trainer_args:", per_node),
        "  num_nodes": ("pl_trainer_args:", nodes),
    }
    section, seen = None, set()
    for i, line in enumerate(config):
        if line and not line.startswith(" "):
            section = line
        key = line.partition(":")[0]
        if key in fields:
            group, value = fields[key]
            require(
                key not in seen and section == group and line == f"{key}: {value}",
                "Invalid phase runner placement or output",
            )
            seen.add(key)
            config[i] = key
    require(seen == fields.keys(), "Incomplete phase runner settings")
    return config


def phase_receipts(plan, run, reference, attempt, dispatch):
    """Require complete fresh observations and the original compiled route."""
    from scripts.openbind.profiling import suite

    folder = Path(os.environ["PAIR_ROOT"]) / "observations/candidate-phases"
    names = {f"{kind}-{r:05d}.json" for kind in ("gpu", "phase") for r in range(8)}
    require(
        os.getenv("OF3_OUTER_ONLY") == "1"
        and os.getenv("OF3_OBSERVE") == str(folder)
        and not folder.is_symlink()
        and {p.name for p in folder.iterdir()} == names
        and all(
            p.is_file() and not p.is_symlink() and p.stat().st_size
            for p in folder.iterdir()
        )
        and not any(attempt.glob("rank-*/update-checks.json"))
        and not any(attempt.glob("rank-*/pair-layout.json")),
        "Missing phase observations or unexpected smoke instrumentation",
    )
    clean = json.loads((reference / "dispatch.json").read_bytes())
    if "aux_queue_sha256" in plan:
        from scripts.openbind.profiling import aux_queue_clock, rerun

        require(
            rerun.sha(Path(aux_queue_clock.__file__)) == plan["aux_queue_sha256"],
            "Unexpected auxiliary queue validator",
        )
        for rank in range(8):
            aux_queue_clock.validate(
                json.loads((folder / f"phase-{rank:05d}.json").read_bytes())
            )
    if "slot_window_sha256" in plan:
        suite.slot_window_proofs(plan, attempt, run)
    else:
        require(not any(attempt.glob("rank-*/slot-*.json")), "Unexpected slot evidence")
    if "kernel_window_sha256" in plan:
        from scripts.openbind.profiling import kernel_window, rerun

        require(
            rerun.sha(Path(kernel_window.__file__)) == plan["kernel_window_sha256"],
            "Unexpected kernel recording helper",
        )
        kernel_window.reports(attempt)
    else:
        require(not any(attempt.glob("rank-*/window.*")), "Unexpected system trace")
    if "receiver_sha256" in plan:
        from scripts.openbind.profiling import queue_thread, rerun

        require(
            rerun.sha(Path(queue_thread.__file__)) == plan["receiver_sha256"],
            "Unexpected IPC helper",
        )
        queue_thread.prefix_stats(attempt)
    else:
        require(not any(attempt.glob("rank-*/receiver.json")), "Unexpected IPC records")
    require(
        dispatch == clean
        and all(type(dispatch[k]) is type(clean[k]) is int for k in dispatch),
        "Phase dispatch differs from the clean run",
    )
    # The compiled counter has only deterministic fields in non-smoke mode.
    # Validate the full reference without relaxing its 200-update requirement.
    suite.check_chunks(plan, "candidate", clean, reference)
    files = [run / f"chunk-{r:05d}.json" for r in range(8)]
    require(sorted(run.glob("chunk-*.json")) == files, "Missing phase chunk receipts")
    for path in files:
        actual = json.loads(path.read_bytes())
        expected = json.loads((reference / path.name).read_bytes())[:44]
        require(
            not path.is_symlink()
            and actual == expected
            and all(
                type(a[k]) is type(v)
                for a, b in zip(actual, expected, strict=True)
                for k, v in b.items()
            ),
            "Phase chunk coverage or heights differ from the clean run",
        )
    return folder


def stack_optimizer_rows(pairs):
    """Require a complete, independent optimizer comparison on each update."""
    fields = {
        "step",
        "rank",
        "exact",
        "parameters",
        "elements",
        "disabled",
        "missing",
        "clipped",
        "active",
        "reset",
        "samples",
        "reductions",
        "full",
        "zero",
        "sparse",
        "fields",
        "updated",
        "bytes",
    }
    rows = [pair.get("optimizer") for pair in pairs]
    require(
        all(
            type(row) is dict
            and row.keys() == fields
            and all(type(v) is int for v in row.values())
            and row["bytes"] == 2286125420
            and row["full"] <= row["active"] <= row["full"] + row["sparse"]
            for row in rows
        ),
        "Missing or invalid stacked optimizer receipt",
    )
    return rows


run, audit, reference = map(Path, sys.argv[1:])
stop = int(os.environ["STOP"])
require(201 <= stop < 400, "Unexpected prefix length")
expected = load_audit(audit, 2)[0]
world = len(expected)
experiment = None
stack_compile = False
stack_loop = False
stack_index = False
scale = False
norm384 = False
pair_trial = None
check_memory = False
graph_prefix = False
graph_probe = os.getenv("RUN_KEY") == "candidate-nsys"
phase_probe = os.getenv("RUN_KEY") == "candidate-phases"
participation = {}
devices = set()
control_devices = set()
replay_checks = None
if graph_probe or phase_probe or os.getenv("RUN_KEY") == "candidate-smoke":
    from scripts.openbind.profiling import suite

    plan = json.loads((Path(os.environ["PAIR_ROOT"]) / "plan.json").read_text())
    if graph_probe or phase_probe:
        from scripts.openbind.profiling import graph_depth, rerun
        from scripts.openbind.summarize import provenance

        if phase_probe:
            rerun.validate_phase_probe(plan)
        else:
            rerun.validate_graph_probe(plan)
        stage = Path(os.environ["STAGE"])
        attempt = Path(os.environ["ATTEMPT"])
        require(
            world == 8
            and stop == 244
            and os.environ["FIRST"] == "232"
            and os.environ["LAST"] == "238"
            and os.environ["DETAIL_RANK"] == "0"
            and os.environ["MODE"] == plan["jobs"][0][2]
            and os.environ["ARM"] == plan["backend"]
            and os.environ["PARENT"] == "parent-cueq-384-8051"
            and os.environ["OF3_TRAIN_SEED"] == "42"
            and not os.getenv("OF3_REPLAY")
            and audit == stage / ("audit-8050" if phase_probe else "audit-8047")
            and reference
            == stage
            / plan["phase_probe_reference" if phase_probe else "graph_probe_reference"],
            "Wrong eight-rank probe",
        )
        runtime = "runtime-8399.sha256"
        require(
            (run / runtime).read_bytes() == (reference / runtime).read_bytes()
            and (run / runtime).stat().st_size > 0,
            "Unexpected probe runtime",
        )
        compare(expected, reference, 1)
    if phase_probe:
        checkpoint = graph_depth.read(reference / "verified.json")
        require(
            os.getenv("SLURM_JOB_NUM_NODES")
            == os.getenv("OF3_NODES")
            == str(plan["nodes"])
            and os.getenv("OF3_PER_NODE") == str(plan["per_node"])
            and os.getenv("SLURM_NTASKS") == os.getenv("OF3_AUDIT_RANKS") == "8"
            and checkpoint["global_step"] == 400
            and checkpoint["next_epoch"] == 2
            and all(
                rerun.sha(path.parents[1] / "preflight/core") == rerun.PHASE_CORE
                for path in (run, reference)
            ),
            "Wrong phase placement, incomplete reference or changed source",
        )
    elif graph_probe:
        for extension in ("nsys-rep", "sqlite"):
            report = attempt / "rank-0" / f"window.{extension}"
            require(
                list(attempt.glob(f"rank-*/window.{extension}")) == [report]
                and report.stat().st_size > 0,
                "Expected one rank-zero Nsight report and SQLite export",
            )
    else:
        require(plan["case"] == "candidate-smoke" and stop == 205, "Wrong smoke check")
    experiment = plan["experiment"]
    stack_compile = experiment == "stack-compile"
    if {
        "head_verifier_sha256",
        "head_kernel_sha256",
        "head_eligibility_sha256",
        "head_device_sha256",
        "adds_verifier_sha256",
        "adds_control_sha256",
        "adds_kernel_sha256",
        "adds_layout_sha256",
        "gate_trial_sha256",
        "gate_kernel_sha256",
        "gate_observer_sha256",
        "slot_observer_sha256",
        "tpf_joint_sha256",
        "aux_overlap_sha256",
        "residual_trial_sha256",
        "residual_bf16_sha256",
    } & plan.keys():
        from scripts.openbind.profiling import graph_depth, rerun

        root = Path(os.environ["PAIR_ROOT"])
        attempt = Path(os.environ["ATTEMPT"])
        require(
            world == 8
            and os.environ["MODE"] == "markers"
            and os.environ["SLURM_JOB_NUM_NODES"] == "1"
            and os.environ["SLURM_NTASKS"] == "8"
            and audit == Path(os.environ["STAGE"]) / "audit-8050"
            and rerun.sha(root / "candidate.patch") == plan["patch_sha256"],
            "Unexpected replay trial",
        )
        if "head_verifier_sha256" in plan:
            replay_checks = suite.head_proofs(plan, attempt)
        elif "adds_verifier_sha256" in plan:
            suite.adds_proofs(plan, attempt)
        elif "gate_trial_sha256" in plan or "gate_kernel_sha256" in plan:
            replay_checks = suite.gate_trial_proofs(plan, attempt)
        elif "gate_observer_sha256" in plan:
            replay_checks = suite.gate_proofs(plan, attempt)
        elif "tpf_joint_sha256" in plan:
            replay_checks = suite.tpf_joint_proofs(plan, attempt)
        elif "aux_overlap_sha256" in plan:
            suite.aux_overlap_proofs(plan, attempt)
        elif "slot_observer_sha256" in plan:
            replay_checks = suite.slot_proofs(plan, attempt)
        else:
            replay_checks = suite.residual_proofs(plan, attempt)
        graph_depth.sources(root, plan)
    if "bmm_observer_sha256" in plan:
        from scripts.openbind.profiling import bmm_observer, graph_depth, rerun

        rerun.validate_bmm_probe(plan)
        root = Path(os.environ["PAIR_ROOT"])
        attempt = Path(os.environ["ATTEMPT"])
        require(
            world == 8
            and os.environ["MODE"] == "markers"
            and os.environ["SLURM_JOB_NUM_NODES"] == "1"
            and os.environ["SLURM_NTASKS"] == "8"
            and audit == Path(os.environ["STAGE"]) / "audit-8050"
            and rerun.sha(root / "candidate.patch") == plan["patch_sha256"]
            and rerun.sha(Path(bmm_observer.__file__)) == rerun.BMM_OBSERVER,
            "Unexpected BMM layout probe",
        )
        graph_depth.sources(root, plan)
        if "bmm_trial_sha256" in plan:
            suite.bmm_proofs(plan, attempt)
        else:
            probe = attempt / "rank-0/bmm-203.json"
            require(
                list(attempt.glob("rank-*/bmm-*.json")) == [probe]
                and not probe.is_symlink()
                and not probe.parent.is_symlink(),
                "Unexpected layout proof",
            )
            bmm_observer.validate(graph_depth.read(probe), crop=768)
    scale = "stack16" in plan
    if scale:
        from scripts.openbind.profiling import graph_depth, rerun, stack16

        rerun.validate_stack16(plan)
        root = Path(os.environ["PAIR_ROOT"])
        stage = Path(os.environ["STAGE"])
        attempt = Path(os.environ["ATTEMPT"])
        require(
            world == 16
            and plan["case"] == "candidate-smoke"
            and os.environ["SLURM_JOB_NUM_NODES"] == os.environ["OF3_NODES"] == "2"
            and os.environ["SLURM_NTASKS"] == os.environ["OF3_AUDIT_RANKS"] == "16"
            and os.environ["OF3_PER_NODE"] == "8"
            and not os.getenv("OF3_OBSERVE")
            and not os.getenv("OF3_OUTER_ONLY")
            and audit == stage / "audit-8432"
            and reference == stage / rerun.GRAPH_REFERENCE
            and rerun.sha(root / "candidate.patch") == rerun.STACK_PLACEMENT_PATCH
            and sorted(attempt.glob("rank-*/update-checks.json"))
            == [
                attempt / f"rank-{r}/update-checks.json"
                for r in sorted(range(16), key=str)
            ]
            and list(attempt.glob("rank-*/pair-layout.json"))
            == [attempt / "rank-0/pair-layout.json"],
            "Unexpected 16-rank stack probe",
        )
        graph_depth.sources(root, plan)
        stack16.schedule(stage)
    stack_loop = "stack_loop" in plan
    stack_index = "stack_index_check" in plan
    norm384 = "norm384_probe_sha256" in plan
    if norm384:
        from scripts.openbind.profiling import graph_depth, norm384_probe, rerun

        rerun.validate_norm384(plan)
        root = Path(os.environ["PAIR_ROOT"])
        attempt = Path(os.environ["ATTEMPT"])
        stage = Path(os.environ["STAGE"])
        optimizer_files = [
            attempt / f"rank-{r}/optimizer-checks.json" for r in range(8)
        ]
        require(
            world == 8
            and os.environ["SLURM_NTASKS"] == "8"
            and os.environ["SLURM_JOB_NUM_NODES"] == "1"
            and os.environ["PARENT"] == "parent-cueq-384-8051"
            and os.environ["ARM"] == "cueq"
            and os.environ["MODE"] == "markers"
            and audit == stage / "audit-8047"
            and reference == stage / "runs/compare-cueq-384-8053"
            and rerun.sha(root / "candidate.patch") == rerun.NORM384_PATCH
            and rerun.sha(Path(norm384_probe.__file__)) == rerun.NORM384_PROBE_SHA
            and sorted(attempt.glob("rank-*/optimizer-checks.json")) == optimizer_files
            and all(p.is_file() and not p.is_symlink() for p in optimizer_files),
            "Unexpected graph normalization probe",
        )
        graph_depth.sources(root, plan)
    if stack_loop or stack_index:
        from scripts.openbind.profiling import graph_depth, rerun

        if stack_index:
            rerun.validate_stack_index(plan)
            stage = Path(os.environ["STAGE"])
            require(
                audit == stage / "audit-8050"
                and reference == stage / "runs/compare-cueq-768-8058",
                "Wrong ordered indexing reference",
            )
        else:
            rerun.validate_stack_loop(plan)
        root = Path(os.environ["PAIR_ROOT"])
        attempt = Path(os.environ["ATTEMPT"])
        files = [attempt / f"rank-{r}/update-checks.json" for r in range(8)]
        require(
            world == 8
            and os.getenv("OF3_PER_NODE")
            == os.getenv("SLURM_NTASKS")
            == os.getenv("OF3_AUDIT_RANKS")
            == "8"
            and os.getenv("OF3_NODES") == os.getenv("SLURM_JOB_NUM_NODES") == "1"
            and not os.getenv("OF3_OBSERVE")
            and not os.getenv("OF3_OUTER_ONLY")
            and sorted(attempt.glob("rank-*/update-checks.json")) == files
            and all(path.is_file() and not path.is_symlink() for path in files)
            and list(attempt.glob("rank-*/pair-layout.json"))
            == [attempt / "rank-0/pair-layout.json"]
            and rerun.sha(root / "candidate.patch") == plan["patch_sha256"],
            "Wrong stack smoke placement, candidate or receipt set",
        )
    if not phase_probe:
        pair_trial = "pair-grad" if stack_compile else experiment
    graph_prefix = (world == 16 and not scale) or "graph_reference" in plan
    if graph_prefix:
        from scripts.openbind.profiling import rerun

        rerun.validate_graph_prefix(plan)
        stage = Path(os.environ["STAGE"])
        require(
            world == 16
            and os.environ["PARENT"] == "parent-native-384-8433"
            and audit == stage / "audit-8431"
            and reference == stage / rerun.GRAPH_REFERENCE,
            "Wrong 2×8 graph-loop reference",
        )
        verified = json.loads((reference / "verified.json").read_text())
        require(
            verified["global_step"] == 400
            and verified["next_epoch"] == 2
            and verified["sha256"] == rerun.GRAPH_REFERENCE_SHA256,
            "Incomplete graph-loop reference",
        )
        compare(expected, reference, 1)
    if not (phase_probe or scale) and experiment in (
        "pair-norm",
        "pair-bf16",
        "pair-grad",
        "bias-copy",
        "bias-sdpa",
        "loss-compile",
        "stack-compile",
    ):
        from scripts.openbind.profiling import rerun

        audit_id, control_id = rerun.NORM_REFERENCES[plan["crop"]]
        require(
            audit.name == f"audit-{audit_id}"
            and reference.name == f"compare-cueq-{plan['crop']}-{control_id}",
            "Wrong large-crop prefix reference",
        )
    if stack_compile:
        require(
            world == (16 if scale else 8)
            and plan["crop"] == 768
            and os.getenv("MODE") == "markers"
            and os.getenv("ARM") == os.getenv("OF3_TRIANGLE_BACKEND") == "turbo"
            and os.getenv("PARENT")
            == ("parent-native-384-8433" if scale else "parent-cueq-384-8051")
            and os.getenv("OF3_TRAIN_SEED") == "42"
            and os.getenv("RUNTIME") == "8399"
            and os.getenv("TORCHINDUCTOR_COMPILE_THREADS") == "2"
            and not os.getenv("OF3_REPLAY"),
            "Wrong compiled stack configuration",
        )
        if not (phase_probe or scale):
            # The archived cuEq run supplies the smoke input order and schedule only.
            compare(expected, reference, 1)
    check_memory = plan.get("reduce_memory", False)
    if plan.get("shared_prefetch") or experiment == "ckpt-suffix" or check_memory:
        log = (Path(os.environ["ATTEMPT"]) / "job.log").read_text(errors="replace")
        suite.check_prefetch(log, suite.expected_prefetch(plan, "candidate"), world)
        if experiment == "ckpt-suffix":
            suite.check_suffix(log, world)
    dispatch = json.loads((run / "dispatch.json").read_text())
    if stack_loop:
        require(
            all(type(v) is int for v in dispatch.values()),
            "Non-integer stacked dispatch",
        )
    if graph_probe:
        clean = json.loads((reference / "dispatch.json").read_text())
        require(
            all(
                type(dispatch.get(k)) is type(clean.get(k)) is int
                and dispatch[k] == clean[k] == count
                for k, count in (
                    (graph_depth.CLIP, 1),
                    (graph_depth.GRAPH, 20),
                    ("_cueq_triangle_attn", 376),
                    ("_cueq_triangle_mult", 328),
                )
            ),
            "Unexpected graph-loop probe dispatch",
        )
    if graph_prefix or experiment == "loss-compile":
        require(
            dispatch.get("_cueq_triangle_attn") == 376
            and dispatch.get("_cueq_triangle_mult") == 328,
            "Unexpected cuEq prefix dispatch",
        )
    if check_memory:
        cueq = plan["backend"] == "cueq"
        operations = ("_cueq_triangle_attn", "_cueq_triangle_mult")
        require(
            world == 8
            and (plan["nodes"], plan["per_node"]) in ((1, 8), (2, 4))
            and plan["crop"] == 768
            and (
                cueq
                or (
                    plan["backend"] == "native"
                    and (plan["nodes"] == 1 or plan.get("release_first") is True)
                )
            )
            and not (cueq and plan.get("release_first"))
            and plan["train_seed"] == 42
            and experiment == "prefetch-8"
            and reference.name == "compare-cueq-768-8058"
            and audit.name == "audit-8050"
            and all((dispatch.get(k, 0) > 0) == cueq for k in operations)
            and (
                cueq
                or all(
                    dispatch.get(k, 0) > 0
                    for k in ("_attention", "_combine_projections")
                )
            ),
            "Invalid 768 memory diagnostic",
        )
    if phase_probe:
        observations = phase_receipts(plan, run, reference, attempt, dispatch)
    else:
        suite.check_chunks(plan, "candidate", dispatch, run, smoke=True)
    suite.check_hybrid(plan, "candidate", dispatch)
    if pair_trial in ("pair-norm", "pair-bf16", "pair-grad"):
        from scripts.openbind.profiling import pair_layout

        layout = Path(os.environ["ATTEMPT"]) / "rank-0" / "pair-layout.json"
        receipt = json.loads(layout.read_bytes())
        count = pair_layout.validate(receipt, plan["crop"])
        require(count == dispatch[rerun.NORM_CALL], "Incomplete pair layout coverage")
        if pair_trial in rerun.BF16_CALLS:
            bf16 = sum(
                r["count"]
                for r in receipt["records"]
                if r["edge"] == "in"
                and r["site"].endswith(".layer_norm")
                and r["dtype"] == "bfloat16"
            )
            require(
                bf16 == dispatch[rerun.BF16_CALLS[pair_trial]],
                "Incomplete BF16 dispatch",
            )
    suite.check_graph_loop(plan, "candidate", dispatch)
    if norm384:
        norm384_probe.finish(attempt, dispatch)
    for call in plan.get("expected_calls", []):
        require(dispatch.get(call, 0) > 0, "Missing smoke dispatch")
        if call.endswith(":_TokenReplay.run"):
            require(dispatch[call] == 20, "Expected 20 graph replays")
        if call.endswith(":_prepare_lddt_reuse"):
            require(dispatch[call] == 1, "Expected one invariant loss preparation")
for rank in range(world):
    status = Path(os.environ["ATTEMPT"]) / f"rank-{rank}" / "prefix"
    require(int(status.read_text()) == stop, "Prefix did not complete")
    if experiment == "bias-copy":
        from scripts.openbind.profiling import verify_bias_copy

        checks = json.loads(status.with_name("update-checks.json").read_text())
        verify_bias_copy.validate(checks, rank)
    if experiment == "bias-sdpa":
        from scripts.openbind.profiling import rerun

        checks = json.loads(status.with_name("update-checks.json").read_text())
        rerun.sdpa_probe(plan).validate(checks, rank)
    if pair_trial == "pair-grad":
        from scripts.openbind.profiling import verify_pair_grad

        checks = json.loads(status.with_name("update-checks.json").read_text())
        verify_pair_grad.validate(checks, rank)
        require(checks[0]["crop"] == plan["crop"], "Unexpected backward crop")
    if experiment == "group-index":
        from scripts.openbind.profiling import verify_group_index

        checks = json.loads(status.with_name("update-checks.json").read_text())
        verify_group_index.validate(checks, rank)
    optimizer_trial = "grad-loop" if stack_loop else experiment
    if not graph_probe and optimizer_trial in (
        "grad-runs",
        "grad-foreach",
        "ema-foreach",
        "grad-loop",
        "graph-loop",
    ):
        if stack_loop:
            checks = stack_optimizer_rows(checks)
        elif norm384:
            checks = json.loads(optimizer_files[rank].read_text())
        else:
            checks = json.loads(status.with_name("update-checks.json").read_text())
        require(len(checks) == 5, "Incomplete optimizer verification")
        for step, row in enumerate(checks, 201):
            require(
                all(type(value) is int for value in row.values())
                and row["rank"] == rank
                and row["step"] == step
                and row["exact"] == 1,
                "Unverified optimizer update",
            )
            if optimizer_trial in ("grad-foreach", "grad-loop", "graph-loop"):
                require(
                    row["parameters"] == 4147
                    and row["elements"] == 368293788
                    and row["active"] + row["disabled"] + row["missing"] == 4147
                    and row["active"] > 0
                    and row["disabled"] in (0, 243)
                    and row["missing"] >= 0
                    and row["clipped"] in (0, 1)
                    and row["reset"] == 1,
                    "Invalid clipping or reset receipt",
                )
            if optimizer_trial in ("grad-loop", "graph-loop"):
                suite.check_loop_coverage(row, row, row, world)
                counts = row["zero"], row["sparse"], row["full"]
                require(
                    participation.setdefault(step, counts) == counts,
                    "Inconsistent global gradient participation",
                )
    name = f"rank-{rank:05d}.jsonl"
    start, rows = read(run / "metrics" / (name + ".partial"), rank)
    control, ref = read(reference / "metrics" / name, rank)
    if graph_probe or phase_probe:
        if rank == 0:
            # provenance() checks each file against its archived digest.
            settings = []
            for source, info in ((run, start), (reference, control)):
                hashes = provenance(source, info, [info["device_assignment"]])
                config = (source / "runner.yaml").read_text().splitlines()
                if phase_probe:
                    layout = (
                        (plan["nodes"], plan["per_node"]) if source == run else (1, 8)
                    )
                    config = phase_runner(config, source, *layout)
                else:
                    config.remove(f"  output_dir: {source.resolve()}")
                hooks = hashes["instrumentation"] if phase_probe else None
                settings.append((hashes["source"], hashes["data"], hooks, config))
            require(settings[0] == settings[1], "Changed probe inputs or runner")
        backend = "turbo" if phase_probe else None
        require(
            start.get("turbo_backend") == control.get("turbo_backend") == backend
            and "H100" in start["device"]
            and "H100" in control["device"]
            and len(ref) == 200,
            "Unexpected probe reference",
        )
    if phase_probe:
        sample = graph_depth.read(observations / f"gpu-{rank:05d}.json")
        require(
            sample["job"] == os.environ["SLURM_JOB_ID"]
            and all(type(sample[k]) is int for k in ("rank", "local", "node"))
            and sample["rank"] == rank
            and (sample["node"], sample["local"]) == divmod(rank, plan["per_node"])
            and graph_depth.digest(sample["device"])
            and sample["device"] == start["device_assignment"]
            and graph_depth.digest(control["device_assignment"])
            and control["device_assignment"] not in control_devices,
            "Invalid phase observer, trainer or reference assignment",
        )
        control_devices.add(control["device_assignment"])
    elif stack_compile:
        require(
            start.get("turbo_backend") == "turbo"
            and control.get("turbo_backend") is None
            and "H100" in start["device"]
            and "H100" in control["device"],
            "Expected a TurboPairFormer candidate and a cuEq reference on H100",
        )
    if (
        graph_probe
        or graph_prefix
        or experiment == "loss-compile"
        or stack_compile
        or norm384
    ):
        flags = {
            "use_cueq_triangle_kernels": True,
            "use_triton_triangle_kernels": False,
            "use_deepspeed_evo_attention": False,
        }
        require(
            start["event"] == "start"
            and start["epoch"] == 1
            and start["world_size"] == control["world_size"] == world
            and control["requested_backends"]
            == dict(flags, use_cueq_triangle_kernels=not phase_probe)
            and start["requested_backends"]
            == dict(flags, use_cueq_triangle_kernels=not stack_compile)
            and start["precision"] == control["precision"] == "bf16-mixed"
            and start["matmul_precision"] == control["matmul_precision"] == "high"
            and start["diffusion_samples"] == control["diffusion_samples"] == 32
            and start["torch_version"] == control["torch_version"]
            and start["device_assignment"]
            and start["device_assignment"] not in devices,
            f"{'Stack' if stack_compile else 'cuEq'} prefix configuration mismatch",
        )
        devices.add(start["device_assignment"])
    if check_memory:
        require(
            start["world_size"] == control["world_size"] == world
            and start["requested_backends"]
            == {
                "use_cueq_triangle_kernels": cueq,
                "use_triton_triangle_kernels": False,
                "use_deepspeed_evo_attention": False,
            }
            and (
                not cueq or start["requested_backends"] == control["requested_backends"]
            )
            and all(
                start[k] == control[k]
                for k in (
                    "precision",
                    "matmul_precision",
                    "diffusion_samples",
                )
            ),
            "Memory diagnostic configuration mismatch",
        )
    if os.getenv("OF3_REPLAY"):
        for field in (
            "device_assignment",
            "world_size",
            "requested_backends",
            "turbo_backend",
            "precision",
            "matmul_precision",
            "torch_version",
            "diffusion_samples",
        ):
            require(
                start.get(field) == control.get(field),
                f"Replay mismatch: {field}, rank {rank}",
            )
    require(len(rows) == stop - 200 and len(ref) >= len(rows), "Wrong replay length")
    for i, r in enumerate(rows):
        where = f"rank={rank} step={201 + i}"
        require(
            r["step"] == ref[i]["step"] == i + 201
            and r["lr"] == ref[i]["lr"]
            and r["finite"]
            and all(math.isfinite(r[k]) for k in ("loss", "grad_norm")),
            f"Invalid update {where}",
        )
        (m,) = r["microbatches"]
        if graph_probe or stack_compile or norm384:
            require(
                m["tokens"] == (768 if stack_compile else 384)
                and r["epoch"] == 1
                and r["local_step"] == i + 1
                and ref[i]["finite"]
                and all(math.isfinite(ref[i][k]) for k in ("loss", "grad_norm")),
                f"Invalid {'stack' if stack_compile else 'graph-loop'} update {where}",
            )
        require(
            m["recycles"] == ref[i]["microbatches"][0]["recycles"],
            f"Recycle mismatch {where}",
        )
        if "adds_verifier_sha256" in plan:
            require(m["recycles"] == (1, 3, 1, 2, 1)[i], "Wrong replay schedule")
        if replay_checks is not None:
            require(
                m["recycles"] == replay_checks[rank * 5 + i]["recycles"],
                "Replay proof and logged recycles differ",
            )
        require(
            all(m[k] == expected[rank][200 + i][k] for k in ("batch_idx", *FIELDS)),
            f"CPU mismatch {where}",
        )
        if (
            os.getenv("OF3_REPLAY")
            or check_memory
            or graph_prefix
            or graph_probe
            or norm384
            or (stack_compile and not scale)
            or experiment
            in (
                "pair-norm",
                "pair-bf16",
                "pair-grad",
                "bias-copy",
                "bias-sdpa",
                "loss-compile",
            )
        ):
            require(
                all(m[k] == ref[i]["microbatches"][0][k] for k in FIELDS),
                f"Clean batch mismatch {where}",
            )
if stack_loop or stack_index:
    graph_depth.sources(root, plan)
if os.getenv("ARM") == "turbo":
    counts = json.loads((run / "dispatch.json").read_text())
    require(
        all(counts.get(name) for name in ("turbo_attention", "turbo_trimul")),
        f"Missing TurboPairFormer dispatch: {counts}",
    )
receipt = dict(first=201, last=stop, ranks=world, matched=(stop - 200) * world)
if stack_index:
    receipt["index"] = suite.stack_index_proofs(plan, attempt, dispatch)
if check_memory:
    from scripts.openbind.profiling import verify_reduce_memory

    receipt["memory"] = verify_reduce_memory.validate(
        Path(os.environ["ATTEMPT"]), plan["per_node"], plan.get("release_first", False)
    )
print(json.dumps(receipt, allow_nan=False))
