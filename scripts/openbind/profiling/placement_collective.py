"""Verify a two- or four-host NCCL probe privately and emit numeric aggregates.

From the completed directory use python3 -BS - [--four-host] JOB with this
reader on stdin. Rates use decimal GB/s. Each timing is the tool's reported
mean for one size, without a claim about end-to-end training throughput.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

SBATCH = "ab907ab196c5465fc736838c8935ac41e8e67ce10b90961d14db664471b80b5b"
SBATCH_32 = "9b93759416a54cb3b5af467ff1bc2533bc0d9fc78391c8d25dbf4e5b9eda9441"
SIZES = tuple(1 << exponent for exponent in range(21, 32))
CAPABILITY = (
    "NCCL WARN Call to ibv_query_port_speed failed with error "
    "Protocol not supported errno 93"
)
OWNER = re.compile(
    r"(?:\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\]\s+)?"
    r"(worker-\d+):([1-9]\d*):\d+\s+\[\d+\]\s+(?:[\w./-]+:\d+\s+)?"
    r"(?:\([A-Za-z_][A-Za-z_0-9]*\)\s+)?"
    r"(NCCL (?:INFO|WARN) .+)"
)
BAD = re.compile(
    r"\b(?:warn(?:ings?)?|err(?:ors?)?|fatal|abort(?:ed)?|fail(?:ed|ure)?|"
    r"timed? out|timeout|no\s+progress|cancelled|killed|segfault)\b|"
    r"NET/Socket|Using network Socket",
    re.I,
)
CONFIG = (
    r"#\s+nThread 1 nGpus 1 minBytes 2097152 maxBytes 2147483648 "
    r"step: 2(?:\.0+)?\(factor\) warmup iters: 2 iters: 3 agg iters: 1 "
    r"validation: 1 graph: 0"
)
DEVICE = (
    r"# Rank (\d+) Group 0 Pid ([1-9]\d*) on (worker-\d+) "
    r"device (\d+) \[([\da-fA-F]{4}:[\da-fA-F]{2}:[\da-fA-F]{2})\] "
    r"NVIDIA H100 80GB HBM3"
)
INIT = re.compile(
    r"ncclCommInitRank(?:Config)? comm (0x[\da-f]+) rank (\d+) nranks (\d+) "
    r"cudaDev (\d+) nvmlDev (\d+) busId ([\da-f]+) commId (0x[\da-f]+) "
    r"- Init (START|COMPLETE)",
    re.I,
)
ROUTE = re.compile(
    r"Channel (\d+/\d+) : (\d+)\[\w+\] -> (\d+)\[\w+\] "
    r"\[(send|receive)\] via NET/IB/\d+"
)


def require(ok):
    if not ok:
        raise ValueError("Invalid collective diagnostic")


def read(path, limit=2**22):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < limit)
    text = path.read_bytes().decode("ascii")
    require("\0" not in text)
    return text


def split_log(path, limit=2**22):
    """Separate owner-tagged NCCL evidence from the nccl-tests table."""
    plain, logs = [], {}
    for line in read(path, limit).splitlines():
        match = OWNER.fullmatch(line.strip())
        if match:
            host, pid, record = match.groups()
            require(record == CAPABILITY or not BAD.search(line))
            logs.setdefault((host, pid), []).append(record)
        else:
            require(not BAD.search(line) and not re.search(r"NCCL (?:INFO|WARN)", line))
            if not line.startswith("NCCL version "):
                plain.append(line)
    return "\n".join(plain), logs


def number(word):
    """Allow half of the last printed digit for nccl-tests rounding."""
    require(re.fullmatch(r"\d{1,12}(?:\.\d{1,9})?", word))
    v = float(word)
    require(v > 0)
    return v, 0.5 * 10 ** -len(word.partition(".")[2]) + 1e-10


def timing(size, cols, world=16):
    require(world in (16, 32) and len(cols) == 4 and cols[3] == "0")
    (us, dt), (alg, da), (bus, db) = map(number, cols[:3])
    # The same unrounded throughput must explain all three columns.
    factor = 2 * (world - 1) / world
    require(
        max(alg - da, (bus - db) / factor, size / (1000 * (us + dt)))
        <= min(alg + da, (bus + db) / factor, size / (1000 * (us - dt)))
    )
    return dict(us=us, algorithm_gbps=alg, bus_gbps=bus), db


def results(text, nodes):
    require(len(nodes) == len(set(nodes)) in (2, 4))
    world = 8 * len(nodes)
    lines = [" ".join(s.split()) for s in text.splitlines() if s.strip()]
    headers = [s for s in lines if s.startswith("# nThread ")]
    markers = [s for s in lines if s.startswith("# Collective test ")]
    if markers:
        require(
            len(markers) == 2
            and re.fullmatch(
                r"# Collective test starting: all_reduce_perf(?:_mpi)?", markers[0]
            )
            and markers[1] == markers[0].replace("starting", "concluded")
        )
    require(
        len(headers) == 1
        and re.fullmatch(CONFIG, headers[0])
        and lines.count("# Using devices") == 1
        and lines.count("# size count type redop root" + " time algbw busbw #wrong" * 2)
        == 1
        and lines.count("# (B) (elements)" + " (us) (GB/s) (GB/s)" * 2) == 1
    )
    devices, sizes, rates, errors = {}, [], [], []
    for line in lines:
        if line.startswith("# Rank "):
            match = re.fullmatch(DEVICE, line)
            require(match)
            r, pid, host, dev, bus = match.groups()
            rank = int(r)
            require(rank in range(world) and rank not in devices and host in nodes)
            devices[rank] = (host, pid, int(dev), int(bus.replace(":", ""), 16))
        elif not line.startswith("#"):
            require(len(devices) == world and len(sizes) < len(SIZES))
            size = SIZES[len(sizes)]
            cols = line.split()
            require(cols[:5] == [str(size), str(size // 4), "float", "sum", "-1"])
            out, a = timing(size, cols[5:9], world)
            place, b = timing(size, cols[9:], world)
            sizes.append(
                dict(bytes=size, count=size // 4, out_of_place=out, in_place=place)
            )
            rates.extend((out["bus_gbps"], place["bus_gbps"]))
            errors.extend((a, b))
    for host in nodes:
        local = [row for row in devices.values() if row[0] == host]
        require(
            len(local) == 8
            and {r[2] for r in local} == set(range(8))
            and len({r[1] for r in local}) == len({r[3] for r in local}) == 8
        )
    check = [s for s in lines if s.startswith("# Out of bounds")]
    mean = [s for s in lines if s.startswith("# Avg bus bandwidth")]
    require(
        len(sizes) == len(SIZES)
        and len(check) == len(mean) == 1
        and re.fullmatch(r"# Out of bounds values ?: 0 OK", check[0])
        and re.fullmatch(r"# Avg bus bandwidth ?: \S+", mean[0])
        and lines.index(check[0])
        > max(i for i, s in enumerate(lines) if not s.startswith("#"))
        and lines.index(mean[0]) > lines.index(check[0])
        and (not markers or lines.index(markers[1]) > lines.index(mean[0]))
    )
    average, tolerance = number(mean[0].split()[-1])
    require(abs(average - fmean(rates)) <= tolerance + fmean(errors))
    return devices, sizes, average


def rank_logs(root, devices, stdout):
    """Select one complete source and check any echoes per owner."""
    owners = {(host, pid) for host, pid, _, _ in devices.values()}
    files = {root / f"nccl.{host}.{pid}": (host, pid) for host, pid in owners}
    private = {}
    for path in root.glob("nccl.*"):
        require(path in files)
        plain, logs = split_log(path)
        require(not plain.strip() and set(logs) == {files[path]})
        private.update(logs)
    _, stderr = split_log(root / "job.log", 2**26)
    primary, echo = (private, stdout) if private.keys() == owners else (stdout, private)
    # Never assemble a communicator from two incomplete sets of rank logs.
    require(
        primary.keys() == owners and echo.keys() <= owners and stderr.keys() <= owners
    )
    full_echo = all(any(s != CAPABILITY for s in echo.get(o, ())) for o in owners)
    warnings = 0
    for owner, lines in primary.items():
        records = [s for s in lines if s != CAPABILITY]
        counts = {lines.count(CAPABILITY)}
        for other in (echo, stderr):
            copy = other.get(owner, ())
            counts.add(copy.count(CAPABILITY))
            # Partial echoes must preserve each owner's ordering and multiplicity.
            info = [s for s in copy if s != CAPABILITY]
            if other is echo and full_echo:
                require(info == records)
            else:
                source = iter(records)
                require(all(s in source for s in info))
        # If both streams include warnings, they must agree. Count each once.
        require(len(counts - {0}) <= 1)
        warnings += max(counts)
    return primary, warnings


def network(logs, devices):
    """Join each rank to its actual init and peer data routes."""
    hosts = {host for host, *_ in devices.values()}
    world = 8 * len(hosts)
    require(world in (16, 32) and set(devices) == set(range(world)))
    comms, local_ranks, gpus = set(), set(), set()
    sends, receives = Counter(), Counter()
    for rank, (host, pid, device, bus) in devices.items():
        text = "\n".join(logs[host, pid])
        init = INIT.findall(text)
        require(
            len(init)
            == text.count(" - Init START") + text.count(" - Init COMPLETE")
            == 2
            and [m[-1] for m in init] == ["START", "COMPLETE"]
            and init[0][:-1] == init[1][:-1]
        )
        ptr, r, nranks, dev, gpu, pci, comm, _ = init[0]
        local = re.findall(
            rf"comm {ptr} rank {rank} nRanks {world} nNodes {len(hosts)} "
            r"localRanks 8 localRank ([0-7])\b",
            text,
        )
        require(
            int(r) == rank
            and nranks == str(world)
            and int(dev) == device
            and int(gpu) in range(8)
            # nccl-tests omits only the PCI function nibble.
            and int(pci, 16) >> 4 == bus
            and len(local) == text.count(" localRanks ") == 1
            and re.findall(r"Using network (\S+)", text) == ["IB"]
            and re.search(r"NET/IB\s*: Using .*?/IB\b", text)
            and "/RoCE" not in text
            and not re.search(r"via NET/(?!IB/)", text)
        )
        comms.add(int(comm, 16))
        local_ranks.add((host, local[0]))
        gpus.add((host, int(gpu)))
        routes = ROUTE.findall(text)
        require(len(routes) == text.count("via NET/"))
        for channel, x, y, direction in routes:
            src, dst = int(x), int(y)
            require(
                src in devices
                and dst in devices
                and devices[src][0] != devices[dst][0]
                and rank == (src if direction == "send" else dst)
            )
            (sends if direction == "send" else receives)[channel, src, dst] += 1
    require(
        len(comms) == 1 and len(local_ranks) == len(gpus) == world and sends == receives
    )
    # Local peers can share an IB route. Across channels every host must
    # reach every other host through matched directed interhost data edges.
    edges = {(devices[src][0], devices[dst][0]) for _, src, dst in sends}
    for host in hosts:
        reached = {host}
        for _ in range(len(hosts) - 1):
            reached |= {dst for src, dst in edges if src in reached}
        require(reached == hosts)
    return sum(sends.values()), sum(receives.values())


def extract(root, job, *, four_host=False):
    require(type(four_host) is bool)
    count = 4 if four_host else 2
    script = (
        "placement_collective_32.sbatch" if four_host else "placement_collective.sbatch"
    )
    pin = SBATCH_32 if four_host else SBATCH
    root = Path(root)
    require(
        type(job) is int
        and job > 0
        and read(root / "id") == f"{job}\n"
        and read(root / "completed") == ""
        and hashlib.sha256(read(root / script).encode()).hexdigest() == pin
    )
    nodes = read(root / "nodes").splitlines()
    require(
        len(nodes) == len(set(nodes)) == count
        and all(re.fullmatch("worker-[0-9]+", n) for n in nodes)
        and (not four_host or all(re.fullmatch("worker-([0-9]|10)", n) for n in nodes))
    )
    table, stdout = split_log(root / "results.log", 2**26)
    devices, sizes, average = results(table, nodes)
    logs, warnings = rank_logs(root, devices, stdout)
    send, receive = network(logs, devices)
    return dict(
        job=job,
        nodes=count,
        ranks=len(devices),
        per_node=8,
        warmup=2,
        iterations=3,
        ib_ranks=len(devices),
        ib_send=send,
        ib_receive=receive,
        port_speed_warnings=warnings,
        validation_errors=0,
        average_bus_gbps=average,
        sizes=sizes,
    )


if __name__ == "__main__":
    try:
        four = sys.argv[1:2] == ["--four-host"]
        require(len(sys.argv) == 2 + four and re.fullmatch("[1-9][0-9]*", sys.argv[-1]))
        data = extract(Path.cwd(), int(sys.argv[-1]), four_host=four)
        print(json.dumps(data, allow_nan=False))
    except Exception:
        mode = "four-host" if four else "two-host"
        sys.exit(f"Invalid or incomplete {mode} collective evidence")
