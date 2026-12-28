"""One NVML observer per assigned GPU, using the trainer's local monotonic clock."""

import hashlib
import json
import os
import select
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from time import perf_counter

PERIOD = 2.0
PHASE_PERIOD = 0.1


def host():
    # Node-wide, including other jobs. Count whole block devices, not partitions.
    cpu = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    ram = {
        row.split(":")[0]: int(row.split()[1])
        for row in Path("/proc/meminfo").read_text().splitlines()
    }
    read = write = 0
    for row in Path("/proc/diskstats").read_text().splitlines():
        f = row.split()
        if (
            not f[2].startswith(("loop", "ram", "dm-", "md"))
            and (Path("/sys/block") / f[2]).is_dir()
        ):
            read += int(f[5]) * 512
            write += int(f[9]) * 512
    return dict(
        ticks=sum(cpu),
        idle=cpu[3] + cpu[4],
        ram_gib=(ram["MemTotal"] - ram["MemAvailable"]) / 2**20,
        read=read,
        write=write,
    )


def sample(uuid, path):
    import pynvml as nv

    nv.nvmlInit()
    try:
        device = nv.nvmlDeviceGetHandleByUUID("GPU-" + uuid.removeprefix("GPU-"))
        if (
            nv.nvmlDeviceGetUUID(device).removeprefix("GPU-").lower()
            != uuid.removeprefix("GPU-").lower()
        ):
            raise ValueError("NVML assignment mismatch")
        phases = os.getenv("RUN_KEY") == "candidate-phases"
        period = PHASE_PERIOD if phases else PERIOD
        leader = int(os.environ["SLURM_LOCALID"]) == 0 and not phases
        with path.open("x", buffering=1) as stream:

            def tick():
                t = perf_counter()
                energy = nv.nvmlDeviceGetTotalEnergyConsumption(device)
                stamp = (t + perf_counter()) / 2
                util = nv.nvmlDeviceGetUtilizationRates(device)
                mem = nv.nvmlDeviceGetMemoryInfo(device)
                row = dict(
                    t=stamp,
                    mj=energy,
                    watts=nv.nvmlDeviceGetPowerUsage(device) / 1000,
                    temp=nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU),
                    gpu=util.gpu,
                    memory=util.memory,
                    used_gib=mem.used / 2**30,
                    sm_mhz=nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_SM),
                    mem_mhz=nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_MEM),
                    reasons=nv.nvmlDeviceGetCurrentClocksEventReasons(device),
                )
                # Read the actual per-device cap. Older drivers can omit it.
                with suppress(nv.NVMLError_NotSupported, nv.NVMLError_FunctionNotFound):
                    row["limit_w"] = nv.nvmlDeviceGetEnforcedPowerLimit(device) / 1000
                if leader:
                    row.update(host())
                print(json.dumps(row, allow_nan=False), file=stream)

            tick()
            print("ready", flush=True)
            while not select.select([sys.stdin], [], [], period)[0]:
                tick()
            tick()
    finally:
        nv.nvmlShutdown()


class Observer:
    def __init__(self, uuid, rank):
        self.directory = Path(os.environ["OF3_OBSERVE"])
        self.directory.mkdir(exist_ok=True, parents=True)
        self.rank = rank
        self.device = hashlib.sha256(uuid.encode()).hexdigest()
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "samples"
        self.proc = subprocess.Popen(
            [sys.executable, __file__, uuid, str(self.path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        if (
            not select.select([self.proc.stdout], [], [], 30)[0]
            or self.proc.stdout.readline().strip() != "ready"
        ):
            self.abort()
            raise RuntimeError("Could not start GPU observer")
        self.boundaries = []

    def abort(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self.tmp.cleanup()

    def finish(self):
        try:
            self.proc.communicate(timeout=30)
            if self.proc.returncode:
                raise RuntimeError("GPU observation failed")
            rows = [json.loads(line) for line in self.path.read_text().splitlines()]
            data = dict(
                job=os.environ["SLURM_JOB_ID"],
                rank=self.rank,
                node=int(os.environ["SLURM_NODEID"]),
                local=int(os.environ["SLURM_LOCALID"]),
                device=self.device,
                bounds=self.boundaries,
                samples=rows,
            )
            with (self.directory / f"gpu-{self.rank:05d}.json").open("x") as f:
                json.dump(data, f, allow_nan=False, separators=(",", ":"))
        finally:
            self.abort()


if __name__ == "__main__":
    sample(sys.argv[1], Path(sys.argv[2]))
