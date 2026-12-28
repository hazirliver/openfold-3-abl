"""Per-rank JSONL telemetry for the short OpenFold3 training experiments.

Append UpdateMetrics(runner.output_dir) to runner.callbacks before creating
the trainer. Each update includes all local microbatches. The wall interval
between Lightning batch-end callbacks includes input wait, transfer and the
previous update's EMA (Lightning calls its module hook after callbacks).
Compare the slowest rank's timed_seconds across matched runs. Individual
seconds are host cadence, not isolated CUDA kernel latency.
"""

import hashlib
import json
import math
import os
from collections import deque
from pathlib import Path
from time import perf_counter

import pytorch_lightning as pl
import torch


class UpdateMetrics(pl.Callback):
    def __init__(self, output_dir: str | Path, warmup: int = 20):
        self.directory = Path(output_dir) / "metrics"
        self.warmup = warmup
        self._file = None
        self._hook = None
        self._manager = None

    def _write(self, event, **fields):
        row = {"event": event, "rank": self.rank, **fields}
        self._file.write(json.dumps(row, allow_nan=False) + "\n")

    def on_train_start(self, trainer, pl_module):
        self.rank = trainer.global_rank
        self.device = pl_module.device
        self.cuda = self.device.type == "cuda"
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.final = self.directory / f"rank-{self.rank:05d}.jsonl"
        if self.final.exists():
            raise FileExistsError(self.final)
        self.partial = self.final.with_suffix(".jsonl.partial")
        fd = os.open(self.partial, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        self._file = os.fdopen(fd, "w", buffering=1)
        self.first_step = self.step = trainer.global_step
        self.pending = deque()
        self.microbatches = []
        self._hook = pl_module.loss.register_forward_hook(self._capture_loss)

        # OF3 already converts the per-sample norm to a Python float for
        # outlier logging. Reuse it without another reduction or device sync.
        manager = pl_module.grad_manager
        if manager is not None and manager.max_grad_norm is not None:
            original = manager.log_outlier_samples

            def capture_norm(logging_info, global_norm, *args, **kwargs):
                self.microbatches[-1]["grad_norm"] = global_norm
                return original(logging_info, global_norm, *args, **kwargs)

            self._manager = manager
            manager.log_outlier_samples = capture_norm

        memory = pl_module.config.settings.memory.train
        assignment = None
        if self.cuda:
            uuid = str(torch.cuda.get_device_properties(self.device).uuid)
            assignment = hashlib.sha256(uuid.encode()).hexdigest()
        self.observer = None
        if os.getenv("OF3_OBSERVE"):
            from scripts.openbind.profiling.monitor import Observer

            self.observer = Observer(uuid, self.rank)
        self._write(
            "start",
            step=self.step,
            epoch=trainer.current_epoch,
            world_size=trainer.world_size,
            torch_version=torch.__version__,
            precision=trainer.precision,
            matmul_precision=torch.get_float32_matmul_precision(),
            device_assignment=assignment,
            device=torch.cuda.get_device_name(self.device) if self.cuda else "cpu",
            turbo_backend=getattr(pl_module.model, "_turbo_backend", None),
            requested_backends={
                key: memory[key]
                for key in (
                    "use_cueq_triangle_kernels",
                    "use_triton_triangle_kernels",
                    "use_deepspeed_evo_attention",
                )
            },
            diffusion_samples=pl_module.config.architecture.shared.diffusion.no_samples,
        )
        self.started = perf_counter()

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_start = self.step
        self.previous = self.boundary = perf_counter()
        if self.observer:
            self.observer.boundaries.append((self.step, self.previous))

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if not self.microbatches:
            self.lr = trainer.optimizers[0].param_groups[0]["lr"]
        # Retain the selected token identities as well as the padded width.
        # The event after the loss captures both copies on the current stream.
        keys = ("token_mask", "asym_id", "residue_index", "token_index")
        crop = torch.stack([batch[key].detach().long() for key in keys])
        self.microbatches.append(
            {
                "batch_idx": batch_idx,
                "pdb_id": batch["pdb_id"],
                "preferred_chain_or_interface": batch["preferred_chain_or_interface"],
                "tokens": batch["token_mask"].shape[-1],
                "crop": self._host_copy(crop),
            }
        )

    def _host_copy(self, value):
        if not self.cuda:
            return value
        host = torch.empty_like(value, device="cpu", pin_memory=True)
        return host.copy_(value, non_blocking=True)

    def _capture_loss(self, module, inputs, output):
        if not module.training:
            return
        _, breakdown = output
        sample = self.microbatches[-1]
        sample["recycles"] = inputs[1]["recycles"]
        values = torch.stack([v.detach().reshape(()) for v in breakdown.values()])
        sample["components"] = (list(breakdown), self._host_copy(values))
        if self.cuda:
            self.ready = torch.cuda.Event()
            self.ready.record()
        else:
            self.ready = None

    def _flush_ready(self):
        while self.pending:
            ready, row = self.pending[0]
            if ready is not None and not ready.query():
                break
            self.pending.popleft()
            samples = row["microbatches"]
            finite = True
            for sample in samples:
                crop = sample.pop("crop").numpy()
                sample["crop_sha256"] = hashlib.sha256(crop.tobytes()).hexdigest()
                sample["valid_tokens"] = int(crop[0].sum())
                names, values = sample["components"]
                sample["components"] = dict(zip(names, values.tolist(), strict=True))
                for fields in (sample["components"], sample):
                    for key, value in fields.items():
                        if isinstance(value, float) and not math.isfinite(value):
                            fields[key] = None
                            finite = False
            for name in ("loss", "grad_norm"):
                values = [
                    s["components"]["loss"] if name == "loss" else s.get("grad_norm")
                    for s in samples
                ]
                row[name] = None if None in values else sum(values) / len(samples)
            self._write("update", finite=finite, **row)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step == self.step:
            return
        self.step = trainer.global_step
        updates = self.step - self.epoch_start
        if self.cuda and (updates == self.warmup or trainer.is_last_batch):
            torch.cuda.synchronize(self.device)
        now = perf_counter()
        if self.observer:
            self.observer.boundaries.append((self.step, now))
        if updates == self.warmup:
            self.boundary = now
        row = dict(
            step=self.step,
            local_step=self.step - self.first_step,
            epoch=trainer.current_epoch,
            seconds=now - self.previous,
            elapsed_seconds=now - self.started,
            lr=self.lr,
            microbatches=self.microbatches,
        )
        if self.cuda:
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
            row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)
        self.pending.append((self.ready, row))
        self.microbatches = []
        self.previous = now
        self._flush_ready()

    def on_train_epoch_end(self, trainer, pl_module):
        if self.cuda:
            torch.cuda.synchronize(self.device)
        if self.observer:
            self.observer.finish()
            self.observer = None
        self._flush_ready()
        count = max(0, self.step - self.epoch_start - self.warmup)
        self._write(
            "epoch_end",
            step=self.step,
            epoch=trainer.current_epoch,
            timed_updates=count,
            timed_seconds=self.previous - self.boundary if count else 0.0,
        )

    def _close(self):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        if self._manager is not None:
            del self._manager.log_outlier_samples
            self._manager = None
        self._file.close()
        self._file = None

    def on_train_end(self, trainer, pl_module):
        self._write("end", step=trainer.global_step)
        self._close()
        self.partial.rename(self.final)

    def on_exception(self, trainer, pl_module, exception):
        if getattr(self, "observer", None):
            self.observer.abort()
        if self._file is not None:
            self._write("error", exception=type(exception).__name__)
            self._close()
