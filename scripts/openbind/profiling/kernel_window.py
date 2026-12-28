"""Bracket one CUDA trace inside the existing 768-token phase probe."""

from contextlib import contextmanager


def require(ok):
    if not ok:
        raise ValueError("Inconsistent rank-zero kernel window")


class Window:
    """Keep the original phase timers. Send only outer ranges to Nsight Systems."""

    def __init__(self, clock, torch, first, last):
        require((first, last) == (232, 238))
        self.clock = clock
        self.torch = torch
        self.first = first
        self.last = last
        self.previous = 220
        self.running = False
        self.marked = set()

    def advance(self, step):
        """Open after update 231 and close after update 238."""
        require(step == self.previous + 1 and step <= 244)
        self.previous = step
        if step == self.first - 1:
            cuda = self.torch.cuda
            cuda.check_error(cuda.cudart().cudaProfilerStart())
            self.running = True
        if step == self.last:
            require(self.running)
            cuda = self.torch.cuda
            cuda.check_error(cuda.cudart().cudaProfilerStop())
            self.running = False

    @contextmanager
    def span(self, step, label):
        require(step == self.previous + 1)
        with self.clock.span(step, label):
            if not self.running:
                yield
                return
            require(self.first <= step <= self.last)
            direction = "grad" if self.torch.is_grad_enabled() else "no_grad"
            if label == "backward":
                direction = "backward"
            if label == "ema":
                require(step not in self.marked)
                self.marked.add(step)
            with self.torch.cuda.nvtx.range(f"u{step}/r0/c-1/{direction}/{label}"):
                yield

    def finish(self):
        require(
            not self.running
            and self.previous == 244
            and self.marked == set(range(self.first, self.last + 1))
        )
        return self.clock.finish()


def reports(attempt):
    for suffix in ("nsys-rep", "sqlite"):
        name = f"window.{suffix}"
        report = attempt / "rank-0" / name
        require(
            list(attempt.glob(f"rank-*/{name}")) == [report]
            and not report.parent.is_symlink()
            and not report.is_symlink()
            and report.is_file()
            and report.stat().st_size > 0
        )
