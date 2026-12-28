"""Stage a five-update diagnostic for read-only aliasing of retained TPF outputs.

The private VJP observer still launches the original kernel on every replay.
Only checkpoint recomputation rebinds the three empty destinations. Never use
this diagnostic to estimate time saved.
"""

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import tpf_slot_restore as restore
from scripts.openbind.profiling.hopper_checks import require

BASE = "7c03432f587f82fe463b30439d8a9516913cc763bdb0c7312ef8f3d826e8030e"
STAGED = "8bc53500014508e698a2970cc786c86ee46d59efac4673200f6a9a8ca753cd5a"
RUNNER = "7c7ee059a81992ee0a8810bddc7da433145ee762d5e35029acb96662c82e8ef2"
TRACE = "f876984396af6ef4598cb67773f093f30171a75d6f90487ee0d0802275668087"
SUITE = "4279a435c5d08e16d8a5cacba873038be229a5d5839ee209e70cac44114ffac9"

# Add to the private VJP source only. Keep its delta, SR, operand, memory and
# RNG checks, and keep the independent reference alive through both kernels.
ALIAS = """
class _Tracker(_Restore):
    def __init__(self, crop, device, extension, memory):
        import torch

        super().__init__(crop, device, extension, memory)
        self.owner = slots.get_ident()
        self.worker = None
        self.stream = route._stream(torch, device)
        self.sources = {}
        self.bindings = {}

    def _context(self, replay):
        import torch

        thread = slots.get_ident()
        if replay and self.worker is None:
            self.worker = thread
        require(
            thread == (self.worker if replay else self.owner)
            and route._stream(torch, self.device) == self.stream
            and (torch._C._current_graph_task_id() >= 0) == replay,
            "alias execution context",
        )

    def _restore(self, launch, *args):
        if self.pending is not None:
            key, phase, _ = self.pending
            self._context(phase == "recompute")
            if phase == "recompute":
                require(key in self.saved, "missing alias source")
                stored = self.saved[key][0]
                operands = {t.untyped_storage().data_ptr() for t in args[:5]}
                require(
                    self.sources.get(key) == signature(*stored)
                    and len({t.data_ptr() for t in (*stored, *args[5:])}) == 6
                    and all(t.data_ptr() not in operands for t in (*stored, *args[5:])),
                    "stale alias source",
                )
        return super()._restore(launch, *args)

    def _rebind(self, dst, src):
        # set_ changes only the fresh tensor's storage and version counter.
        before = signature(src)[0]
        require(
            signature(dst)[0][:4] == before[:4]
            and not dst._version
            and all(
                not x.requires_grad and not x._is_view() and not x.is_neg()
                and x.storage_offset() == 0 and x.is_contiguous()
                and x.untyped_storage().nbytes() == x.nbytes
                for x in (dst, src)
            ),
            "alias layout",
        )
        dst.set_(src)
        require(
            signature(src)[0] == before
            and signature(dst)[0] == (*before[:-1], 1)
            and dst.untyped_storage().data_ptr() == src.untyped_storage().data_ptr(),
            "storage rebind",
        )
        self.counts["storage_rebindings"] += 1

    def _record(self, key, phase, args, strides, rng):
        self._context(phase == "recompute")
        if phase == "forward":
            super()._record(key, phase, args, strides, rng)
            self.sources[key] = signature(*self.saved[key][0])
            return
        operands, bound, fresh = self.fresh[args[5].data_ptr()]
        stored = self.saved[key][0]
        source = self.sources.pop(key)
        ptr = args[6].data_ptr()
        reference = (*args[:5], *fresh)
        require(
            source == signature(*stored) and bound == signature(*args[5:])
            and operands == signature(*args[:5]) and ptr not in self.bindings
            and slots._layout(reference, self.n, self.device) == strides
            and slots._layout(args, self.n, self.device) == strides,
            "alias binding",
        )
        aliases = tuple(t.detach() for t in args[5:])
        self.bindings[ptr] = (source, stored, bound, aliases, fresh)
        # The original observer must compare distinct storages.
        super()._record(key, phase, reference, strides, rng)

    def _sr(self, original, q, k, v, dy, lse, delta, mask, bias, **kw):
        tracked = delta.data_ptr() in self.reductions
        ptr = lse.data_ptr()
        require(tracked == (ptr in self.bindings), "alias consumption")
        result = super()._sr(original, q, k, v, dy, lse, delta, mask, bias, **kw)
        if tracked:
            source, stored, bound, aliases, fresh = self.bindings.pop(ptr)
            require(
                source == signature(*stored) and bound == signature(*aliases),
                "alias mutation",
            )
            # Raw writes through an alias need not increment either version.
            for src, ref in zip(stored, fresh, strict=True):
                compare(src, ref, "read-only alias bytes")
                self.counts["readonly_checks"] += 1
        return result

    def remove(self):
        self.sources.clear()
        self.bindings.clear()
        super().remove()

    def close(self):
        consumed = not self.sources and not self.bindings
        row = super().close()
        require(consumed, "unconsumed alias")
        return row
"""


def _verify(folder):
    expected = {
        "tpf_slot_vjp.py": STAGED,
        "tpf_vjp_checks.py": restore.ROUTE,
        "rerun.py": RUNNER,
        "trace_rank.py": TRACE,
        "suite.py": SUITE,
        "tpf_slot_observer.py": restore.parent.OBSERVER,
        "tpf_slot_inputs.py": restore.parent.INPUTS,
    }
    for name, digest in expected.items():
        path = folder / name
        require(path.resolve(strict=True) == path and rerun.sha(path) == digest)


def stage(root):
    folder = restore.stage(root)
    install = "def install(model, crop=768):"
    check = "        stream = route._stream(torch, self.device)"
    restore.parent.rewrite(
        folder / "tpf_slot_vjp.py",
        restore.STAGED,
        [
            ("receive the saved bytes", "alias detached saved storage", 1),
            (
                "EXTRA = {",
                'EXTRA = {\n    "storage_rebindings": 180,'
                '\n    "readonly_checks": 180,',
                1,
            ),
            ("class _Tracker(inputs._Tracker):", "class _Restore(inputs._Tracker):", 1),
            ("a.copy_(b)", "self._rebind(a, b)", 1),
            (check, "        self._context(True)\n" + check, 1),
            (install, ALIAS + "\n\n" + install, 1),
        ],
        STAGED,
    )
    restore.parent.rewrite(
        folder / "rerun.py", BASE, [(restore.STAGED, STAGED, 2)], RUNNER
    )
    _verify(folder)
    return folder


def emit(folder):
    _verify(folder)
    return restore.emit(folder)


def collect(folder, rows, job):
    _verify(folder)
    require(type(job) is int and job > 9672)
    result = restore.collect(folder, rows, job)
    require(result["totals"]["storage_rebindings"] == 40 * 180)
    require(result["totals"]["readonly_checks"] == 40 * 180)
    return dict(result, alias_sha256=STAGED)
