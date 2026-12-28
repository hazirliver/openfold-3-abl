"""Exercise the eligibility rules and detached replay without Slurm or GPUs."""

import json
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

from scripts.openbind.profiling import pair_graph as p


def example():
    rows = []
    for i, order in enumerate(p.ORDERS):
        row = dict(seed=201 + i, order=list(order))
        for key in order:
            delta = 170 if key == "stock" else 0
            row[key] = dict(
                forward_host_ms=9 + delta,
                forward_ms=270 + delta,
                backward_ms=700.0,
                wall_ms=972.0 + delta,
            )
        rows.append(row)
    checks = []
    for i, seed in enumerate(p.DRAWS):
        check = dict(
            seed=seed,
            valid_tokens=383 - i,
            cueq_attention=192,
            cueq_multiply=192,
            rng_equal=True,
            inputs_unchanged=True,
        )
        for kind in ("repeat", "graphs"):
            check[kind] = {
                k: dict(different=0, max_relative_l2=0.0)
                for k in ("outputs", "inputs", "parameters")
            }
            check[kind]["inputs"].update(different=1, max_relative_l2=0.01)
        checks.append(check)
    setup = 6000.0
    return dict(
        **p.BASE,
        setup_ms=setup,
        mask_bytes=2**24,
        graph_live_bytes=2**32,
        peak_bytes=2**34,
        coverage=dict(blocks=48, forward=192, recompute=192),
        checks=checks,
        samples=rows,
        summary=p.summarize(rows, setup, checks),
    )


class Screen(unittest.TestCase):
    def test_receipt(self):
        raw = json.loads(json.dumps(example()))
        d = p.validate(raw)["summary"]
        self.assertTrue(d["eligible"])
        self.assertEqual(d["faster_pairs"], 16)
        self.assertEqual(d["median_net_saved_ms"], 140.0)
        self.assertEqual(d["by_first_net_ms"], dict(stock=140.0, graphs=140.0))

    def test_reject(self):
        for edit in [
            lambda x: x.update(blocks=48.0),
            lambda x: x.update(peak_bytes=64 * 2**30),
            lambda x: x["coverage"].update(recompute=143),
            lambda x: x["checks"][0].update(rng_equal=1),
            lambda x: x["checks"][2]["graphs"]["outputs"].update(different=1),
            lambda x: x["checks"][2]["graphs"]["inputs"].update(
                max_relative_l2=float("nan")
            ),
            lambda x: x["samples"][1].update(order=list(p.ARMS)),
            lambda x: x["samples"].pop(),
            lambda x: x["samples"][2]["stock"].update(wall_ms=-1),
            lambda x: x["samples"][1]["graphs"].update(backward_ms=1100),
            lambda x: x["summary"].update(eligible=1),
            lambda x: x["summary"].update(median_net_saved_ms=141),
            lambda x: x.update(extra=None),
        ]:
            raw = example()
            edit(raw)
            with self.assertRaises(ValueError):
                p.validate(raw)

    def test_holds(self):
        for why in ("setup", "repeat", "order"):
            x = example()
            if why == "setup":
                x["setup_ms"] = 18000.0
            elif why == "repeat":
                x["checks"][2]["graphs"]["inputs"]["max_relative_l2"] = 0.010001
            else:
                for r in x["samples"]:
                    if r["order"][0] == "graphs":
                        r["graphs"]["wall_ms"] = 1150.0
                    else:
                        r["stock"]["wall_ms"] = 1300.0
            x["summary"] = p.summarize(x["samples"], x["setup_ms"], x["checks"])
            self.assertFalse(p.validate(x)["summary"]["eligible"])


@unittest.skipUnless(find_spec("torch"), "Requires the native Torch environment")
class Copies(unittest.TestCase):
    def test_staging_and_alternation(self):
        import torch

        from scripts.openbind.profiling import graph_dropout

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)
        model = p.base.build(False)
        params = tuple(model.parameters())
        r = p.Replay.__new__(p.Replay)
        r.torch, r.ready = torch, False
        r.data, r.upstream = p.base.draw(False, 97, 3)
        r.plan = graph_dropout.prepare(model, r.data)

        # Use eager CPU operations as stand-ins only for graph.replay().
        # This exercises the real copies, ownership and stream-independent order.
        def fwd():
            r.context = r.plan.override()
            r.context.__enter__()
            r.raw = p.base.forward(model, r.data, "1")
            r.outputs = tuple(x.detach() for x in r.raw)

        def bwd():
            r.grads = torch.autograd.grad(r.raw, (*r.data[:2], *params), r.upstream)
            r.context.__exit__(None, None, None)

        r.fwd = SimpleNamespace(replay=fwd)
        r.bwd = SimpleNamespace(replay=bwd)
        for i in (1, 2):
            data, up = p.base.draw(False, 100 + i, i)
            ref, state, _ = p.base.inspected(model, data, up, params, "1", 100 + i)
            torch.manual_seed(100 + i)
            with self.assertRaises(ValueError):
                r.backward(up)
            outputs = r.forward(data)
            with self.assertRaises(ValueError):
                r.forward(data)
            p.same(torch, state, [torch.get_rng_state()])
            actual = (*outputs, *r.backward(up))
            p.same(torch, state, [torch.get_rng_state()])
            p.same(torch, actual, ref)
            for x, y in zip(actual, (*r.outputs, *r.grads), strict=True):
                self.assertNotEqual(x.data_ptr(), y.data_ptr())
