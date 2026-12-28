"""Compare differentiable calls on identical tensors before a training screen."""

import math

import torch


def compare_calls(reference, candidate, inputs, upstream, repeats=5, limits=None):
    """Each function accepts keyword tensors and returns one output.

    Pass all differentiable arguments, including bias and projection weights,
    in inputs. Supply nonzero upstream gradients, and close over fixed masks.
    Limits map each output/gradient name to maximum absolute and relative L2
    errors. Without calibrated limits this collects measurements only.
    """
    if repeats < 2 or not torch.isfinite(upstream).all() or not upstream.any():
        raise ValueError("Need multiple replays and a finite nonzero upstream gradient")

    def run(fn):
        args = {
            k: v.detach().clone().requires_grad_(v.requires_grad)
            for k, v in inputs.items()
        }
        trainable = {k: v for k, v in args.items() if v.requires_grad}
        output = fn(**args)
        grads = torch.autograd.grad(output, tuple(trainable.values()), upstream)
        result = {"output": output.detach()}
        result.update({"d_" + k: g for k, g in zip(trainable, grads, strict=True)})
        if not all(torch.isfinite(x).all() for x in result.values()):
            raise ValueError("Non-finite output or gradient")
        return result

    base = run(reference)
    if limits is not None and set(limits) != set(base):
        raise ValueError("Provide a limit for every output and gradient")
    report = {}
    for label, fn in (("reference", reference), ("candidate", candidate)):
        first = base if label == "reference" else run(fn)
        rows = {}
        for i in range(repeats):
            values = run(fn) if i else first
            for k, x in values.items():
                y = base[k]
                if x.shape != y.shape or x.dtype != y.dtype:
                    raise ValueError(f"Shape or dtype mismatch for {k}")
                row = rows.setdefault(
                    k, dict(max_abs=0.0, relative_l2=0.0, bitwise=True)
                )
                diff = x.double() - y.double()
                row["max_abs"] = max(row["max_abs"], diff.abs().max().item())
                row["relative_l2"] = max(
                    row["relative_l2"],
                    diff.norm().item() / max(y.double().norm().item(), 1e-12),
                )

                def bits(t):
                    return t.reshape(-1).contiguous().view(torch.uint8)

                row["bitwise"] &= torch.equal(bits(x), bits(first[k]))
        report[label] = rows
    if limits is not None:
        for rows in report.values():
            for name, row in rows.items():
                for metric in ("max_abs", "relative_l2"):
                    bound = limits[name][metric]
                    if not math.isfinite(bound) or not 0 <= row[metric] <= bound:
                        raise ValueError(f"{name} exceeded {metric} tolerance")
    return report
