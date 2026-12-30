"""LocalNewton, FedNew and bounded-memory FedNS for frozen linear heads."""

import argparse
import math
from pathlib import Path
import sys

import torch


HERE = Path(__file__).resolve().parent
PACKED = HERE / "experiments" / "cross_modal"
sys.path.insert(0, str(PACKED))
import runner
from tasks import Task
import tnnls_head_newton as newton
from tnnls_run import PhaseTimes


TASKS = {"c100-linear": Task("cifar100", "vitb16", 768, 100, 50, 500), **runner.TASKS}
CONFIG_KEYS = {
    "localnewton": {"damping", "server_lr"},
    "fednew": {"damping", "rho", "server_lr"},
    "fedns": {"lr", "sketch"},
}


def chunked_srht_factor(curvature, rows, rng, *, chunk_rows=4):
    """Apply the original SRHT with bounded workspace and the same RNG draws."""
    n, classes = curvature.p.shape
    count = n * classes
    padded = 1 << (count - 1).bit_length()
    if not 0 < rows <= padded:
        raise ValueError(f"Sketch size {rows} is outside the padded dimension {padded}.")
    device = curvature.w.device
    subset = torch.randperm(padded, device=device, generator=rng)[:rows]
    indices = torch.arange(count, device=device)
    signs = 1 - 2 * torch.randint(2, (count,), device=device, generator=rng)
    q = curvature.p.sqrt()
    factor = curvature.w.new_empty((rows, curvature.w.numel()))
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        parity = subset[start:end, None] & indices[None, :]
        for bits in (32, 16, 8, 4, 2, 1):
            parity = parity ^ (parity >> bits)
        sketch = ((1 - 2 * (parity & 1)) * signs).to(curvature.w.dtype)
        sketch = sketch.reshape(end - start, n, classes) / (rows * n) ** 0.5
        weighted = (sketch - (sketch * q).sum(dim=-1, keepdim=True) * q) * q
        factor[start:end] = (weighted.transpose(1, 2) @ curvature.x).reshape(end - start, -1)
    return factor


class AdaptedNewtonRounds(newton.NewtonRounds):
    """Use the tuned LocalNewton steps or bounded-memory FedNS sketch."""

    @torch.no_grad()
    def __call__(self):
        args = self.args
        weight = self.model.weight
        clients = len(self.data)
        tensor_bytes = weight.numel() * weight.element_size()
        fedns = args.method == "fedns"
        timer = PhaseTimes(self.device)
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        samples = hvp_evals = 0
        gradient = torch.zeros_like(weight) if fedns else None
        factor = weight.new_empty((clients * args.sketch, weight.numel())) if fedns else None
        directions = []
        for i, (x, y) in enumerate(self.data):
            with timer.measure("gradient"):
                curvature = newton.SoftmaxCurvature(x, y, weight, args.lam)
                local_gradient = curvature.gradient()
            samples += len(x)
            if fedns:
                with timer.measure("curvature"):
                    factor[i * args.sketch : (i + 1) * args.sketch] = chunked_srht_factor(
                        curvature, args.sketch, self.rng
                    )
                with timer.measure("aggregation"):
                    gradient.add_(local_gradient, alpha=1 / clients)
            else:
                with timer.measure("solve"):
                    # Damping affects the linear solve only. Armijo uses the
                    # original regularized objective and local gradient.
                    direction, calls = newton.solve_client(curvature, local_gradient, args.damping)
                    direction, searches = newton.armijo(curvature, direction, local_gradient)
                directions.append(direction)
                hvp_evals += calls
                samples += (calls + searches) * len(x)

        if fedns:
            with timer.measure("aggregation"):
                factor.div_(clients**0.5)
            with timer.measure("solve"):
                self.direction = newton.solve_sketch(factor, gradient, args.lam)
        else:
            with timer.measure("aggregation"):
                self.direction = torch.stack(directions).mean(dim=0)
        with timer.measure("aggregation"):
            weight.sub_(self.direction, alpha=args.lr if fedns else args.server_lr)
        return {
            "up_bytes": clients * tensor_bytes * (args.sketch + 1 if fedns else 1),
            "down_bytes": clients * tensor_bytes,
            "up_messages": clients,
            "down_messages": clients,
            "samples": samples,
            "gradient_evals": clients,
            "hvp_evals": hvp_evals,
            "dense_hessian_evals": 0,
            "sketch_rows": args.sketch * clients if fedns else 0,
            "process_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if cuda else None,
            "process_peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if cuda else None,
            **{f"{name}_s": elapsed for name, elapsed in timer.finish().items()},
        }


def select_operator(model, train, splits, args, device, rng):
    tuned_local = args.method == "localnewton" and (args.damping != 0.0 or args.server_lr != 1.0)
    operator = AdaptedNewtonRounds if tuned_local or args.method == "fedns" else newton.NewtonRounds
    return operator(model, train, splits, args, device, rng)


def configure(job, out, data_root, device, inputs_root):
    config = job["config"]
    method = job["method"]
    if method not in CONFIG_KEYS or job["head"] != "linear" or job["bias"] is not False:
        raise ValueError("Expected a registered second-order method and the archived bias-free linear head")
    if unknown := config.keys() - CONFIG_KEYS[method]:
        raise ValueError(f"Unknown {method} configuration keys: {sorted(unknown)}")
    if missing := CONFIG_KEYS[method] - config.keys() - ({"server_lr"} if method == "fednew" else set()):
        raise ValueError(f"Missing {method} configuration keys: {sorted(missing)}")
    args = argparse.Namespace(
        **({"server_lr": 1.0} | config),
        **{
            key: job[key]
            for key in ("id", "setting", "task", "method", "arm", "seed", "rounds", "head", "lam", "bias")
        },
        phase=job["runner_phase"],
        data_root=data_root,
        device=device,
        out=out,
        split=inputs_root / job["split"]["path"],
    )
    runner.check_linear_phase(args)
    if not math.isfinite(args.lam) or args.lam <= 0 or not all(math.isfinite(v) for v in config.values()):
        raise ValueError("Expected positive finite ridge and finite tuning parameters")
    if method == "fedns":
        if args.lr <= 0 or args.sketch not in (8, 16) or type(args.sketch) is not int:
            raise ValueError("FedNS requires positive lr and an integer sketch of 8 or 16")
    elif (
        args.damping < 0
        or args.server_lr <= 0
        or (method == "fednew" and (args.rho <= 0 or args.server_lr != 1.0))
    ):
        raise ValueError("Invalid damping, ADMM penalty, or server learning rate")
    return args
