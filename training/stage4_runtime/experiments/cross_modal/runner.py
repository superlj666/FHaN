"""Run one linear-head experiment on a locked frozen-feature task and split."""

import copy
from pathlib import Path
import sys

_FIXED_DIR = str(Path(__file__).resolve().parents[1] / "fixed")
if _FIXED_DIR not in sys.path:
    sys.path.insert(0, _FIXED_DIR)

import torch

from partitioning import split_hash as split_hash
from fednw_core import fhan_block_update, sample_indices
from run_exp import FeatDataset as FeatDataset, MLPHead as MLPHead
from tasks import TASKS as TASKS
from tnnls_head_curvature import SoftmaxCurvature
from tnnls_head_extra import extra_round
from tnnls_head_first_order import BatchedFirstOrder
from tnnls_head_newton import armijo
from tnnls_head_residual import RESIDUAL_FIELDS as RESIDUAL_FIELDS, ResidualRounds
from tnnls_head_sophia import SophiaRounds
from tnnls_run import FIELDS as FIELDS, baseline, client_loader as client_loader, standard_round


METHODS = (
    "fhan",
    "fhan_residual",
    "fedavg",
    "fedprox",
    "fonn",
    "fedpm",
    "nysfed",
    "fedsophia",
)


def check_linear_phase(args):
    horizons = {"validation": (2, 50), "final": (128, 200)}
    if args.seed not in (101, 102, 103) or args.rounds not in horizons.get(args.phase, ()):
        raise ValueError("Invalid seed, phase or round count for the cross-device experiment")


DEFAULTS = {
    "lr": 1.0,
    "columns": 16,
    "local_epochs": 1,
    "batch_size": None,
    "prox": 0.0,
    "rho": 0.1,
    "damping": 0.1,
    "fixed_damping": 0.0,
    "clp": 1e-4,
    "sampling": "gradient",
    "nys_alpha": 0.25,
    "krylov_steps": 24,
    "sophia_period": 10,
    "sophia_beta1": 0.965,
    "sophia_beta2": 0.99,
    "residual_cap": 0.05,
    "residual_scale": 1.0,
    "residual_power": 0.5,
    "cg_max_iter": 400,
    "step_rule": "constant",
    "step_decay": 0.0,
    "residual_damping": 0.0,
    "warmup_rounds": 0,
    "decay_start": 1,
    "warmup_lr": 0.1,
    "warmup_damping": 0.0,
    "warmup_cap": 0.25,
    "block_rate": 0.0,
}


def features(root, split):
    x, y = torch.load(root / f"{split}.pt", map_location="cpu", weights_only=True)
    return x.float(), y.long()


@torch.inference_mode()
def metrics(model, x, y, device, classes, domains=None):
    model.eval()
    predictions = torch.cat([model(part.to(device)).argmax(1).cpu() for part in x.split(2048)])
    count = y.numel()
    correct = int((predictions == y).sum())
    matrix = torch.bincount(y * classes + predictions, minlength=classes**2).view(classes, classes)
    f1 = (2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)).mean().item()
    result = {"correct": correct, "count": count, "acc": 100 * correct / count, "macro_f1": 100 * f1}
    if domains is not None:
        by_domain = [
            100 * (predictions[domains == d] == y[domains == d]).float().mean().item()
            for d in domains.unique(sorted=True)
        ]
        result.update(domain_macro_acc=sum(by_domain) / len(by_domain), worst_domain_acc=min(by_domain))
    return result


def select_operator(model, train, splits, args, device, rng, loss):
    if args.method == "fhan_residual":
        return ResidualRounds(model, list(map(len, splits)), args, device, rng)
    if args.method == "fedsophia":
        return SophiaRounds(model, args, device, rng, len(splits))
    if args.method in ("fedavg", "fedprox"):
        operator = BatchedFirstOrder(model, train, splits, args, device)
        return lambda _, rnd: operator(rnd)
    if args.method == "fonn":
        operator = baseline(args, model, loss, device, rng)
        return lambda loader, _: operator(range(len(splits)), loader)
    if args.method != "fhan":
        operator = extra_round(model, train, splits, args, device, rng, loss)
        return lambda loader, _: operator(loader)

    @torch.no_grad()
    def damped_fixed(loader, lr):
        weight = model.weight
        average = torch.zeros_like(weight)
        count = samples = columns = line_search_evals = 0
        use_armijo = getattr(args, "step_rule", "constant") == "armijo"
        ridge = args.lam + args.fixed_damping
        for client in range(len(splits)):
            local = weight.clone()
            for x, y in loader(client):
                curvature = SoftmaxCurvature(x.to(device), y.to(device), local, args.lam)
                gradient = curvature.loss_gradient()
                indices = sample_indices(gradient.flatten(), args.columns, rng, sampling=args.sampling)
                # The shift belongs to the preconditioner, while the objective stays the same.
                rhs = (gradient - args.fixed_damping * local).flatten()
                direction = fhan_block_update(
                    curvature.columns(indices), indices, rhs, local.flatten(), ridge, args.clp
                )
                if use_armijo:
                    # armijo evaluates w - step; the block update supplies the
                    # positive preconditioned gradient before the subtraction.
                    proposal = lr * direction.view_as(local)
                    objective_gradient = curvature.gradient()
                    if not bool((objective_gradient * proposal).sum() >= 0):
                        raise FloatingPointError("Damped fixed Armijo received a non-descent proposal")
                    step, evaluations = armijo(curvature, proposal, objective_gradient)
                    line_search_evals += evaluations
                    local.sub_(step)
                else:
                    local.add_(direction.view_as(local), alpha=-lr)
                count += 1
                samples += len(x)
                columns += len(indices)
            average.add_(local, alpha=1 / len(splits))
        weight.copy_(average)
        clients = len(splits)
        payload = clients * weight.numel() * weight.element_size()
        work = {
            "up_bytes": payload,
            "down_bytes": payload,
            "up_messages": clients,
            "down_messages": clients,
            "samples": samples,
            "gradient_evals": count,
            "sampled_columns": columns,
            "hvp_evals": columns,
        }
        if use_armijo:
            work.update(gradient_evals=2 * count, line_search_evals=line_search_evals)
        return work

    def fixed(loader, rnd):
        config = copy.copy(args)
        config.lr = args.lr * max(1, rnd - args.decay_start + 1) ** -args.step_decay
        if args.fixed_damping:
            return damped_fixed(loader, config.lr)
        return standard_round(
            model, list(range(len(splits))), loader, list(map(len, splits)), loss, config, device, None, rng
        )

    return fixed
