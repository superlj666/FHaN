"""Federated round operators for the historical bias-free CIFAR-100 MLP head."""

import torch

from fednw_core import fhan_block_update, sample_indices
from mlp_curvature import MlpPoint
from tnnls_head_curvature import cg
from tnnls_head_first_order import BatchedFirstOrder


def wire(weights, clients, up=1, down=1, scalars=0, searches=0):
    scalar = weights[0].element_size()
    size = sum(w.numel() for w in weights) * scalar
    return {"up_bytes": clients * (up * size + (scalars + searches) * scalar),
            "down_bytes": clients * (down + searches) * size,
            "up_messages": clients * (1 + searches), "down_messages": clients * (1 + searches)}


class MlpFirstOrder(BatchedFirstOrder):
    def __init__(self, model, train, splits, args, device):
        self.weights = tuple(model.parameters())
        self.train, self.splits, self.args, self.device = train, splits, args, device
        self.x = torch.stack([train.tensors[0][indices] for indices in splits]).to(device)
        self.y = torch.stack([train.tensors[1][indices] for indices in splits]).to(device)

    @torch.no_grad()
    def __call__(self, rnd):
        args = self.args
        clients, examples = self.y.shape
        local = tuple(w.expand(clients, -1, -1).clone() for w in self.weights)
        client_index = torch.arange(clients, device=self.device)[:, None]
        for epoch in range(args.local_epochs):
            perm = self.orders(rnd, epoch)
            features, labels = self.x[client_index, perm], self.y[client_index, perm]
            for x, y in zip(features.split(args.batch_size, 1), labels.split(args.batch_size, 1)):
                h = (x @ local[0].transpose(-1, -2)).relu()
                errors = (h @ local[1].transpose(-1, -2)).softmax(dim=-1)
                errors.scatter_add_(2, y.unsqueeze(-1), -torch.ones_like(errors[:, :, :1]))
                errors.div_(x.shape[1])
                first_errors = (errors @ local[1]) * (h > 0)
                gradients = (first_errors.transpose(-1, -2) @ x, errors.transpose(-1, -2) @ h)
                for w, reference, gradient in zip(local, self.weights, gradients):
                    if args.prox:
                        gradient.add_(w - reference, alpha=args.prox)
                    w.mul_(1 - args.lr * args.lam).add_(gradient, alpha=-args.lr)
        for reference, w in zip(self.weights, local):
            reference.copy_(w.mean(0))
        batches = (examples + args.batch_size - 1) // args.batch_size
        return wire(self.weights, clients) | {"samples": clients * examples * args.local_epochs,
                "gradient_evals": clients * batches * args.local_epochs, "hvp_evals": 0}


def solve_block(block, args, count, rng, residual):
    w = block.w
    gradient = block.loss_gradient()
    damping = args.residual_damping if residual else args.fixed_damping
    ridge = args.lam + damping
    indices = sample_indices(gradient.flatten(), count, rng, sampling=args.sampling)
    update = fhan_block_update(block.columns(indices), indices, (gradient - damping * w).flatten(),
                               w.flatten(), ridge, args.clp).view_as(w)
    if not residual:
        return update, 0, False, 0., 0.

    target = gradient + args.lam * w
    norm = float(target.norm())
    if norm == 0.:
        return torch.zeros_like(target), 0, False, 0., 0.
    cap = min(args.residual_cap, args.residual_scale * norm**args.residual_power)

    def matvec(v):
        return block.matvec(v) + damping * v

    error = float((target - matvec(update)).norm())
    calls = 1
    correction = error > cap * norm
    if correction:
        update, work, error = cg(matvec, target, rtol=cap / 2, max_iter=args.cg_max_iter, initial=update)
        calls += work
    if not error <= cap * norm:
        raise FloatingPointError(f"MLP block solve exceeded its residual cap: {error / norm:g} > {cap:g}")
    return update, calls, correction, error / norm, error / (cap * norm)


def backtrack(objective, weights, direction, gradient, scale):
    original = objective(weights)
    decrease = sum((g * d).sum() for g, d in zip(gradient, direction)) * 1e-4
    for evaluation in range(1, 26):
        candidate = tuple(w - scale * d for w, d in zip(weights, direction))
        if bool(objective(candidate) <= original - scale * decrease):
            return candidate, evaluation, scale
        scale *= .5
    raise FloatingPointError("MLP Armijo line search exhausted 25 candidates")


class LocalCurvature:
    def __init__(self, model, args, rng, clients):
        self.weights = tuple(model.parameters())
        self.args, self.rng, self.clients = args, rng, clients
        self.momentum = self.diagonal = None
        if args.method == "fedsophia":
            self.momentum = [tuple(torch.zeros_like(w) for w in self.weights) for _ in range(clients)]
            self.diagonal = [tuple(torch.zeros_like(w) for w in self.weights) for _ in range(clients)]

    @torch.no_grad()
    def __call__(self, loader, rnd):
        args, weights = self.args, self.weights
        average = [torch.zeros_like(w) for w in weights]
        method = args.method
        residual = method == "fhan_residual"
        sophia = method == "fedsophia"
        mixed = method == "fedpm"
        if mixed:
            factor_sum = [w.new_zeros((w.shape[1], w.shape[1])) for w in weights]
        budget = [max(args.columns, int(args.block_rate * w.numel())) for w in weights]
        scale = args.lr * max(1, rnd - args.decay_start + 1) ** -args.step_decay
        visits = batches = columns = calls = refined = accepted = searches = 0
        max_relative = max_ratio = scale_sum = 0.
        for cid in range(self.clients):
            local = tuple(w.clone() for w in weights)
            for x, y in loader(cid):
                point = MlpPoint(x.to(weights[0].device), y.to(weights[0].device), local, args.lam)
                if sophia or mixed:
                    gradient = tuple(g + args.lam * w for g, w in zip(point.gradient(), local))
                if mixed:
                    inputs = (point.x, point.hidden)
                    factors = tuple((a.T @ a / len(a)) for a in inputs)
                    for factor in factors:
                        factor.diagonal().add_(args.damping)
                    direction = tuple(torch.linalg.solve(factor, g.T).T for factor, g in zip(factors, gradient))
                elif sophia:
                    first, diag = self.momentum[cid], self.diagonal[cid]
                    for avg, g in zip(first, gradient):
                        avg.lerp_(g, 1 - args.sophia_beta1)
                    if (rnd - 1) % args.sophia_period == 0:
                        targets = torch.multinomial(point.p, 1, generator=self.rng).flatten()
                        for estimate, g in zip(diag, point.gradient(targets)):
                            estimate.lerp_(g.square() * len(y), 1 - args.sophia_beta2)
                        visits += len(y)
                    direction = tuple((a / (b + args.lam)).clamp(-args.rho, args.rho) for a, b in zip(first, diag))
                else:
                    blocks = point.blocks()
                    solved = [solve_block(block, args, k, self.rng, residual) for block, k in zip(blocks, budget)]
                    direction = tuple(row[0] for row in solved)
                    columns += sum(budget)
                    for _, work, corrected, relative, ratio in solved:
                        calls += work
                        refined += int(corrected)
                        accepted += int(work > 0 and not corrected)
                        max_relative = max(max_relative, relative)
                        max_ratio = max(max_ratio, ratio)
                if residual and args.step_rule == "armijo":
                    gradient = tuple(g + args.lam * w for g, w in zip(point.gradient(), local))
                    local, evaluated, applied_scale = backtrack(point.objective, local, direction, gradient, scale)
                    searches += evaluated
                else:
                    local = tuple(w - scale * d for w, d in zip(local, direction))
                    applied_scale = scale
                scale_sum += applied_scale
                batches += 1
                visits += len(y)
            if mixed:
                for total, factor_total, w, factor in zip(average, factor_sum, local, factors):
                    total.add_(w @ factor)
                    factor_total.add_(factor)
            else:
                for total, w in zip(average, local):
                    total.add_(w, alpha=1 / self.clients)
        messages = wire(weights, self.clients)
        if mixed:
            average = [torch.linalg.solve(factor, w.T).T for factor, w in zip(factor_sum, average)]
            messages["up_bytes"] += self.clients * sum(w.shape[1]**2 * w.element_size() for w in weights)
        for target, w in zip(weights, average):
            target.copy_(w)
        return messages | {"samples": visits, "gradient_evals": batches, "sampled_columns": columns,
                "hvp_evals": calls + columns, "local_steps": 2 * batches, "nyström_accepted": accepted,
                "cg_refinements": refined, "additional_hvp": calls, "max_relative_residual": max_relative,
                "max_residual_to_tolerance": max_ratio, "line_search_evals": searches, "step_scale_sum": scale_sum}


def select_mlp_operator(model, train, splits, args, device, rng, loss):
    if args.method in ("fedavg", "fedprox"):
        operator = MlpFirstOrder(model, train, splits, args, device)
        return lambda _, rnd: operator(rnd)
    return LocalCurvature(model, args, rng, len(splits))
