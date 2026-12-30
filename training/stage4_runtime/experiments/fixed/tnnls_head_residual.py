"""Residual-controlled FHaN for the bias-free softmax head."""

import copy
import math

import torch

from fednw_core import fhan_block_update, sample_indices
from tnnls_head_curvature import SoftmaxCurvature, cg
from tnnls_head_newton import armijo


RESIDUAL_FIELDS = (
    "local_steps", "nyström_accepted", "cg_refinements", "fp64_retries",
    "sampled_columns", "additional_hvp", "max_relative_residual", "max_residual_to_tolerance",
    "line_search_evals", "step_scale_sum",
    "cg_iterations", "residual_check_hvp",
)


class AnchoredCurvature(SoftmaxCurvature):
    """Softmax ridge objective plus a proximal term centered at the round start."""

    def __init__(self, x, y, w, ridge, anchor, strength):
        super().__init__(x, y, w, ridge)
        self.anchor = anchor
        self.strength = strength

    def at(self, w):
        return anchored_curvature(self.x, self.y, w, self.ridge, self.anchor, self.strength)

    def gradient(self):
        return super().gradient().add(self.w - self.anchor, alpha=self.strength)

    def matvec(self, v):
        return super().matvec(v).add(v, alpha=self.strength)

    def objective(self):
        return super().objective() + self.strength * (self.w - self.anchor).square().sum() / 2


def anchored_curvature(x, y, w, ridge, anchor, strength):
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("prox_anchor must be finite and nonnegative")
    if strength:
        return AnchoredCurvature(x, y, w, ridge, anchor, strength)
    return SoftmaxCurvature(x, y, w, ridge)


def nystrom_inverse(columns, indices, ridge, epsilon):
    """Return the inverse of ridge*I + C.T @ W_reg^-1 @ C.

    Project the symmetric sampled block onto the PSD cone and add a positive
    diagonal shift. The thin spectrum gives the inverse on the sampled row
    space and its orthogonal complement using no additional Hessian products.
    """
    if not (math.isfinite(ridge) and ridge > 0 and math.isfinite(epsilon) and epsilon >= 0):
        raise ValueError("Nyström-PCG requires a positive ridge and nonnegative regularization")
    if not len(indices):
        raise ValueError("Nyström-PCG requires at least one sampled column")
    small_device = "cpu" if columns.device.type == "mps" else columns.device
    block = columns[:, indices].to(device=small_device, dtype=torch.float64)
    values, basis = torch.linalg.eigh((block + block.T) / 2)
    floor = max(epsilon, torch.finfo(columns.dtype).eps * float(values.abs().max()),
                torch.finfo(torch.float64).eps)
    # Work in W's eigenbasis. This factor has the same Gram matrix as W_reg^-1/2 @ C.
    whitened = (values.clamp_min(0.) + floor).rsqrt()[:, None] * (basis.T @ columns.to(block))
    _, singular_values, row_basis = torch.linalg.svd(whitened, full_matrices=False)
    eigenvalues = singular_values.square()
    positive = eigenvalues > 0
    row_basis = row_basis[positive]
    shifted = ridge + eigenvalues[positive]

    def apply(vector):
        flat = vector.reshape(-1).to(block)
        coefficients = row_basis @ flat
        perpendicular = flat - row_basis.T @ coefficients
        # Preserve the inverse eigenvalues along the row space through the output cast.
        return (perpendicular / ridge + row_basis.T @ (coefficients / shifted)).to(vector).view_as(vector)

    return apply


def pcg(matvec, rhs, precondition, initial, residual, *, rtol, max_iter):
    """PCG with a caller-supplied initial residual and an explicit final check."""
    solution = initial.clone()
    residual = residual.clone()
    tolerance = rtol * float(rhs.norm())
    z = precondition(residual)
    direction = z.clone()
    rz = (residual * z).sum()
    iterations = 0
    for _ in range(max_iter):
        if float(residual.norm()) <= tolerance:
            break
        if not bool(torch.isfinite(rz) & (rz > 0)):
            raise FloatingPointError("PCG encountered a nonpositive or nonfinite preconditioned norm")
        transformed = matvec(direction)
        iterations += 1
        curvature = (direction * transformed).sum()
        if not bool(torch.isfinite(curvature) & (curvature > 0)):
            raise FloatingPointError("PCG encountered a nonpositive or nonfinite curvature value")
        step = rz / curvature
        solution.add_(step * direction)
        residual.sub_(step * transformed)
        z = precondition(residual)
        next_rz = (residual * z).sum()
        direction.mul_(next_rz / rz).add_(z)
        rz = next_rz
    return solution, iterations, float((rhs - matvec(solution)).norm())


def residual_step(curvature, args, rng, *, diagnostics=None):
    mode = getattr(args, "cg_mode", "warm_cg")
    if mode not in ("warm_cg", "zero_cg", "nystrom_pcg"):
        raise ValueError(f"Unknown CG mode: {mode}")
    gradient = curvature.loss_gradient()
    rhs = -gradient - curvature.ridge * curvature.w
    strength = getattr(curvature, "strength", 0.)
    if strength:
        rhs.add_(curvature.w - curvature.anchor, alpha=-strength)
    damping = getattr(args, "residual_damping", 0.0)

    def matvec(vector):
        return curvature.matvec(vector) + damping * vector if damping else curvature.matvec(vector)

    checks = iterations = 0

    def result(direction, sampled, refined, retry, relative, ratio):
        if diagnostics is not None:
            diagnostics.update(cg_iterations=iterations, residual_check_hvp=checks, regularized_rhs=rhs)
        return direction, sampled, checks + iterations, refined, retry, relative, ratio

    norm = float(rhs.norm())
    if not math.isfinite(norm):
        raise FloatingPointError("Nonfinite regularized gradient")
    if norm == 0:
        return result(rhs, 0, 0, 0, 0., 0.)
    theta = min(args.residual_cap, args.residual_scale * norm ** args.residual_power)
    limit = theta * norm
    direction = None
    sampled = 0
    if mode != "zero_cg":
        indices = sample_indices(gradient.flatten(), args.columns, rng, sampling=args.sampling)
        sampled = len(indices)
        columns = curvature.columns(indices)
        ridge = curvature.ridge + damping + strength
        if mode == "nystrom_pcg":
            precondition = nystrom_inverse(columns, indices, ridge, args.clp)
            direction = precondition(rhs)
        else:
            solve_rhs = gradient - damping * curvature.w if damping else gradient
            if strength:
                solve_rhs = solve_rhs - strength * curvature.anchor
            direction = -fhan_block_update(columns, indices, solve_rhs.flatten(),
                                           curvature.w.flatten(), ridge, args.clp).view_as(rhs)
        initial_residual = rhs - matvec(direction)
        checks += 1
        residual = float(initial_residual.norm())
        if residual <= limit:
            return result(direction, sampled, 0, 0, residual / norm, residual / limit)

    if mode == "nystrom_pcg":
        direction, iterations, residual = pcg(matvec, rhs, precondition, direction, initial_residual,
                                               rtol=theta / 2, max_iter=args.cg_max_iter)
        checks += 1
    else:
        cg_checks = 1 + int(direction is not None)
        direction, work, residual = cg(matvec, rhs, rtol=theta / 2,
                                       max_iter=args.cg_max_iter, initial=direction)
        checks += cg_checks
        iterations += work - cg_checks

    retry = int(not residual <= limit)
    if retry:
        device = "cpu" if rhs.device.type == "mps" else rhs.device
        x = curvature.x.to(device=device, dtype=torch.float64)
        y = curvature.y.to(device)
        w = curvature.w.to(device=device, dtype=torch.float64)
        anchor = curvature.anchor.to(w) if strength else None
        accurate = anchored_curvature(x, y, w, curvature.ridge, anchor, strength)

        def accurate_matvec(vector):
            return accurate.matvec(vector) + damping * vector

        refined, work, _ = cg(accurate_matvec, rhs.to(w), rtol=theta / 2,
                              max_iter=args.cg_max_iter, initial=direction.to(w))
        direction = refined.to(rhs)
        residual = float((rhs - matvec(direction)).norm())
        checks += 3
        iterations += work - 2
    if not residual <= limit:
        raise FloatingPointError(f"Unaccepted Newton step: relative residual {residual / norm:g}, tolerance {theta:g}")
    return result(direction, sampled, 1, retry, residual / norm, residual / limit)


class ResidualRounds:
    def __init__(self, model, sizes, args, device, rng):
        self.model = model
        self.sizes = sizes
        self.total = sum(sizes)
        self.args = args
        self.device = device
        self.rng = rng

    @torch.no_grad()
    def __call__(self, loader_for, rnd):
        weight = self.model.weight
        displacement = torch.zeros_like(weight)
        samples = batches = columns = hvps = refined = retries = accepted = 0
        max_residual = max_ratio = step_scale_sum = 0.0
        line_search_evals = cg_iterations = residual_check_hvp = 0
        args = self.args
        if rnd <= args.warmup_rounds:
            args = copy.copy(args)
            args.lr = .10
            args.residual_damping = 0.
            args.residual_cap = .25
            args.step_rule = "constant"
        scale = args.lr * max(1, rnd - args.decay_start + 1) ** -args.step_decay
        strength = getattr(args, "prox_anchor", 0.)
        diagnostics = {}
        for cid, size in enumerate(self.sizes):
            local = weight.clone()
            for x, y in loader_for(cid):
                curvature = anchored_curvature(x.to(self.device), y.to(self.device), local,
                                               self.args.lam, weight, strength)
                step, sampled, calls, used_cg, retry, residual, ratio = residual_step(
                    curvature, args, self.rng, diagnostics=diagnostics
                )
                cg_iterations += diagnostics["cg_iterations"]
                residual_check_hvp += diagnostics["residual_check_hvp"]
                applied_scale = scale
                if args.step_rule == "armijo" and calls:
                    step, evaluations = armijo(curvature, -scale * step, -diagnostics["regularized_rhs"],
                                               at=curvature.at if strength else None)
                    step = -step
                    applied_scale *= 0.5 ** (evaluations - 2)
                    line_search_evals += evaluations
                else:
                    step = scale * step
                local.add_(step)
                step_scale_sum += applied_scale
                samples += len(y)
                batches += 1
                columns += sampled
                hvps += calls
                refined += used_cg
                retries += retry
                accepted += int(calls > 0 and not used_cg)
                max_residual = max(max_residual, residual)
                max_ratio = max(max_ratio, ratio)
            displacement.add_(weight - local, alpha=size / self.total)
        weight.sub_(displacement)
        clients = len(self.sizes)
        payload = weight.numel() * weight.element_size() * clients
        return {
            "up_bytes": payload, "down_bytes": payload, "up_messages": clients, "down_messages": clients,
            "samples": samples, "gradient_evals": batches, "hvp_evals": columns + hvps,
            "local_steps": batches, "nyström_accepted": accepted, "cg_refinements": refined,
            "fp64_retries": retries, "sampled_columns": columns, "additional_hvp": hvps,
            "max_relative_residual": max_residual, "max_residual_to_tolerance": max_ratio,
            "line_search_evals": line_search_evals, "step_scale_sum": step_scale_sum,
            "cg_iterations": cg_iterations, "residual_check_hvp": residual_check_hvp,
        }
