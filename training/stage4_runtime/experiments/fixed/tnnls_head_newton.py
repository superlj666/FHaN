"""Linear-head implementations of LocalNewton and FedNew/FedNS algorithms 1."""

import torch

from tnnls_head_curvature import SoftmaxCurvature, cg
from tnnls_run import PhaseTimes


def srht_factor(curvature, rows, rng):
    """Sketch a softmax Hessian factor using zero-padded SRHT."""
    n, classes = curvature.p.shape
    count = n * classes
    padded = 1 << (count - 1).bit_length()
    if not 0 < rows <= padded:
        raise ValueError(f"Sketch size {rows} is outside the padded dimension {padded}.")
    device = curvature.w.device
    subset = torch.randperm(padded, device=device, generator=rng)[:rows]
    indices = torch.arange(count, device=device)
    signs = 1 - 2 * torch.randint(2, (count,), device=device, generator=rng)
    parity = subset[:, None] & indices[None, :]
    for bits in (32, 16, 8, 4, 2, 1):
        parity = parity ^ (parity >> bits)
    sketch = ((1 - 2 * (parity & 1)) * signs).to(curvature.w.dtype)
    sketch = sketch.reshape(rows, n, classes) / (rows * n) ** 0.5
    q = curvature.p.sqrt()
    # B=(I-qqᵀ)diag(q) is a square-root factor with BᵀB=diag(p)-ppᵀ.
    weighted = (sketch - (sketch * q).sum(dim=-1, keepdim=True) * q) * q
    return (weighted.transpose(1, 2) @ curvature.x).reshape(rows, -1)


def solve_sketch(gram_factor, gradient, ridge):
    # Woodbury evaluates the exact regularized system for the supplied sketch.
    dtype = gradient.dtype
    q = gram_factor.double()
    rhs = gradient.flatten().double()
    reduced = q @ q.T
    reduced.diagonal().add_(ridge)
    solution = (rhs - q.T @ torch.linalg.solve(reduced, q @ rhs)) / ridge
    return solution.view_as(gradient).to(dtype)


def solve_client(curvature, rhs, damping):
    def matvec(vector):
        return curvature.matvec(vector) + damping * vector

    step, calls, residual = cg(matvec, rhs, rtol=2e-5, atol=1e-8, max_iter=240)
    tolerance = max(1e-8, 3e-5 * float(rhs.norm()))
    if residual > tolerance and rhs.dtype == torch.float32:
        # Recursive CG residuals can drift in float32 on ill-conditioned heads.
        # Refine the same linear system without changing the damping or tolerance.
        accurate = SoftmaxCurvature(curvature.x.double(), curvature.y,
                                    curvature.w.double(), curvature.ridge)

        def accurate_matvec(vector):
            return accurate.matvec(vector) + damping * vector

        step, refinement_calls, residual = cg(accurate_matvec, rhs.double(), rtol=2e-5,
                                               atol=1e-8, max_iter=240, initial=step.double())
        calls += refinement_calls
        step = step.to(rhs.dtype)
        residual = float((rhs.double() - accurate_matvec(step.double())).norm())
        calls += 1
    if residual > tolerance:
        raise FloatingPointError(f"Unresolved client linear system, residual {residual:.6g}")
    return step, calls


def armijo(curvature, direction, gradient, *, at=None):
    baseline = curvature.objective()
    slope = (gradient * direction).sum()
    for i in range(25):
        step = 0.5 ** i
        weight = curvature.w - step * direction
        candidate = (SoftmaxCurvature(curvature.x, curvature.y, weight, curvature.ridge)
                     if at is None else at(weight))
        if bool(candidate.objective() <= baseline - 0.1 * step * slope):
            return step * direction, i + 2
    raise FloatingPointError("LocalNewton Armijo line search did not accept a step")


class NewtonRounds:
    def __init__(self, model, train, splits, args, device, rng):
        self.model = model
        self.args = args
        self.device = device
        self.rng = rng
        x, y = train.tensors
        self.data = [(x[idx].to(device), y[idx].to(device)) for idx in splits]
        self.dual = [torch.zeros_like(model.weight) for _ in splits] if args.method == "fednew" else []
        self.direction = torch.zeros_like(model.weight)
        if args.method == "fednl":
            size = model.weight.numel()
            self.hessian = model.weight.new_zeros((size, size))
            self.local_hessians = [torch.zeros_like(self.hessian) for _ in splits]
            self.triangle = torch.triu_indices(size, size, device=device)

    def learn_hessian(self, curvature, i):
        difference = curvature.dense() - self.local_hessians[i]
        norm = float(difference.norm())
        row, col = self.triangle
        upper = difference[row, col]
        scores = upper.abs() * torch.where(row == col, 1., 2. ** 0.5)
        retained = scores.topk(min(self.args.nl_entries, len(upper)), sorted=False).indices
        row, col = row[retained], col[retained]
        values = upper[retained] * self.args.nl_rate
        self.local_hessians[i][row, col] += values
        self.local_hessians[i][col, row] = self.local_hessians[i][row, col]
        self.hessian[row, col] += values / len(self.data)
        self.hessian[col, row] = self.hessian[row, col]
        # Symmetric entry positions are encoded with one int32 index and one value.
        return norm, len(retained) * (4 + values.element_size())

    @torch.no_grad()
    def __call__(self):
        method = self.args.method
        weight = self.model.weight
        clients = len(self.data)
        gradient = torch.zeros_like(weight)
        factors, directions = [], []
        hvp_evals = samples = 0
        tensor_bytes = weight.numel() * weight.element_size()
        timer = PhaseTimes(self.device)
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        if method == "fednl":
            previous_hessian = self.hessian.clone()
            mean_error, compressed_bytes = 0., 0
        for i, (x, y) in enumerate(self.data):
            with timer.measure("gradient"):
                curvature = SoftmaxCurvature(x, y, weight, self.args.lam)
                local_gradient = curvature.gradient()
            samples += len(x)
            if method == "fednl":
                with timer.measure("curvature"):
                    error, encoded_bytes = self.learn_hessian(curvature, i)
                    mean_error += error / clients
                    compressed_bytes += encoded_bytes
                with timer.measure("aggregation"):
                    gradient.add_(local_gradient, alpha=1 / clients)
                continue
            if method == "fedns":
                with timer.measure("curvature"):
                    factors.append(srht_factor(curvature, self.args.sketch, self.rng))
                with timer.measure("aggregation"):
                    gradient.add_(local_gradient, alpha=1 / clients)
                continue
            with timer.measure("solve"):
                if method == "fednew":
                    rhs = local_gradient - self.dual[i] + self.args.rho * self.direction
                    direction, calls = solve_client(curvature, rhs, self.args.damping + self.args.rho)
                else:
                    direction, calls = solve_client(curvature, local_gradient, 0.)
                    direction, searches = armijo(curvature, direction, local_gradient)
                    samples += searches * len(x)
                hvp_evals += calls
                samples += calls * len(x)
                directions.append(direction)

        with timer.measure("aggregation"):
            if method == "fedns":
                factor = torch.cat(factors) / clients ** 0.5
            elif method != "fednl":
                self.direction = torch.stack(directions).mean(dim=0)
                if method == "fednew":
                    for dual, direction in zip(self.dual, directions):
                        dual.add_(direction - self.direction, alpha=self.args.rho)
        with timer.measure("solve"):
            if method == "fedns":
                self.direction = solve_sketch(factor, gradient, self.args.lam)
            if method == "fednl":
                # FedNL Algorithm 1, server update option 2 uses the pre-update estimate.
                previous_hessian.diagonal().add_(mean_error)
                self.direction = torch.linalg.solve(previous_hessian, gradient.flatten()).view_as(weight)
        with timer.measure("aggregation"):
            weight.sub_(self.direction, alpha=self.args.lr if method == "fedns" else 1.)
        up_factor = self.args.sketch + 1 if method == "fedns" else 1
        # The FedNew pseudocode broadcasts both the updated model and its direction.
        down_factor = 2 if method == "fednew" else 1
        up_bytes = clients * tensor_bytes * up_factor
        if method == "fednl":
            up_bytes += compressed_bytes + clients * weight.element_size()
        return {
            "up_bytes": up_bytes,
            "down_bytes": clients * tensor_bytes * down_factor,
            "up_messages": clients,
            "down_messages": clients,
            "samples": samples,
            "gradient_evals": clients,
            "hvp_evals": hvp_evals,
            "dense_hessian_evals": clients if method == "fednl" else 0,
            "sketch_rows": self.args.sketch * clients if method == "fedns" else 0,
            "process_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if cuda else None,
            "process_peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if cuda else None,
            **{f"{name}_s": elapsed for name, elapsed in timer.finish().items()},
        }
