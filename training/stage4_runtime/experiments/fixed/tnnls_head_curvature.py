"""Analytic derivatives for a fixed, bias-free softmax head."""

import torch


class SoftmaxCurvature:
    """Hessian of mean cross entropy plus ridge, at one fixed client point."""

    def __init__(self, x, y, w, ridge):
        self.x = x
        self.y = y
        self.w = w
        self.ridge = ridge
        self.p = (x @ w.T).softmax(dim=1)

    def loss_gradient(self):
        probabilities = self.p.clone()
        probabilities[torch.arange(len(self.y), device=self.y.device), self.y] -= 1
        return probabilities.T @ self.x / len(self.x)

    def gradient(self):
        return self.loss_gradient() + self.ridge * self.w

    def matvec(self, v):
        scores = self.x @ v.T
        transformed = self.p * (scores - (self.p * scores).sum(dim=1, keepdim=True))
        return transformed.T @ self.x / len(self.x) + self.ridge * v

    def diagonal(self):
        return (self.p * (1 - self.p)).T @ self.x.square() / len(self.x) + self.ridge

    def columns(self, indices):
        """Unregularized Hessian rows for the chosen flat weight coordinates."""
        classes, width = self.w.shape
        cls = indices // width
        features = indices % width
        direction = torch.nn.functional.one_hot(cls, classes).to(self.w.dtype)
        scalars = self.p[:, cls] * self.x[:, features] / len(self.x)
        v = scalars.T.unsqueeze(-1) * (direction[:, None, :] - self.p)
        return (v.transpose(1, 2) @ self.x).reshape(len(indices), -1)

    def dense(self):
        classes, width = self.w.shape
        block = torch.empty((classes, width, classes, width), device=self.w.device, dtype=self.w.dtype)
        for c in range(classes):
            coefficient = -self.p[:, c:c + 1] * self.p
            coefficient[:, c] += self.p[:, c]
            weighted = coefficient.T[:, :, None] * self.x
            block[c] = (self.x.T @ weighted / len(self.x)).transpose(0, 1)
        hessian = block.view(self.w.numel(), self.w.numel())
        hessian = (hessian + hessian.T) * 0.5
        hessian.diagonal().add_(self.ridge)
        return hessian

    def objective(self):
        loss = torch.nn.functional.cross_entropy(self.x @ self.w.T, self.y)
        return loss + self.ridge * self.w.square().sum() / 2


def cg(matvec, rhs, *, rtol, atol=0.0, max_iter=200, initial=None):
    """Solve an SPD system without an explicit Hessian, verifying the final residual."""
    solution = torch.zeros_like(rhs) if initial is None else initial.clone()
    residual = rhs.clone() if initial is None else rhs - matvec(solution)
    work = int(initial is not None)
    tolerance = max(atol, rtol * float(rhs.norm()))
    squared = residual.square().sum()
    direction = residual.clone()
    for _ in range(max_iter):
        if float(squared.sqrt()) <= tolerance:
            break
        transformed = matvec(direction)
        work += 1
        curvature = (direction * transformed).sum()
        if not bool(torch.isfinite(curvature) & (curvature > 0)):
            raise FloatingPointError("CG encountered a nonpositive or nonfinite curvature value")
        step = squared / curvature
        solution.add_(step * direction)
        residual.sub_(step * transformed)
        next_squared = residual.square().sum()
        direction.mul_(next_squared / squared).add_(residual)
        squared = next_squared
    residual_norm = float((rhs - matvec(solution)).norm())
    return solution, work + 1, residual_norm
