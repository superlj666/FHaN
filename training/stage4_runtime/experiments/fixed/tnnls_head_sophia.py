"""Fed-Sophia with the Gauss–Newton–Bartlett diagonal estimator."""

import torch

from tnnls_head_curvature import SoftmaxCurvature
from tnnls_run import PhaseTimes


class SophiaRounds:
    def __init__(self, model, args, device, rng, clients):
        self.weight = model.weight
        self.args = args
        self.device = device
        self.rng = rng
        self.momentum = [torch.zeros_like(self.weight) for _ in range(clients)]
        self.diagonal = [torch.zeros_like(self.weight) for _ in range(clients)]

    @torch.no_grad()
    def __call__(self, loader, t):
        args = self.args
        clients = len(self.momentum)
        timer = PhaseTimes(self.device)
        samples = gradient_evals = auxiliary = 0
        refresh = (t - 1) % args.sophia_period == 0
        avg = torch.zeros_like(self.weight)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        for cid in range(clients):
            local = self.weight.clone()
            first, second = self.momentum[cid], self.diagonal[cid]
            for x, y in loader(cid):
                with timer.measure("transfer"):
                    x, y = x.to(self.device), y.to(self.device)
                with timer.measure("gradient"):
                    empirical = SoftmaxCurvature(x, y, local, args.lam)
                    first.lerp_(empirical.gradient(), 1 - args.sophia_beta1)
                samples += len(x)
                gradient_evals += 1
                if refresh:
                    with timer.measure("curvature"):
                        pseudo = torch.multinomial(empirical.p, 1, generator=self.rng).flatten()
                        noise = empirical.p.clone()
                        noise[torch.arange(len(y), device=y.device), pseudo] -= 1
                        gnb = (noise.T @ x / len(x)).square() * len(x)
                        second.lerp_(gnb, 1 - args.sophia_beta2)
                    samples += len(x)
                    gradient_evals += 1
                    auxiliary += 1
                with timer.measure("solve"):
                    # Use the common regularized objective instead of a second decoupled decay.
                    direction = (first / (second + args.lam).clamp_min(1e-12)).clamp(-args.rho, args.rho)
                    local.sub_(direction, alpha=args.lr)
            avg.add_(local, alpha=1 / clients)
        with timer.measure("aggregation"):
            self.weight.copy_(avg)
        payload = clients * self.weight.numel() * self.weight.element_size()
        cuda = self.device.type == "cuda"
        return dict(up_bytes=payload, down_bytes=payload, up_messages=clients, down_messages=clients,
                    samples=samples, auxiliary_gradient_evals=auxiliary, gradient_evals=gradient_evals, hvp_evals=0,
                    process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device) if cuda else None,
                    process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device) if cuda else None,
                    **{f"{name}_s": elapsed for name, elapsed in timer.finish().items()})
