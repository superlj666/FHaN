"""Extra second-order baselines for the paired, frozen linear-head benchmark."""

import torch

from tnnls_head_curvature import SoftmaxCurvature


def wire(weight, clients, up=1, down=1, up_scalars=0, searches=0):
    element_bytes = weight.element_size()
    payload = weight.numel() * element_bytes
    return {
        "up_bytes": clients * (up * payload + (up_scalars + searches) * element_bytes),
        "down_bytes": clients * (down + searches) * payload,
        "up_messages": clients * (1 + int(up == 2 and down == 2) + searches),
        "down_messages": clients * (1 + int(up == 2 and down == 2) + searches),
        "line_search_evals": searches,
    }


class FedPM:
    def __init__(self, model, args, device, clients):
        self.weight = model.weight
        self.args = args
        self.device = device
        self.clients = clients

    @torch.no_grad()
    def __call__(self, loader_for):
        weight = self.weight
        features = weight.shape[1]
        mixed = torch.zeros_like(weight)
        total_cov = weight.new_zeros((features, features))
        batches = samples = 0
        for cid in range(self.clients):
            local = weight.clone()
            for x, y in loader_for(cid):
                x, y = x.to(self.device), y.to(self.device)
                grad = SoftmaxCurvature(x, y, local, self.args.lam).gradient()
                cov = x.T @ x / len(x)
                cov.diagonal().add_(self.args.damping)
                step = torch.linalg.solve(cov, grad.T).T
                local.add_(step, alpha=-self.args.lr)
                batches += 1
                samples += len(x)
            total_cov.add_(cov)
            mixed.add_(local @ cov)
        weight.copy_(torch.linalg.solve(total_cov, mixed.T).T)
        payload = wire(weight, self.clients)
        payload["up_bytes"] += self.clients * features ** 2 * weight.element_size()
        return payload | {"samples": samples, "gradient_evals": batches, "hvp_evals": 0}


def extra_round(model, train, splits, args, device, rng, loss_fn):
    if args.method == "fedpm":
        return FedPM(model, args, device, len(splits))
    raise ValueError(args.method)
