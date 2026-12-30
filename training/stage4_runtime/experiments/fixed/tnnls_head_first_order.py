"""Execute independent equal-size linear-head clients in a batched CUDA kernel."""

import torch
from torch import nn

from tnnls_run import client_loader


class BatchedFirstOrder:
    def __init__(self, model, train, splits, args, device):
        if not isinstance(model, nn.Linear) or model.bias is not None:
            raise ValueError("Batched clients require a bias-free linear model.")
        self.model = model
        self.train = train
        self.splits = splits
        self.args = args
        self.device = device
        self.x = torch.stack([train.tensors[0][indices] for indices in splits]).to(device)
        self.y = torch.stack([train.tensors[1][indices] for indices in splits]).to(device)

    def orders(self, round_index, epoch_index):
        ordering = []
        for client, indices in enumerate(self.splits):
            loader = client_loader(self.train, indices, self.args.batch_size, self.args.seed,
                                   round_index, client, epoch=epoch_index)
            # DataLoader consumes one base-seed draw before asking its sampler for the order.
            torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
            ordering.append(list(loader.sampler))
        return torch.tensor(ordering, device=self.device)

    @torch.no_grad()
    def __call__(self, round_index):
        args = self.args
        width = args.batch_size
        clients, examples = self.y.shape
        global_weight = self.model.weight
        local = global_weight.expand(clients, -1, -1).clone()
        client_index = torch.arange(clients, device=self.device)[:, None]
        for epoch in range(args.local_epochs):
            perm = self.orders(round_index, epoch)
            features = self.x[client_index, perm]
            labels = self.y[client_index, perm]
            for start in range(0, examples, width):
                x = features[:, start:start + width]
                y = labels[:, start:start + width]
                scores = torch.bmm(x, local.transpose(1, 2)).softmax(dim=2)
                scores.scatter_add_(2, y.unsqueeze(-1), -torch.ones_like(scores[:, :, :1]))
                gradient = torch.bmm(scores.transpose(1, 2), x).div_(x.shape[1])
                if args.prox:
                    gradient.add_(local - global_weight, alpha=args.prox)
                local.mul_(1 - args.lr * args.wd).add_(gradient, alpha=-args.lr)
        global_weight.copy_(local.mean(dim=0))
        payload = global_weight.numel() * global_weight.element_size()
        return {"up_bytes": clients * payload, "down_bytes": clients * payload,
                "up_messages": clients, "down_messages": clients, "hvp_evals": 0,
                "samples": clients * examples * args.local_epochs,
                "gradient_evals": clients * ((examples+width-1)//width) * args.local_epochs}
