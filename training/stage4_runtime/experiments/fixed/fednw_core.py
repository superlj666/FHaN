#!/usr/bin/env python3
"""FHaN fixed core operator (canonical, model-agnostic).

The sampled columns retain their original coordinates. The objective
regularizer is applied exactly once, and each batch updates the local model.

Parameter semantics (lam roles kept distinct):
  lam  = lambda_reg : objective regularization weight (RHS g + lam w)
  clp  = lambda_s   : singular-value smoothing (eq. 11), clp=0 -> plain pinv
"""
from __future__ import annotations

from contextlib import nullcontext

import torch


def sample_indices(grad: torch.Tensor, d: int, generator: torch.Generator | None = None,
                   *, sampling: str = "gradient") -> torch.Tensor:
    """Sample by squared gradient magnitude, then fill any remaining budget uniformly."""
    d = min(d, grad.numel())
    if sampling == "uniform":
        return torch.randperm(grad.numel(), device=grad.device, generator=generator)[:d]
    if sampling != "gradient":
        raise ValueError(f"Unknown column sampling rule: {sampling}")
    g2 = grad.detach().double() ** 2
    mass = g2.sum()
    if not torch.isfinite(mass).item():
        raise FloatingPointError("Non-finite gradient-sampling weights")
    weights = torch.where(mass == 0, 1.0, g2 / mass.clamp_min(torch.finfo(g2.dtype).tiny))
    positive_count = int(torch.count_nonzero(weights).item())
    selected = torch.multinomial(weights, min(d, positive_count), replacement=False, generator=generator)
    if positive_count >= d:
        return selected
    zero_weights = (weights == 0).to(weights.dtype)
    extra = torch.multinomial(zero_weights, d - positive_count, replacement=False, generator=generator)
    return torch.cat((selected, extra))


def hessian_columns(loss: torch.Tensor, param: torch.Tensor, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (Hcols, grad): Hcols[i, :] = d(grad[idx[i]]) / dparam  (d×D), original coordinates.

    One Hessian column costs one extra backward pass (disclosed in paper P4).
    """
    g = torch.autograd.grad(loss, param, create_graph=True)[0]
    Hcols = torch.empty((idx.numel(), param.numel()), dtype=param.dtype, device=param.device)
    for i, ix in enumerate(idx.tolist()):
        Hcols[i, :] = torch.autograd.grad(g.reshape(-1)[ix], param, retain_graph=True)[0].reshape(-1)
    return Hcols, g.reshape(-1).detach()


def fhan_block_update(Hcols: torch.Tensor, idx: torch.Tensor, g: torch.Tensor, w: torch.Tensor,
                      lam: float, clp: float, *, diagnostics: dict | None = None) -> torch.Tensor:
    """FHaN update for one parameter block (eq. 10 with RHS g + lam*w).

    Hcols: (d, D) sampled Hessian rows w.r.t. this block's gradient coordinates
           (i.e., H_{dD}); idx: the sampled coordinate indices (into this block).
    g, w:  block gradient and current block parameters (D,).
    """
    D = w.numel()
    rhs = g + lam * w                                   # C3: paper operator RHS
    W = Hcols[:, idx]                                   # C2: explicit (d, d), no swap
    H_mid = 0.5 * (W + W.T)                             # symmetrize (H_mid must be symmetric)
    H_mid = H_mid + (1.0 / lam) * (Hcols @ Hcols.T)
    U, S, Vh = torch.linalg.svd(H_mid.double())
    if clp == 0:
        tolerance = S.max() * S.numel() * torch.finfo(S.dtype).eps
        keep = S > tolerance
        inverse_values = torch.where(keep, S, 1.0).reciprocal() * keep
    else:
        inverse_values = (S.square() + clp).rsqrt()
    H_mid_inv = ((Vh.T * inverse_values) @ U.T).to(Hcols.dtype)
    p1 = Hcols @ rhs
    update = (1.0 / lam) * (rhs - (1.0 / lam) * (Hcols.T @ (H_mid_inv @ p1)))
    if diagnostics is not None:
        diagnostics.update(
            singular_values=S.detach().cpu().tolist(),
            retained_rank=int(keep.sum()) if clp == 0 else S.numel(),
            direction_norm=float(update.norm()),
        )
    return update


def fhan_step(model, loss_fn, batch, lam: float, clp: float, rate: float, lr: float,
              dmin: int = 1, generator: torch.Generator | None = None, *,
              sampling: str = "gradient", measure=None) -> dict[str, torch.Tensor]:
    """One local FHaN step over a batch: per-parameter-block sampling + update.

    dmin: per-block minimum number of sampled columns (avoids starvation of
    small blocks under a global rate; default 1 = original behavior).
    Returns {param_name: delta} with delta = lr * Δw (already applied to the
    local model, R1-2), for the client to aggregate across its batches.
    """
    x, y = batch
    scope = measure if measure is not None else lambda _: nullcontext()
    with scope("forward"):
        loss = loss_fn(model(x), y)
    deltas = {}
    # Phase 1: compute every block's update at the SAME iterate. The shared
    # autograd graph must stay intact until all blocks are processed — an
    # in-place update of an earlier block would invalidate the backward pass
    # of any later block whose gradient path crosses it (e.g. attention
    # blocks: norm1's grad backprops through proj, listed earlier).
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        with scope("gradient"):
            g = torch.autograd.grad(loss, p, create_graph=True)[0].reshape(-1)
        with scope("curvature"):
            d = min(p.numel(), max(dmin, int(rate * p.numel())))
            idx = sample_indices(g.detach(), d, generator, sampling=sampling)
            Hcols = torch.empty((idx.numel(), p.numel()), dtype=p.dtype, device=p.device)
            for i, ix in enumerate(idx.tolist()):
                Hcols[i, :] = torch.autograd.grad(g[ix], p, retain_graph=True)[0].reshape(-1)
        with scope("solve"):
            upd = fhan_block_update(Hcols, idx, g.detach(), p.detach().reshape(-1), lam, clp)
        deltas[name] = (lr * upd).reshape_as(p)
    # Phase 2: apply after all blocks are computed (numerically identical to
    # the previous immediate-apply version for MLP/CNN chains, where each
    # block's grad/Hessian depends only on later-listed blocks).
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in deltas:
                p.add_(-deltas[name])
    return {name: d.clone() for name, d in deltas.items()}


def aggregate(global_model, local_deltas: list[dict[str, torch.Tensor]],
              weights: list[float]) -> None:
    """Server aggregation: w <- w - sum_j (|D_j|/|D|) * delta_j  (R1-1: weight by client id)."""
    with torch.no_grad():
        for name, p in global_model.named_parameters():
            total = torch.zeros_like(p)
            for delta, wj in zip(local_deltas, weights):
                total += wj * delta[name]
            p.add_(-total)
