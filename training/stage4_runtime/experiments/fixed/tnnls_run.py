#!/usr/bin/env python3
"""Paired FHaN journal experiments, separate from the historical runner."""
from __future__ import annotations

import copy
from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from fednw_core import fhan_step
PHASES = ("transfer", "forward", "gradient", "curvature", "solve", "aggregation")
FIELDS = (
    "round", "correct", "count", "acc", "train_s", "eval_s", "train_s_cumulative", "up_bytes",
    "down_bytes", "up_messages", "down_messages", "up_bytes_cumulative", "down_bytes_cumulative",
    "samples", "gradient_evals", "hvp_evals", *(f"{phase}_s" for phase in PHASES),
    "client_peak_allocated_bytes", "server_peak_allocated_bytes", "process_peak_allocated_bytes",
    "process_peak_reserved_bytes",
)


def trainable(model):
    return ((n, p) for n, p in model.named_parameters() if p.requires_grad)


class PhaseTimes:
    def __init__(self, device):
        self.device = device
        self.seconds = defaultdict(float)
        self.events = []

    @contextmanager
    def measure(self, key):
        if self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            self.events.append((key, start, end))
        else:
            start = perf_counter()
            yield
            self.seconds[key] += perf_counter() - start

    def finish(self):
        sync(self.device)
        for key, start, end in self.events:
            self.seconds[key] += start.elapsed_time(end) / 1000.
        return self.seconds


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def client_loader(dataset, indices, bs, seed, rnd, cid, *, epoch=0):
    order_seed = [seed, 47, rnd, cid]
    if epoch:
        order_seed.append(epoch)
    words = np.random.SeedSequence(order_seed).generate_state(1, dtype=np.uint64)
    generator = torch.Generator().manual_seed(int(words[0]))
    return DataLoader(Subset(dataset, indices), batch_size=bs, shuffle=True, generator=generator)


@torch.inference_mode()
def standard_round(model, ids, loader_for, sizes, loss_fn, args, device, adam, sample_rng):
    cuda = device.type == "cuda"
    fhan = args.method == "fhan"
    prox = getattr(args, "prox", 0.0) if args.method == "fedprox" else 0.0
    times = PhaseTimes(device)
    params = dict(trainable(model))
    displacement = {n: torch.zeros_like(p) for n, p in params.items()}
    payload = sum(p.numel() * p.element_size() for p in params.values())
    columns = sum(min(p.numel(), max(args.dmin, int(args.rate * p.numel()))) for p in params.values())
    total = sum(sizes[c] for c in ids)
    batches = samples = client_peak = process_peak = reserved = 0
    for cid in ids:
        if cuda:
            client_start = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        local = copy.deepcopy(model).train()
        for x, y in loader_for(cid):
            with times.measure("transfer"):
                x, y = x.to(device), y.to(device)
            samples += y.numel()
            batches += 1
            if fhan:
                fhan_step(local, loss_fn, (x, y), lam=args.lam, clp=args.clp, rate=args.rate,
                          lr=args.lr, dmin=args.dmin, generator=sample_rng, sampling=args.sampling,
                          measure=times.measure)
            else:
                local.zero_grad(set_to_none=True)
                with times.measure("forward"):
                    loss = loss_fn(local(x), y)
                with times.measure("gradient"):
                    loss.backward()
                with torch.no_grad():
                    for name, p in trainable(local):
                        if prox:
                            p.grad.add_(p - params[name], alpha=prox)
                        p.mul_(1 - args.lr * args.wd).add_(p.grad, alpha=-args.lr)
        sync(device)
        if cuda:
            allocated = torch.cuda.max_memory_allocated(device)
            client_peak = max(client_peak, allocated - client_start)
            process_peak = max(process_peak, allocated)
            reserved = max(reserved, torch.cuda.max_memory_reserved(device))
        with torch.no_grad(), times.measure("aggregation"):
            for n, p in trainable(local):
                displacement[n].add_(params[n] - p, alpha=sizes[cid] / total)
        if cuda:
            process_peak = max(process_peak, torch.cuda.max_memory_allocated(device))
        del local, x, y, p
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad(), times.measure("aggregation"):
        if adam is not None:
            adam.apply(model, displacement, args.server_lr)
        else:
            for n, p in params.items():
                p.sub_(displacement[n])
    seconds = times.finish()
    server_peak = torch.cuda.max_memory_allocated(device) if cuda else None
    return {
        "up_bytes": len(ids) * payload, "down_bytes": len(ids) * payload,
        "up_messages": len(ids), "down_messages": len(ids), "samples": samples,
        "gradient_evals": batches * (len(params) if fhan else 1),
        "hvp_evals": batches * columns if fhan else 0,
        **{f"{phase}_s": seconds[phase] for phase in PHASES},
        "client_peak_allocated_bytes": client_peak if cuda else None,
        "server_peak_allocated_bytes": server_peak,
        "process_peak_allocated_bytes": max(process_peak, server_peak) if cuda else None,
        "process_peak_reserved_bytes": max(reserved, torch.cuda.max_memory_reserved(device)) if cuda else None,
    }


def baseline(args, model, loss_fn, device, generator):
    if args.method == "fonn":
        from tnnls_fonn import fonn_round
        def round_step(ids, loader_for):
            work = fonn_round(model, loss_fn, [loader_for(c) for c in ids], lr=args.lr, rho=args.rho,
                              columns=args.columns, generator=generator)
            return {
                "up_bytes": work.uplink_bytes, "down_bytes": work.downlink_bytes,
                "up_messages": work.uplink_messages, "down_messages": work.downlink_messages,
                "samples": work.sample_visits, "gradient_evals": work.gradient_backprops, "auxiliary_gradient_evals": work.curvature_backprops,
                "hvp_evals": work.hessian_backprops, "gradient_s": work.gradient_seconds,
                "curvature_s": work.curvature_seconds, "solve_s": work.solve_seconds,
                "aggregation_s": work.aggregation_seconds,
                **{k: getattr(work, k, None) for k in FIELDS if "peak_" in k},
            }
        return round_step
    if args.method == "nysfed":
        from tnnls_nysfed import NysFedState, nysfed_round
        state = NysFedState(model)
        def round_step(ids, loader_for):
            work = nysfed_round(model, ids, loader_for, state, lr=args.lr, columns=args.columns,
                                alpha=args.nys_alpha, rho=args.rho, generator=generator, device=device,
                                l2_reg=args.nys_l2, loss_fn=loss_fn)
            for old, new in (("gradient_seconds", "gradient_s"), ("curvature_seconds", "curvature_s"),
                             ("solve_seconds", "solve_s"), ("aggregation_seconds", "aggregation_s"),
                             ("uplink_bytes", "up_bytes"), ("downlink_bytes", "down_bytes"),
                             ("uplink_messages", "up_messages"), ("downlink_messages", "down_messages"),
                             ("sample_visits", "samples"), ("gradient_backprops", "gradient_evals"),
                             ("hessian_backprops", "hvp_evals")):
                work[new] = work.pop(old, None)
            return work
        return round_step
    if args.method == "nysfl":
        raise ValueError("Nys-FL is awaiting faithful FedGMM/algorithm reproduction")
    return None


