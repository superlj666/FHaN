"""FONN Algorithm 1 and Eq. (4), Nagaraju, Sen and Mohan, TENCON 2023.

Reference: https://conf.papercept.net/images/temp/TENCON/files/0096.pdf
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class FonnWork:
    sample_visits: int
    gradient_backprops: int
    curvature_backprops: int
    hessian_columns: int
    hessian_backprops: int
    uplink_messages: int
    downlink_messages: int
    uplink_bytes: int
    downlink_bytes: int
    synchronization_phases: int
    gradient_seconds: float
    curvature_seconds: float
    solve_seconds: float
    aggregation_seconds: float
    client_peak_allocated_bytes: int | None
    server_peak_allocated_bytes: int | None
    process_peak_allocated_bytes: int | None
    process_peak_reserved_bytes: int | None


def _clock(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    return time.perf_counter()


class _CudaMemory:
    """Measure phase allocations in a serial, shared-process simulation."""

    def __init__(self, model: nn.Module, device: torch.device):
        self.device = device
        self.client_peak = None
        self.server_peak = None
        self.process_peak = None
        self.reserved_peak = None
        if device.type == "cuda":
            self.model_bytes = sum(
                tensor.numel() * tensor.element_size()
                for tensor in (*model.parameters(), *model.buffers())
                if tensor.device == device
            )
            torch.cuda.reset_peak_memory_stats(device)

    def record_process_peak(self) -> None:
        if self.device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(self.device)
            self.process_peak = max(self.process_peak or 0, peak)
            peak_reserved = torch.cuda.max_memory_reserved(self.device)
            self.reserved_peak = max(self.reserved_peak or 0, peak_reserved)

    def begin_server(self) -> None:
        if self.device.type == "cuda":
            self.record_process_peak()
            torch.cuda.reset_peak_memory_stats(self.device)

    def end_server(self) -> None:
        if self.device.type == "cuda":
            self.record_process_peak()
            self.server_peak = max(self.server_peak or 0, torch.cuda.max_memory_allocated(self.device))

    def begin_client(self) -> int:
        if self.device.type != "cuda":
            return 0
        self.record_process_peak()
        torch.cuda.reset_peak_memory_stats(self.device)
        return torch.cuda.memory_allocated(self.device)

    def end_client(self, before: int, incoming_bytes: int = 0) -> None:
        if self.device.type == "cuda":
            self.record_process_peak()
            peak = torch.cuda.max_memory_allocated(self.device) - before
            # Add the shared simulator allocations a real client would hold.
            self.client_peak = max(self.client_peak or 0, peak + self.model_bytes + incoming_bytes)


def _flat_grad(grads: Sequence[Tensor | None], params: Sequence[Tensor]) -> Tensor:
    return torch.cat([
        (torch.zeros_like(param) if grad is None else grad).reshape(-1)
        for grad, param in zip(grads, params)
    ])


def _client_derivatives(
    model: nn.Module,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    params: Sequence[Tensor],
    loader: Iterable[tuple[Tensor, Tensor]],
    dimension: int,
    coordinates: list[int] | None = None,
) -> tuple[Tensor, int, int, int]:
    """Sum exact sample-mean derivatives across memory-bounded microbatches."""
    shape = (dimension,) if coordinates is None else (dimension, len(coordinates))
    accumulator = params[0].new_zeros(shape)
    samples = gradient_backprops = hessian_backprops = 0
    for data, target in loader:
        count = data.shape[0]
        if not count:
            continue
        data, target = data.to(accumulator.device), target.to(accumulator.device)
        loss = loss_fn(model(data), target)
        samples += count
        if not loss.requires_grad:
            continue
        gradients = torch.autograd.grad(loss, params, create_graph=coordinates is not None, allow_unused=True)
        gradient_backprops += 1
        gradient = _flat_grad(gradients, params)
        if coordinates is None:
            accumulator.add_(gradient, alpha=count)
            continue
        if not gradient.requires_grad:
            continue
        for column_index, coordinate in enumerate(coordinates):
            column = torch.autograd.grad(
                gradient[coordinate], params, retain_graph=column_index + 1 < len(coordinates), allow_unused=True,
            )
            accumulator[:, column_index].add_(_flat_grad(column, params), alpha=count)
            hessian_backprops += 1

    if not samples:
        raise ValueError("FONN requires each participating client to have training samples")
    return accumulator.div_(samples), samples, gradient_backprops, hessian_backprops


def _nys_newton_direction(
    columns: Tensor, landmarks: Tensor, gradient: Tensor, rho: float, rank: int,
) -> Tensor:
    # Eq. (4) uses the PSD factor Z = C U_r Sigma_r^(-1/2), also for an
    # indefinite landmark matrix. Dropping numerical zeros extends it to
    # rank-deficient landmarks, where the unrepresented direction uses rho.
    core = columns.index_select(0, landmarks)
    dtype = torch.float32 if gradient.device.type == "mps" else torch.float64
    core = core.to(dtype)
    basis, singular_values, _ = torch.linalg.svd((core + core.T) * 0.5, full_matrices=False)
    tolerance = core.shape[0] * torch.finfo(columns.dtype).eps * singular_values[0]
    retained = singular_values[:rank] > tolerance
    inverse_sqrt = torch.where(retained, singular_values[:rank], 1).rsqrt() * retained
    factor = columns.to(dtype) @ (basis[:, :rank] * inverse_sqrt)

    # Woodbury: (rho I + ZZ^T)^(-1)g = (g - Z(rho I + Z^T Z)^(-1)Z^Tg)/rho.
    small_system = factor.T @ factor
    small_system.diagonal().add_(rho)
    rhs = gradient.to(dtype)
    projected = torch.linalg.solve(small_system, factor.T @ rhs)
    return ((rhs - factor @ projected) / rho).to(gradient.dtype)


def fonn_round(
    model: nn.Module,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    client_loaders: Sequence[Iterable[tuple[Tensor, Tensor]]],
    *,
    lr: float,
    rho: float,
    columns: int = 10,
    rank: int | None = None,
    weights: Sequence[float] | None = None,
    generator: torch.Generator | None = None,
) -> FonnWork:
    """Apply one FONN round and account for its simulated messages and work.

    The original algorithm uses uniform client averages. Explicit weights are
    normalized and apply to both gradient and model aggregation. Each loader
    must expose the same samples in both passes. The model and mean-reduced
    loss must be deterministic and sample-separable during training, as in the
    MLR, MLP, and CNN experiments. Microbatching leaves the full-client mean
    derivatives intact while allowing only one client's sketch to be resident.

    `hessian_columns` counts requested full-client columns. `hessian_backprops`
    counts individual microbatch column derivatives and `gradient_backprops`
    includes the first derivative needed to build each such microbatch graph.
    CUDA process peaks are allocator readings, while client peaks account for
    incremental allocations plus resident model and incoming gradient bytes.
    Payload counts are logical trainable tensors only, assuming fixed buffers.
    """
    n_clients = len(client_loaders)
    if not n_clients:
        raise ValueError("FONN requires participating clients")
    if not math.isfinite(lr) or lr < 0 or not math.isfinite(rho) or rho <= 0:
        raise ValueError("FONN requires finite lr >= 0 and rho > 0")
    if weights is None:
        normalized_weights = [1 / n_clients] * n_clients
    else:
        weight_total = sum(weights)
        if len(weights) != n_clients or not math.isfinite(weight_total) or weight_total <= 0 or any(w < 0 for w in weights):
            raise ValueError("FONN weights must be finite, nonnegative and match the participating clients")
        normalized_weights = [w / weight_total for w in weights]

    params = tuple(param for param in model.parameters() if param.requires_grad)
    if not params:
        raise ValueError("FONN requires trainable parameters")
    device, dtype = params[0].device, params[0].dtype
    if not params[0].is_floating_point() or any(param.device != device or param.dtype != dtype for param in params):
        raise ValueError("FONN requires trainable parameters of one floating dtype on one device")
    sizes = [param.numel() for param in params]
    dimension = sum(sizes)
    n_columns = min(columns, dimension)
    rank = n_columns if rank is None else rank
    if not 1 <= rank <= n_columns:
        raise ValueError("FONN requires 1 <= rank <= the available column count")
    vector_bytes = dimension * params[0].element_size()

    model.train()
    profiler = _CudaMemory(model, device)
    gradient_seconds = curvature_seconds = solve_seconds = aggregation_seconds = 0.0
    sample_visits = gradient_backprops = hessian_backprops = 0
    global_gradient = params[0].new_zeros(dimension)
    client_sample_counts = []

    # First exchange: broadcast the model, receive all local gradients.
    for loader, weight in zip(client_loaders, normalized_weights):
        before = profiler.begin_client()
        start = _clock(device)
        gradient, samples, backprops, _ = _client_derivatives(model, loss_fn, params, loader, dimension)
        end = _clock(device)
        profiler.end_client(before)
        gradient_seconds += end - start
        sample_visits += samples
        client_sample_counts.append(samples)
        gradient_backprops += backprops
        profiler.begin_server()
        global_gradient.add_(gradient, alpha=weight)
        profiler.end_server()
        aggregation_seconds += _clock(device) - end
        del gradient

    if not torch.isfinite(global_gradient).all().item():
        raise FloatingPointError("FONN global gradient is non-finite")

    current = torch.cat([param.detach().reshape(-1) for param in params])
    updated_model = torch.zeros_like(current)
    sampling_device = generator.device if generator is not None else "cpu"

    update_backprops = gradient_backprops
    # Second exchange: broadcast the same global gradient, receive locally updated models.
    for loader, weight, expected_samples in zip(client_loaders, normalized_weights, client_sample_counts):
        before = profiler.begin_client()
        start = _clock(device)
        sampled = torch.randperm(dimension, device=sampling_device, generator=generator)[:n_columns].clone()
        landmarks = sampled.to(device)
        sketch, samples, backprops, column_backprops = _client_derivatives(
            model, loss_fn, params, loader, dimension, sampled.tolist(),
        )
        curvature_end = _clock(device)
        if samples != expected_samples:
            raise ValueError("FONN requires the same sample count in both client passes")
        if not torch.isfinite(sketch).all().item():
            raise FloatingPointError("FONN Hessian sketch is non-finite")
        direction = _nys_newton_direction(sketch, landmarks, global_gradient, rho, rank)
        local_model = current.add(direction, alpha=-lr)
        solve_end = _clock(device)
        profiler.end_client(before, vector_bytes)
        curvature_seconds += curvature_end - start
        solve_seconds += solve_end - curvature_end
        sample_visits += samples
        gradient_backprops += backprops
        hessian_backprops += column_backprops
        del sketch, direction
        profiler.begin_server()
        updated_model.add_(local_model, alpha=weight)
        profiler.end_server()
        aggregation_seconds += _clock(device) - solve_end
        del local_model

    profiler.begin_server()
    start = _clock(device)
    if not torch.isfinite(updated_model).all().item():
        raise FloatingPointError("FONN updated model is non-finite")
    with torch.no_grad():
        for param, value in zip(params, updated_model.split(sizes)):
            param.copy_(value.view_as(param))
    aggregation_seconds += _clock(device) - start
    profiler.end_server()

    messages = 2 * n_clients
    return FonnWork(
        sample_visits, gradient_backprops, gradient_backprops - update_backprops, n_clients * n_columns, hessian_backprops,
        messages, messages, messages * vector_bytes, messages * vector_bytes, 2,
        gradient_seconds, curvature_seconds, solve_seconds, aggregation_seconds,
        profiler.client_peak, profiler.server_peak, profiler.process_peak, profiler.reserved_peak,
    )
