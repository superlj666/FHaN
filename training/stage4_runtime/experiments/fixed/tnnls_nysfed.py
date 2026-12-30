"""One-local-epoch Nys-Fed from Ghosh et al., IJCNN 2026, Algorithm 1.

Source: https://doi.org/10.1109/IJCNN69854.2026.11728809
Independent implementation of Eqs. (2)–(9). The public author repository
(https://github.com/sagnik04g/Nys-Fed, 2dff02a) has no declared license.
Its averaged Hessian columns followed by one sketch give a different matrix
from Algorithm 1's average of the individual batch Nyström matrices. The
repository also applies successive local minibatch momentum steps, while
Eq. (9) updates the model once using the consensus direction.

The adapter uses mean batch loss with the L2 term from Eq. (3), sums the
resulting batch gradients as in Algorithm 1 and shares one uniform column
draw across the client's batches.
The full-participation protocol retains the equal client mean in Eq. (7).
The published equations leave scalar constants for the kernel shift and
adaptive damping unspecified. They are explicit arguments here.
"""

from __future__ import annotations

import copy
import math
import time
from contextlib import contextmanager, nullcontext

import torch
from torch.nn.functional import cross_entropy


class NysFedState:
    """Consensus direction and persistent client duals for Eqs. (6) and (8)."""

    def __init__(self, model: torch.nn.Module) -> None:
        parameters = [param for param in model.parameters() if param.requires_grad]
        if not parameters:
            raise ValueError("Nys-Fed requires trainable parameters")
        device, dtype = parameters[0].device, parameters[0].dtype
        if not parameters[0].is_floating_point() or any(
            param.device != device or param.dtype != dtype for param in parameters
        ):
            raise ValueError("Nys-Fed requires trainable parameters of one floating dtype on one device")
        self.consensus = parameters[0].new_zeros(sum(param.numel() for param in parameters))
        self.duals: dict[int, torch.Tensor] = {}


def _flat_values(values, parameters):
    return torch.cat([
        parameter.new_zeros(parameter.numel()) if value is None else value.reshape(-1)
        for value, parameter in zip(values, parameters)
    ])


def _batch_columns(flat_gradient, parameters, coordinates, regularizer):
    columns = flat_gradient.new_zeros((flat_gradient.numel(), len(coordinates)))
    backprops = 0
    if flat_gradient.requires_grad:
        for index, coordinate in enumerate(coordinates):
            hessian_column = torch.autograd.grad(
                flat_gradient[coordinate], parameters, allow_unused=True,
                retain_graph=index + 1 < len(coordinates),
            )
            columns[:, index] = _flat_values(hessian_column, parameters)
            backprops += 1
    columns[coordinates, range(len(coordinates))] += regularizer
    return columns, backprops


def _batch_factor(columns, coordinates, regularizer, shift_multiplier):
    # The factor in Eq. (2) is d x r. Eq. (4) shifts only the intersection.
    kernel = columns[coordinates, :]
    kernel = (kernel + kernel.T) * 0.5
    min_unregularized = torch.linalg.eigvalsh(kernel)[0] - regularizer
    kernel.diagonal().add_(shift_multiplier * (-min_unregularized).clamp_min(0))
    left, singular_values, _ = torch.linalg.svd(kernel, full_matrices=False)
    tolerance = singular_values[0] * len(coordinates) * torch.finfo(kernel.dtype).eps
    keep = singular_values > tolerance
    return columns @ (left[:, keep] * singular_values[keep].rsqrt())


def _local_direction(
    model, batches, consensus, dual, *, columns, alpha, rho, generator, device,
    l2_reg, kernel_shift, alpha_scale, alpha_cap, loss_fn, scope,
):
    parameters = [param for param in model.parameters() if param.requires_grad]
    weights = _flat_values([param.detach() for param in parameters], parameters)
    gradient = torch.zeros_like(weights)
    factors = []
    sample_visits = hessian_backprops = 0
    with scope("curvature"):
        coordinates = torch.randperm(
            weights.numel(), generator=generator,
            device=generator.device if generator is not None else "cpu",
        )[:columns].tolist()
    for inputs, targets in batches:
        with scope("forward"):
            inputs, targets = inputs.to(device), targets.to(device)
            loss = loss_fn(model(inputs), targets)
        with scope("gradient"):
            batch_gradient = torch.autograd.grad(loss, parameters, create_graph=True, allow_unused=True)
            flat_gradient = _flat_values(batch_gradient, parameters)
            gradient.add_(flat_gradient.detach()).add_(weights, alpha=l2_reg)
        with scope("curvature"):
            hessian_columns, backprops = _batch_columns(
                flat_gradient, parameters, coordinates, l2_reg,
            )
        with scope("solve"):
            if not torch.isfinite(hessian_columns).all():
                raise FloatingPointError("Non-finite Nys-Fed Hessian columns")
            factors.append(_batch_factor(hessian_columns, coordinates, l2_reg, kernel_shift))
        sample_visits += targets.shape[0]
        hessian_backprops += backprops
        del hessian_columns, flat_gradient, batch_gradient, loss, inputs, targets
    if not factors:
        raise ValueError("Nys-Fed client requires at least one batch")

    with scope("solve"):
        batch_count = len(factors)
        factor = torch.cat(factors, dim=1)
        factors.clear()
        factor.mul_(1.0 / math.sqrt(batch_count))
        # N_i = factor @ factor.T. The solve operates in the factor space.
        damping = alpha + rho + alpha_scale * gradient.norm().sqrt().clamp_max(alpha_cap)
        rhs = gradient - dual + rho * consensus
        gram = factor.T @ factor
        gram.diagonal().add_(damping)
        correction = factor @ torch.linalg.solve(gram, factor.T @ rhs)
        direction = (rhs - correction) / damping
        if not torch.isfinite(direction).all():
            raise FloatingPointError("Non-finite Nys-Fed client direction")
    return direction, sample_visits, batch_count, hessian_backprops, factor.shape[1]


def nysfed_round(
    model, client_ids, client_loader, state, *, lr, columns, alpha=0.25, rho=0.1,
    generator=None, device=None, l2_reg=0.001, kernel_shift=2.0, alpha_scale=1.0,
    alpha_cap=1.0, loss_fn=None, measure=None,
) -> dict[str, int | float | None]:
    """Apply one Nys-Fed round, with one pass over each participating client.

    The server receives one direction per client and broadcasts the next model
    and consensus together at the start of the next round. In round one each
    client initializes the consensus to zero locally. The returned counts are
    tensor payloads, with fixed buffers already on clients. CUDA client memory
    is the maximum incremental client-stage allocation plus the locally held
    consensus vector (and the shared zero dual for round one). Server-stage
    memory and process peaks are CUDA allocator readings in the simulator.
    """
    client_ids = tuple(client_ids)
    if not client_ids or len(set(client_ids)) != len(client_ids):
        raise ValueError("Nys-Fed requires distinct nonempty participating client IDs")
    if state.duals and set(state.duals) != set(client_ids):
        raise ValueError("This Nys-Fed protocol requires the same full client set each round")
    if not 1 <= columns <= state.consensus.numel():
        raise ValueError("Nys-Fed columns must be between 1 and the trainable dimension")
    scalars = (lr, alpha, rho, l2_reg, kernel_shift, alpha_scale, alpha_cap)
    if not all(map(math.isfinite, scalars)):
        raise ValueError("Nys-Fed hyperparameters must be finite")
    if lr <= 0 or alpha < 0 or rho <= 0 or l2_reg < 0:
        raise ValueError("Nys-Fed requires lr, rho > 0 and alpha, l2_reg >= 0")
    if kernel_shift < 1 or alpha_scale < 0 or alpha_cap < 0:
        raise ValueError("Nys-Fed requires kernel_shift >= 1 and alpha_scale, alpha_cap >= 0")

    loss_fn = cross_entropy if loss_fn is None else loss_fn
    model_device = state.consensus.device
    if device is not None:
        requested_device = torch.device(device)
        if requested_device.type != model_device.type or (
            requested_device.index is not None and requested_device.index != model_device.index
        ):
            raise ValueError("Nys-Fed device must match its model and state")
    device = model_device
    on_cuda = device.type == "cuda"
    timings = dict.fromkeys(("client_prepare", "forward", "gradient", "curvature", "solve", "aggregation"), 0.)

    @contextmanager
    def scope(stage):
        if on_cuda and measure is None:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with (measure(stage) if measure is not None else nullcontext()):
            yield
        if on_cuda and measure is None:
            torch.cuda.synchronize(device)
        timings[stage] += time.perf_counter() - start

    vector_bytes = state.consensus.numel() * state.consensus.element_size()
    prior_consensus = bool(state.duals)
    directions = {}
    sample_visits = gradient_backprops = hessian_backprops = max_factor_columns = 0
    client_peak = server_peak = process_peak = None
    for cid in client_ids:
        if on_cuda:
            before_client = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        with scope("client_prepare"):
            client_model = copy.deepcopy(model)
            client_model.train()
            dual = state.duals[cid].to(device) if prior_consensus else state.consensus
        direction, samples, batches, curvature_calls, factor_columns = _local_direction(
            client_model, client_loader(cid), state.consensus, dual,
            columns=columns, alpha=alpha, rho=rho, generator=generator, device=device,
            l2_reg=l2_reg, kernel_shift=kernel_shift, alpha_scale=alpha_scale,
            alpha_cap=alpha_cap, loss_fn=loss_fn, scope=scope,
        )
        directions[cid] = direction
        sample_visits += samples
        gradient_backprops += batches
        hessian_backprops += curvature_calls
        max_factor_columns = max(max_factor_columns, factor_columns)
        if on_cuda:
            peak = torch.cuda.max_memory_allocated(device)
            process_peak = max(process_peak or 0, peak)
            shared_bytes = vector_bytes * (1 if prior_consensus else 2)
            client_peak = max(client_peak or 0, peak - before_client + shared_bytes)
        del client_model, dual

    if on_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    with scope("aggregation"), torch.no_grad():
        consensus = torch.zeros_like(state.consensus)
        for direction in directions.values():
            consensus.add_(direction, alpha=1.0 / len(directions))
        parameters = [param for param in model.parameters() if param.requires_grad]
        weights = _flat_values(parameters, parameters).add_(consensus, alpha=-lr)
        if not torch.isfinite(weights).all():
            raise FloatingPointError("Non-finite Nys-Fed model update")
        if on_cuda:
            server_peak = torch.cuda.max_memory_allocated(device)

        # Client duals live in host memory between stages of serial simulation.
        # A participating client receives the preceding consensus before Eq. (6).
        client_consensus = consensus.cpu()
        zero_dual = torch.zeros_like(client_consensus)
        new_duals = {
            cid: state.duals.get(cid, zero_dual) + rho * (direction.cpu() - client_consensus)
            for cid, direction in directions.items()
        }
        if not all(torch.isfinite(dual).all() for dual in new_duals.values()):
            raise FloatingPointError("Non-finite Nys-Fed dual update")
        for param, value in zip(parameters, weights.split([param.numel() for param in parameters])):
            param.copy_(value.reshape_as(param))
        state.consensus = consensus
        state.duals = new_duals

    if on_cuda:
        process_peak = max(process_peak or 0, torch.cuda.max_memory_allocated(device))
    payload = vector_bytes * len(client_ids)
    return {
        "sample_visits": sample_visits,
        "gradient_backprops": gradient_backprops,
        "hessian_backprops": hessian_backprops,
        "hessian_columns": gradient_backprops * columns,
        "max_factor_columns": max_factor_columns,
        "synchronization_phases": 1,
        "uplink_messages": len(client_ids),
        "downlink_messages": len(client_ids),
        "uplink_bytes": payload,
        "downlink_bytes": payload * (1 + prior_consensus),
        "gradient_seconds": timings["forward"] + timings["gradient"],
        "curvature_seconds": timings["curvature"],
        "solve_seconds": timings["solve"],
        "aggregation_seconds": timings["aggregation"],
        "client_prepare_seconds": timings["client_prepare"],
        "client_peak_allocated_bytes": client_peak,
        "server_peak_allocated_bytes": server_peak,
        "process_peak_allocated_bytes": process_peak,
    }
