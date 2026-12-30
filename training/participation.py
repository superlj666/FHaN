"""Active-client operators with globally indexed states."""

import copy
from stage4_runtime import engine as stage4
import tnnls_head_first_order as first_order
import tnnls_nysfed as nysfed


PARTIAL_METHODS = frozenset({"fhan_residual", "fedavg", "fedprox", "fedsophia", "nysfed"})
_configure_stage4 = stage4.configure
_select_stage4 = stage4.select_operator


def active_nysfed_round(model, client_ids, loader, state, **kwargs):
    # The original kernel requires all duals in its state to match the active
    # IDs. Its equal client mean makes the active dual increments sum to zero.
    active = copy.copy(state)
    if state.duals:
        zero_dual = stage4.torch.zeros_like(state.consensus, device="cpu")
        active.duals = {cid: state.duals.get(cid, zero_dual) for cid in client_ids}
    work = nysfed.nysfed_round(model, client_ids, loader, active, **kwargs)
    state.consensus = active.consensus
    state.duals.update(active.duals)
    return work


def select_partial(model, train, splits, args, device, rng):
    if args.method in ("fedavg", "fedprox"):
        operator = first_order.BatchedFirstOrder(model, train, splits, args, device)
        client_loader = first_order.client_loader

        def batched(client_ids, _, rnd):
            index = stage4.torch.tensor(client_ids, device=device)

            def global_loader(dataset, indices, batch_size, seed, round_index, cid, *, epoch=0):
                return client_loader(
                    dataset, indices, batch_size, seed, round_index, client_ids[cid], epoch=epoch
                )

            with (
                stage4.replace(first_order, "client_loader", global_loader),
                stage4.replace(operator, "splits", [splits[cid] for cid in client_ids]),
                stage4.replace(operator, "x", operator.x.index_select(0, index)),
                stage4.replace(operator, "y", operator.y.index_select(0, index)),
            ):
                return operator(rnd)

        return batched

    if args.method == "nysfed":
        args.nys_l2 = args.lam
        # baseline captures the round callable when constructing its per-job state.
        with stage4.replace(nysfed, "nysfed_round", active_nysfed_round):
            operator = stage4.runner.baseline(args, model, stage4.nn.CrossEntropyLoss(), device, rng)
        return lambda client_ids, loader, _: operator(client_ids, loader)

    operator = _select_stage4(model, train, splits, args, device, rng)
    if args.method == "fhan_residual":

        def residual(client_ids, loader, rnd):
            sizes = [len(splits[cid]) for cid in client_ids]
            with stage4.replace(operator, "sizes", sizes), stage4.replace(operator, "total", sum(sizes)):
                return operator(lambda cid: loader(client_ids[cid]), rnd)

        return residual

    def sophia(client_ids, loader, rnd):
        # The kernel updates both moment tensors in place. Views on the active
        # tensors keep the full lists keyed by the original client IDs.
        momentum = [operator.momentum[cid] for cid in client_ids]
        diagonal = [operator.diagonal[cid] for cid in client_ids]
        with stage4.replace(operator, "momentum", momentum), stage4.replace(operator, "diagonal", diagonal):
            return operator(lambda cid: loader(client_ids[cid]), rnd)

    return sophia
