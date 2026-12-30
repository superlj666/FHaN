"""Synchronized client/server microbenchmark. No evaluation or target selection."""

import time
from statistics import mean
from hashlib import sha256
import optimizers as pilot
from optimizers import s4, s6, torch
import tnnls_head_residual as residual


def configs(j, device, root, features):
    args = pilot.configure(j, root, features, str(device), root)
    args.lam = args.wd = 0.005
    args.dmin, args.rate = args.columns, 0.0
    return args


def stamp(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter_ns()


class Segments:
    """Same local math and RNG as the pilot. FedAvg uses the archived singleton kernel."""

    def __init__(self, model, train, splits, args, device, rng):
        self.model, self.train, self.splits, self.a, self.device, self.rng = (
            model,
            train,
            splits,
            args,
            device,
            rng,
        )
        self.method = args.method
        if args.method == "fedavg":
            self.local = torch.nn.Linear(model.in_features, model.out_features, bias=False, device=device)
            self.ops = [
                pilot.s5.first_order.BatchedFirstOrder(self.local, train, [part], args, device)
                for part in splits
            ]
        elif args.method in ("fednew", "localnewton"):
            self.newton = s6.select_operator(model, train, splits, args, device, rng)
        else:
            assert (
                args.method == "fhan_residual"
                and args.warmup_rounds == 0
                and args.prox_anchor == 0
                and args.step_rule in ("armijo", "constant")
            )
            assert args.local_epochs == 1 and args.batch_size == len(splits[0])

    def client(self, cid, rnd):
        a, w = self.a, self.model.weight
        if self.method == "fedavg":
            op = self.ops[cid]

            def orders(r, epoch):
                loader = s4.runner.client_loader(
                    self.train, self.splits[cid], a.batch_size, a.seed, r, cid, epoch=epoch
                )
                torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
                return torch.tensor([list(loader.sampler)], device=self.device)

            op.orders = orders
            self.local.weight.copy_(w)
            op(rnd)
            return self.local.weight.clone()
        if self.method == "fhan_residual":
            local = w.clone()
            scale = a.lr * max(1, rnd - a.decay_start + 1) ** -a.step_decay
            for x, y in s4.runner.client_loader(self.train, self.splits[cid], a.batch_size, a.seed, rnd, cid):
                curvature = residual.anchored_curvature(
                    x.to(self.device), y.to(self.device), local, a.lam, w, 0.0
                )
                diag = {}
                step, _, calls, *_ = residual.residual_step(curvature, a, self.rng, diagnostics=diag)
                if calls and a.step_rule == "armijo":
                    direction, _ = residual.armijo(curvature, -scale * step, -diag["regularized_rhs"])
                    local.add_(-direction)
                else:
                    local.add_(scale * step)
            return w - local
        op = self.newton
        x, y = op.data[cid]
        c = s6.newton.SoftmaxCurvature(x, y, w, a.lam)
        g = c.gradient()
        if self.method == "fednew":
            rhs = g - op.dual[cid] + a.rho * op.direction
            return s6.newton.solve_client(c, rhs, a.damping + a.rho)[0]
        direction, _ = pilot.local_solve(c, g, a.damping)
        return s6.newton.armijo(c, direction, g)[0]

    @torch.no_grad()
    def step(self, ids, rnd):
        w = self.model.weight
        values = []
        compute = []
        for cid in ids:
            t0 = stamp(self.device)
            value = self.client(cid, rnd)
            dt = stamp(self.device) - t0
            values.append(value)
            compute.append(dt)
        t0 = stamp(self.device)
        if self.method == "fhan_residual":
            delta = torch.zeros_like(w)
            for v in values:
                delta.add_(v, alpha=1 / len(ids))
            w.sub_(delta)
        elif self.method == "fedavg":
            w.copy_(torch.stack(values).mean(0))
        else:
            self.newton.direction = torch.stack(values).mean(0)
            w.sub_(self.newton.direction, alpha=self.a.server_lr)
        server = stamp(self.device) - t0
        post = [0] * len(ids)
        if self.method == "fednew":
            for i, cid in enumerate(ids):
                t0 = stamp(self.device)
                self.newton.dual[cid].add_(values[i] - self.newton.direction, alpha=self.a.rho)
                post[i] = stamp(self.device) - t0
        times = [(x + y) / 1e6 for x, y in zip(compute, post)]
        assert bool(w.isfinite().all())
        return dict(
            round=rnd,
            warmup=rnd <= 3,
            active_ids=ids,
            client_ns=compute,
            dual_ns=post,
            server_ns=server,
            client_ms=mean(times),
            server_ms=server / 1e6,
        )


def benchmark(j, device, root, features):
    t = j["task"]
    spec = s6.TASKS[t]
    a = configs(j, device, root, features)
    assert j["seed"] == 101 and j["clients"] == 100 and j["k"] == 10 and j["alpha"] == 0.1
    x, y = s4.runner.features(features / t, "train")
    train = s4.runner.FeatDataset(x, y)
    part = s4.read_json(root / j["split"]["path"])
    assert s4.runner.split_hash(part["train"], part["validation"]) == j["split"]["partition_sha256"]
    torch.manual_seed(101)
    model = torch.nn.Linear(spec.width, spec.classes, bias=False).to(device)
    assert (
        sha256(model.weight.detach().cpu().numpy().tobytes()).hexdigest()
        == j["split"]["initialization_sha256"]
    )
    op = Segments(
        model, train, part["train"], a, device, torch.Generator(device=device).manual_seed(101 + 8319)
    )
    ids = s4.read_json(root / j["participation_path"])["rounds"]
    rows = [op.step(ids[i - 1], i) for i in range(1, 14)]
    return dict(
        task=t,
        arm=j["arm"],
        seed=101,
        lock=j["lock"],
        batch_size=j["batch_size"],
        local_epochs=a.local_epochs,
        split=j["split"],
        schedule_sha256=j["participation_sha256"],
        rounds=rows,
    )
