"""Cross-device optimizers and message accounting using global client IDs."""

import hashlib
import json

import participation as s5
from participation import stage4 as s4
from stage4_runtime import stage6_engine as s6

torch = s4.torch

RTOL = 1e-3


def local_solve(c, rhs, damping):
    """Stage 6 solve_client with the pilot's relative tolerance on both passes."""

    def apply(v):
        return c.matvec(v) + damping * v

    step, calls, residual = s6.newton.cg(apply, rhs, rtol=RTOL, atol=1e-8, max_iter=240)
    limit = max(1e-8, RTOL * float(rhs.norm()))
    if residual > limit and rhs.dtype == torch.float32:
        accurate = s6.newton.SoftmaxCurvature(c.x.double(), c.y, c.w.double(), c.ridge)

        def apply64(v):
            return accurate.matvec(v) + damping * v

        step, extra, _ = s6.newton.cg(
            apply64, rhs.double(), rtol=RTOL, atol=1e-8, max_iter=240, initial=step.double()
        )
        step = step.float()
        calls += extra + 1
        residual = float((rhs.double() - apply64(step.double())).norm())
    if not residual <= limit:
        raise FloatingPointError(f"LocalNewton residual {residual} exceeds {limit}")
    return step, calls


def configure(job, out, data_root, device, inputs_root):
    if job["method"] in ("localnewton", "fednew", "fedns"):
        args = s6.configure(job, out, data_root, device, inputs_root)
        args.columns, args.cg_mode, args.local_epochs = 0, None, 1
        args.batch_size = job["batch_size"]
        args.cg_rtol = RTOL if args.method == "localnewton" else 2e-5
    else:
        args = s5._configure_stage4(job, out, data_root, device, inputs_root)
    args.participants_per_round = job["k"]
    for key in (
        "participation",
        "participation_sha256",
        "participation_path",
        "alpha",
        "lock",
        "scenario",
        "candidate",
    ):
        setattr(args, key, job[key])
    return args


def active_newton(op, ids):
    # Active FedNew duals are references to the global-ID tensors updated in place.
    # The prior aggregate direction remains server state, not a per-client cache.
    with s4.replace(op, "data", [op.data[c] for c in ids]):
        if op.args.method == "fednew":
            with s4.replace(op, "dual", [op.dual[c] for c in ids]):
                return op()
        with s4.replace(s6.newton, "solve_client", local_solve):
            return op()


def extra_operator(model, train, splits, args, device, rng):
    if args.method == "fedns":
        # Keep exactly one SRHT per active client, and one solve on the stacked factor.
        def sketch(ids, loader, rnd):
            op = s6.select_operator(model, train, [splits[c] for c in ids], args, device, rng)
            return op()

        return sketch
    assert args.method in ("fhan", "fedpm")

    # The two archived operators use the length and sizes of their local split list.
    # The actual loaders retain global IDs for the per-client shuffle stream.
    def batched(ids, loader, rnd):
        op = s4.runner.select_operator(
            model, train, [splits[c] for c in ids], args, device, rng, s4.nn.CrossEntropyLoss()
        )
        work = op(lambda i: loader(ids[i]), rnd)
        if args.method == "fhan":
            assert work["hvp_evals"] == args.columns * work["gradient_evals"]
            work["sampled_columns"] = work["hvp_evals"]
        return work

    return batched


def operator(model, train, splits, args, device, rng):
    if args.method in ("fedns", "fedpm", "fhan"):
        return extra_operator(model, train, splits, args, device, rng)
    if args.method in ("localnewton", "fednew"):
        op = s6.select_operator(model, train, splits, args, device, rng)
        return lambda ids, loader, rnd: active_newton(op, ids)
    if args.method == "fonn":
        # FONN takes its entire objective from this callable, including ridge.
        loss = s4.nn.CrossEntropyLoss()

        def objective(logits, labels):
            return loss(logits, labels) + 0.5 * args.lam * model.weight.square().sum()

        op = s4.runner.baseline(args, model, objective, device, rng)
        return lambda ids, loader, rnd: op(ids, loader)
    if args.method not in s5.PARTIAL_METHODS:
        raise ValueError(args.method)
    return s5.select_partial(model, train, splits, args, device, rng)


def run(job, out, device, *, features, inputs_root):
    raw = (inputs_root / job["participation_path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == job["participation_sha256"]
    plan = json.loads(raw)
    assert plan["seed"] == job["seed"] and plan["task"] == job["task"] and len(plan["rounds"]) == 200
    k = job["k"]
    assert all(
        len(ids) == k and ids == sorted(set(ids)) and 0 <= ids[0] <= ids[-1] < job["clients"]
        for ids in plan["rounds"]
    )

    def select(model, train, splits, args, device, rng):
        op = operator(model, train, splits, args, device, rng)
        unit = k * model.weight.numel() * model.weight.element_size()

        def step(loader, rnd):
            ids = plan["rounds"][rnd - 1]
            work = op(ids, loader, rnd)
            uplink = 2 if args.method == "fonn" else 1
            downlink = 2 if args.method in ("fonn", "fednew") or (args.method == "nysfed" and rnd > 1) else 1
            up = unit * uplink
            if args.method == "fedns":
                up += unit * args.sketch
            if args.method == "fedpm":
                up += k * model.weight.shape[1] ** 2 * model.weight.element_size()
            assert (work["up_bytes"], work["down_bytes"]) == (up, unit * downlink)
            assert work["up_messages"] == work["down_messages"] == uplink * k
            return work | dict(active_clients=k, active_ids=json.dumps(ids, separators=(",", ":")))

        return step

    from dataclasses import replace

    task = job["task"]
    spec = replace(s6.TASKS[task], clients=job["clients"])
    # Reassemble the original non-test pool for the two non-official cached validation splits.
    original = s4.read_inputs

    def pooled_inputs(j, args, spec):
        if task not in ("office-vit", "bank-bert"):
            return original(j, args, spec)
        f = features / task
        receipt = s4.read_json(f / "receipt.json")["splits"]
        assert all(j["features"][key] == receipt[key] for key in j["features"])
        pairs = [s4.runner.features(f, key) for key in ("train", "val")]
        x, y = [torch.cat(v) for v in zip(*pairs)]
        part = s4.read_json(args.split)
        train, val = part["train"], part["validation"]
        h = s4.runner.split_hash(train, val)
        assert h == part["hash"] == j["split"]["partition_sha256"]
        assert x.shape == (len(y), spec.width) and sorted(sum(train, []) + val + part["unused"]) == list(
            range(len(y))
        )
        ev = j["evaluation"]
        assert ev == ("holdout" if args.phase == "validation" else "test")
        ex, ey = (x[val], y[val]) if ev == "holdout" else s4.runner.features(f, "test")
        assert ex.shape == (len(ey), spec.width) and len(ey) == j["split"]["eval_rows"]
        return s4.runner.FeatDataset(x, y), train, (ex, ey), receipt, h, ev

    with (
        s4.replace(s4, "read_inputs", pooled_inputs),
        s4.replace(s4, "TASKS", s4.TASKS | {task: spec}),
        s4.replace(s4.runner, "TASKS", s4.runner.TASKS | {task: spec}),
        s4.replace(s4, "configure", configure),
        s4.replace(s4, "select_operator", select),
        s4.replace(
            s4,
            "FIELDS",
            tuple(
                dict.fromkeys(
                    (
                        *s4.FIELDS,
                        "update_gradient_evals",
                        "auxiliary_gradient_evals",
                        "active_clients",
                        "active_ids",
                        "sketch_rows",
                        "sampled_columns",
                    )
                )
            ),
        ),
    ):
        try:
            s4.run(job, out, features, device, inputs_root=inputs_root)
        except (FloatingPointError, torch.linalg.LinAlgError) as exc:
            status = s4.read_json(out / "status.json")
            status.update(failure_type="numerical_failure", exception=type(exc).__name__)
            s4.write_json(out / "status.json", status)
            if job["runner_phase"] != "validation":
                raise
            print(job["id"], status, flush=True)
