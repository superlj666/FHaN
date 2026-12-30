"""Run a frozen linear or MLP head and record per-round work, payload and evaluation."""

import argparse
from contextlib import ExitStack, contextmanager
import csv
import hashlib
from itertools import chain
import json
import math
from pathlib import Path
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
PACKED = HERE / "experiments" / "cross_modal"
sys.path.insert(0, str(PACKED))
import runner
import torch
from torch import nn

import mlp_operators as mlp
from mlp_curvature import FirstBlock, MlpPoint
from tasks import Task
from tnnls_head_curvature import SoftmaxCurvature, cg
import tnnls_head_residual as residual
from tnnls_run import PhaseTimes, sync


TASKS = {
    "c100-linear": Task("cifar100", "vitb16", 768, 100, 50, 500),
    **{name: runner.TASKS[name] for name in ("clinc-bert", "bank-bert")},
}
CG_MODES = {
    "zero_cg": "zero_cg",
    "cg_zero": "zero_cg",
    "warm_cg": "warm_cg",
    "nystrom_pcg": "nystrom_pcg",
    "pcg": "nystrom_pcg",
}
CG_FIELDS = ("cg_nonpositive", "cg_negative", "cg_nonfinite", "cg_fallbacks", "pcg_preconditioned_failures")
FIELDS = tuple(
    dict.fromkeys(
        (
            *runner.FIELDS,
            *runner.RESIDUAL_FIELDS,
            "macro_f1",
            "domain_macro_acc",
            "worst_domain_acc",
            "ritz_residual_max",
            "deduplicated_hvp",
            "line_search_s",
            "client_train_s",
            "client_train_s_max",
            "client_observations",
            "client_peak_reserved_bytes",
            *CG_FIELDS,
        )
    )
)


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, payload):
    path.write_text(json.dumps(payload, default=str, indent=2) + "\n")


@contextmanager
def replace(owner, name, value):
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, original)


class SolveCounts:
    def __init__(self):
        self.cg_iterations = self.residual_check_hvp = self.duplicates = 0
        for name in CG_FIELDS:
            setattr(self, name, 0)

    def flags(self):
        return {name: getattr(self, name) for name in CG_FIELDS}

    def _observe_solver(self, solver, matvec, *args, **kwargs):
        # Retain only the last pair so a failed curvature test can be classified
        # using the exact same operands without another Hessian product.
        last = None
        products = 0

        def observed(vector):
            nonlocal last, products
            transformed = matvec(vector)
            last = vector, transformed
            products += 1
            return transformed

        try:
            return solver(observed, *args, **kwargs)
        except FloatingPointError as error:
            if "curvature value" in str(error) and last is not None:
                value = float((last[0] * last[1]).sum())
                if math.isfinite(value):
                    self.cg_nonpositive += int(value <= 0.0)
                    self.cg_negative += int(value < 0.0)
                else:
                    self.cg_nonfinite += 1
                self.cg_iterations += products - int(kwargs.get("initial") is not None)
            elif "preconditioned norm" in str(error):
                self.pcg_preconditioned_failures += 1
            raise

    def cg(self, matvec, rhs, **kwargs):
        solution, work, error = self._observe_solver(cg, matvec, rhs, **kwargs)
        self.cg_iterations += work - 1 - int(kwargs.get("initial") is not None)
        return solution, work, error

    def pcg(self, matvec, *args, **kwargs):
        solution, iterations, error = self._observe_solver(ORIGINAL_PCG, matvec, *args, **kwargs)
        self.cg_iterations += iterations
        return solution, iterations, error


# Hold the original reference while running the observable wrapper in the residual module.
ORIGINAL_PCG = residual.pcg


class RoundMeasurement:
    def __init__(self, device):
        self.device = device
        self.cuda = device.type == "cuda"
        self.timer = PhaseTimes(device)
        self.clients = []
        self.client_peaks = (0, 0)
        self.process_peaks = (0, 0)
        self.in_solve = False

    def peaks(self):
        return (torch.cuda.max_memory_allocated(self.device), torch.cuda.max_memory_reserved(self.device))

    def preserve_process_peak(self):
        self.process_peaks = tuple(map(max, self.process_peaks, self.peaks()))

    def observe_resets(self, stack):
        if self.cuda:
            reset = torch.cuda.reset_peak_memory_stats

            def recorded_reset(*args, **kwargs):
                self.preserve_process_peak()
                return reset(*args, **kwargs)

            reset(self.device)
            stack.enter_context(replace(torch.cuda, "reset_peak_memory_stats", recorded_reset))

    def measure(self, phase, function):
        def measured(*args, **kwargs):
            label = "curvature_in_solve" if self.in_solve and phase == "curvature" else phase
            with self.timer.measure(label):
                return function(*args, **kwargs)

        return measured

    @contextmanager
    def solve(self):
        self.in_solve = True
        try:
            with self.timer.measure("solve"):
                yield
        finally:
            self.in_solve = False

    def client(self, batches):
        sync(self.device)
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        yield from batches
        sync(self.device)
        self.clients.append(perf_counter() - start)
        if self.cuda:
            self.client_peaks = tuple(map(max, self.client_peaks, self.peaks()))

    def result(self):
        phases = self.timer.finish()
        if "curvature_in_solve" in phases:
            nested = phases.pop("curvature_in_solve")
            phases["solve"] = max(0.0, phases["solve"] - nested)
            phases["curvature"] += nested
        work = {f"{phase}_s": value for phase, value in phases.items()}
        if self.clients:
            work.update(
                client_train_s=sum(self.clients),
                client_train_s_max=max(self.clients),
                client_observations=len(self.clients),
            )
            if self.cuda:
                work.update(
                    zip(("client_peak_allocated_bytes", "client_peak_reserved_bytes"), self.client_peaks)
                )
        if self.cuda:
            self.preserve_process_peak()
            work.update(
                zip(("process_peak_allocated_bytes", "process_peak_reserved_bytes"), self.process_peaks)
            )
        return work


def zero_mlp_block(block, args, counts):
    target = block.loss_gradient() + args.lam * block.w
    norm = float(target.norm())
    if not math.isfinite(norm):
        raise FloatingPointError("Nonfinite regularized MLP block gradient")
    if norm == 0.0:
        return torch.zeros_like(target), 0, False, 0.0, 0.0
    cap = min(args.residual_cap, args.residual_scale * norm**args.residual_power)

    def matvec(v):
        return block.matvec(v) + args.residual_damping * v

    solution, calls, error = counts.cg(matvec, target, rtol=cap / 2, max_iter=args.cg_max_iter)
    if not error <= cap * norm:
        raise FloatingPointError(f"MLP block solve exceeded its residual cap: {error / norm:g} > {cap:g}")
    return solution, calls, True, error / norm, error / (cap * norm)


def instrument_residual(stack, measurement, counts, args, rnd):
    for owner in (residual, mlp):
        stack.enter_context(
            replace(owner, "sample_indices", measurement.measure("curvature", owner.sample_indices))
        )
        stack.enter_context(replace(owner, "cg", counts.cg))
    for cls in (SoftmaxCurvature, FirstBlock):
        stack.enter_context(replace(cls, "columns", measurement.measure("curvature", cls.columns)))
    if args.head == "linear":
        step = residual.residual_step

        def measured_step(curvature, config, rng, **kwargs):
            if rnd <= args.warmup_rounds:
                # ResidualRounds has already copied the config and applied its legacy warmup.
                config.residual_cap = args.effective_warmup_cap
            with measurement.solve():
                result = step(curvature, config, rng, **kwargs)
            if args.cg_mode == "warm_cg":
                counts.duplicates += result[3]
            counts.cg_fallbacks += result[4]
            return result

        stack.enter_context(
            replace(
                residual, "anchored_curvature", measurement.measure("curvature", residual.anchored_curvature)
            )
        )
        stack.enter_context(replace(residual, "armijo", measurement.measure("line_search", residual.armijo)))
        stack.enter_context(replace(residual, "pcg", counts.pcg))
        stack.enter_context(replace(residual, "residual_step", measured_step))
        return

    solve_block = mlp.solve_block

    def measured_block(block, config, count, rng, use_residual):
        prior = counts.cg_iterations
        with measurement.solve():
            result = (
                zero_mlp_block(block, config, counts)
                if args.cg_mode == "zero_cg"
                else solve_block(block, config, count, rng, use_residual)
            )
        _, products, refined, _, _ = result
        counts.residual_check_hvp += products - (counts.cg_iterations - prior)
        if args.cg_mode == "warm_cg":
            counts.duplicates += int(refined)
        return result

    stack.enter_context(replace(mlp, "MlpPoint", measurement.measure("curvature", mlp.MlpPoint)))
    stack.enter_context(replace(MlpPoint, "blocks", measurement.measure("curvature", MlpPoint.blocks)))
    stack.enter_context(replace(mlp, "backtrack", measurement.measure("line_search", mlp.backtrack)))
    stack.enter_context(replace(mlp, "solve_block", measured_block))


def select_operator(model, train, splits, args, device, rng):
    loss = nn.CrossEntropyLoss()
    if args.head == "mlp":
        return mlp.select_mlp_operator(model, train, splits, args, device, rng, loss)
    return runner.select_operator(model, train, splits, args, device, rng, loss)


def configure(job, out, data_root, device, inputs_root):
    config = job["config"]
    options = runner.DEFAULTS | {"prox_anchor": 0.0, "cg_mode": "warm_cg"}
    if unknown := config.keys() - options.keys():
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    args = argparse.Namespace(
        **(options | config),
        **{key: job[key] for key in ("id", "setting", "task", "method", "arm", "seed", "rounds", "head")},
        phase=job["runner_phase"],
        data_root=data_root,
        device=device,
        out=out,
        split=inputs_root / job["split"]["path"],
    )
    if args.head == "mlp":
        seeds = (11, 23) if args.phase == "validation" else (101, 102, 103)
        if args.phase not in ("validation", "final") or args.seed not in seeds or args.rounds != 10:
            raise ValueError("Expected the R10 MLP protocol with separate validation and test seeds")
    else:
        runner.check_linear_phase(args)
    if args.method not in runner.METHODS or args.head not in ("linear", "mlp") or args.prox_anchor != 0:
        raise ValueError("Training requires a registered head and method and prox_anchor=0")
    if args.cg_mode not in CG_MODES:
        raise ValueError(f"Unknown CG mode {args.cg_mode}")
    args.cg_mode = CG_MODES[args.cg_mode]
    if args.method == "fhan_residual":
        zero = args.cg_mode == "zero_cg"
        if (
            (zero and args.columns != 0)
            or (not zero and args.columns < 1)
            or (
                args.head == "mlp"
                and (args.cg_mode == "nystrom_pcg" or args.block_rate or args.warmup_rounds)
            )
            or not 0 < args.residual_cap <= 1
            or not 0 < args.warmup_cap <= 1
        ):
            raise ValueError("Incompatible CG mode, column budget, MLP schedule, or residual cap")
    args.effective_warmup_cap = min(0.25, args.residual_cap, args.warmup_cap)
    return args


def read_inputs(job, args, task):
    root = (args.data_root / "features" if args.head == "mlp" else args.data_root) / args.task
    receipt = read_json(root / "receipt.json")["splits"]
    locked_split = read_json(args.split)
    train, valid = locked_split["train"], locked_split["validation"]
    partition_hash = runner.split_hash(train, valid)
    spec = job["split"]
    if (
        locked_split["seed"] != args.seed
        or locked_split["groups"] != task.clients
        or len(train) != task.clients
        or spec["partition_sha256"] != partition_hash
        or locked_split.get("hash", partition_hash) != partition_hash
    ):
        raise ValueError(f"{args.id}: paired partition seed, client count or SHA-256 mismatch")
    evaluation = "test" if args.phase == "final" else "val" if "val" in receipt else "holdout"
    expected_evaluation = job.get("evaluation", evaluation)
    if {"training_holdout": "holdout"}.get(expected_evaluation, expected_evaluation) != evaluation:
        raise ValueError(f"{args.id}: evaluation split mismatch")

    def load(name):
        expected = job["features"][name]
        if any(receipt[name][key] != value for key, value in expected.items()):
            raise ValueError(f"{args.id}: {name} feature receipt mismatch")
        x, y = runner.features(root, name)
        if x.shape != (expected["rows"], task.width) or y.shape != (expected["rows"],) or not len(y):
            raise ValueError(f"{args.id}: unexpected {name} tensor shape")
        if int(y.min()) < 0 or int(y.max()) >= task.classes:
            raise ValueError(f"{args.id}: {name} classes outside the registered range")
        return x, y

    x, y = load("train")
    indices = list(chain.from_iterable(train)) + valid
    if (
        not indices
        or min(indices) < 0
        or max(indices) >= len(y)
        or len(set(indices)) != len(indices)
        or any(not local for local in train)
    ):
        raise ValueError(f"{args.id}: invalid or overlapping paired partition indices")
    eval_x, eval_y = (x[valid], y[valid]) if evaluation == "holdout" else load(evaluation)
    if len(eval_y) != spec["eval_rows"] or not len(eval_y):
        raise ValueError(f"{args.id}: evaluation row count mismatch")
    return runner.FeatDataset(x, y), train, (eval_x, eval_y), receipt, partition_hash, evaluation


def run(job, out, data_root, device, *, inputs_root=HERE):
    args = configure(job, out, data_root, device, inputs_root)
    task = runner.TASKS.get(args.task, TASKS[args.task])
    train, split, evaluation, receipt, partition_hash, eval_name = read_inputs(job, args, task)
    args.batch_size = args.batch_size or (10 if args.method in ("fedavg", "fedprox") else task.curve_batch)
    args.lam = args.wd = 0.02 if args.head == "mlp" else 0.005
    args.dmin, args.rate = args.columns, 0.0
    device = torch.device(device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = (
        runner.MLPHead(task.width, task.classes)
        if args.head == "mlp"
        else nn.Linear(task.width, task.classes, bias=False)
    ).to(device)
    rng = torch.Generator(device=device).manual_seed(args.seed + 8319)
    initial = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()
    if job["split"].get("initialization_sha256", initial) != initial:
        raise ValueError(f"{args.id}: initial model SHA-256 mismatch")
    is_residual = args.method == "fhan_residual"
    metadata = vars(args) | {
        "partition_sha256": partition_hash,
        "initialization_sha256": initial,
        "effective_cg_mode": args.cg_mode,
        "eval_split": eval_name,
        "clients": len(split),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "features": receipt,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    if "cg_mode" in job["config"]:
        metadata["cg_mode"] = job["config"]["cg_mode"]
    if is_residual:
        scope = "damped principal Hessian blocks" if args.head == "mlp" else "regularized linear-head Hessian"
        metadata.update(
            curvature_scope=scope,
            curvature_s_scope="objective preparation, column sampling and column products",
            solve_s_scope="RHS, sketch/CG solve and residual checks, excluding column work",
            client_train_s_scope="serial data iteration and local update through line search",
        )

    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", metadata)
    status = {"status": "incomplete"}
    rnd = 0
    counts = None
    try:
        operator = select_operator(model, train, split, args, device, rng)
        cumulative = dict.fromkeys(("up_bytes", "down_bytes", "train_s"), 0)
        with (out / "rounds.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            for rnd in range(args.rounds + 1):
                row = {"round": rnd}
                if rnd:
                    measurement, counts = RoundMeasurement(device), SolveCounts()

                    def loader(cid):
                        if args.local_epochs == 1:
                            batches = runner.client_loader(
                                train, split[cid], args.batch_size, args.seed, rnd, cid
                            )
                        else:
                            batches = chain.from_iterable(
                                runner.client_loader(
                                    train, split[cid], args.batch_size, args.seed, rnd, cid, epoch=e
                                )
                                for e in range(args.local_epochs)
                            )
                        return measurement.client(batches) if is_residual else batches

                    sync(device)
                    with ExitStack() as stack:
                        measurement.observe_resets(stack)
                        if is_residual:
                            instrument_residual(stack, measurement, counts, args, rnd)
                        start = perf_counter()
                        row.update(operator(loader, rnd))
                        sync(device)
                        row["train_s"] = perf_counter() - start
                    row.update(measurement.result())
                    aux = row.setdefault("auxiliary_gradient_evals", 0)
                    row["update_gradient_evals"] = row["gradient_evals"] - aux
                    if args.head == "linear" and args.method not in ("fedavg", "fedprox"):
                        assert args.batch_size == job["local"] and args.local_epochs == 1
                        assert row["update_gradient_evals"] == job["k"]
                    row["deduplicated_hvp"] = row["hvp_evals"] - counts.duplicates
                    if is_residual:
                        row.update(counts.flags())
                        if args.head == "mlp":
                            row.update(
                                cg_iterations=counts.cg_iterations,
                                residual_check_hvp=counts.residual_check_hvp,
                                fp64_retries=0,
                            )
                    if any(not bool(p.isfinite().all()) for p in model.parameters()):
                        raise FloatingPointError(f"Nonfinite parameters at round {rnd}")
                    for key in cumulative:
                        cumulative[key] += row[key]
                        row[f"{key}_cumulative"] = cumulative[key]
                start = perf_counter()
                row.update(
                    runner.metrics(model, *evaluation, device, task.classes), eval_s=perf_counter() - start
                )
                if not math.isfinite(row["acc"]):
                    raise FloatingPointError(f"Nonfinite accuracy at round {rnd}")
                writer.writerow(row)
                stream.flush()
                print(
                    f"{args.task} {args.method} s{args.seed} {rnd}/{args.rounds}: {row['acc']:.3f}",
                    flush=True,
                )
        status = {"status": "complete", "rounds": args.rounds}
    except Exception as error:
        status = {"status": "failed", "round": rnd, "error": str(error)}
        if is_residual and counts is not None:
            status.update(counts.flags(), cg_iterations=counts.cg_iterations)
        raise
    finally:
        write_json(out / "status.json", status)
