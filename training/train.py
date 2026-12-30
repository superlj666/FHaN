"""Reproduce the paired linear-head experiments and synchronized timing measurements."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import warnings

import optimizers
from optimizers import s4, s6, torch

CONFIG = Path(__file__).resolve().parent / "config"
TASKS = ("c100-linear", "food-res", "office-vit", "clinc-bert", "bank-bert", "ledgar-bert")
PAIR = ("clinc-bert", "food-res")
SEEDS = (101, 102, 103)
ANCHOR = "anchor_m100_a0.1_p10"
SWEEP = ("warm_1col", "cg_zero", "fedavg", "localnewton", "fednew")
VARIANTS = {
    "warm_4col": dict(columns=4),
    "warm_1col_uniform": dict(sampling="uniform"),
    "warm_1col_noguard": dict(
        residual_damping=0.0, step_rule="constant", step_decay=0.0, warmup_rounds=0, prox_anchor=0.0
    ),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def encode(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = encode(data)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to replace a different file: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    return digest(payload)


def shortlist(scores):
    valid = [key for key, value in scores.items() if value is not None]
    if len(valid) < 4:
        raise ValueError("Fewer than four finite screen results")
    return sorted(valid, key=lambda k: (-scores[k], k))[:4]


def winner(review):
    valid = [k for k, scores in review.items() if None not in scores]
    if not valid:
        raise ValueError("No candidate completed all three validation seeds")
    return min(valid, key=lambda k: (-sum(review[k]), k))


def validate_lock(item, lock, count):
    grid = item["grid"]
    scores, review = lock["correct_R50"], lock["review_correct"]
    assert len(grid) == len({json.dumps(c, sort_keys=True) for c in grid.values()}) == 16
    assert set(scores) == set(grid) and lock["count"] == count and lock["seeds"] == list(SEEDS)
    assert lock["top4"] == shortlist(scores) and set(review) == set(lock["top4"])
    assert all(len(v) == 3 and v[0] == scores[k] for k, v in review.items())
    assert all(
        v is None or 0 <= v <= count for v in [*scores.values(), *(x for r in review.values() for x in r)]
    )
    assert lock["candidate"] == winner(review) and lock["config"] == grid[lock["candidate"]]


def load_protocol(task):
    cfg = read(CONFIG / f"{task}.json")
    raw = (CONFIG / f"{task}.json.gz").read_bytes()
    assert digest(raw) == cfg["inputs_sha256"]
    files = json.loads(gzip.decompress(raw))
    assert len(cfg["methods"]) == 13 and len(cfg["settings"]) == (13 if task in PAIR else 1)
    for item in cfg["methods"].values():
        validate_lock(item, item["selection"], cfg["valid_rows"])
    spec = s6.TASKS[task]
    for setting in cfg["settings"].values():
        for seed in SEEDS:
            meta = setting["seeds"][str(seed)]
            split, plan = files[meta["split"]], files[meta["roster"]]
            assert split["seed"] == plan["seed"] == seed and plan["task"] == task
            assert len(split["train"]) == split["groups"] == setting["clients"]
            assert all(len(part) == setting["local"] for part in split["train"])
            assert s4.runner.split_hash(split["train"], split["validation"]) == meta["partition_sha256"]
            assert digest(compact(plan["rounds"])) == meta["schedule_sha256"]
            assert len(plan["rounds"]) == 200
            assert all(
                len(ids) == setting["k"]
                and ids == sorted(set(ids))
                and 0 <= ids[0] <= ids[-1] < setting["clients"]
                for ids in plan["rounds"]
            )
            torch.manual_seed(seed)
            model = torch.nn.Linear(spec.width, spec.classes, bias=False)
            assert digest(model.weight.detach().numpy().tobytes()) == meta["initialization_sha256"]
    return cfg, files


def verify_features(root, task, cfg, phase, strict):
    folder = root / task
    receipt = read(folder / "receipt.json")["splits"]
    pooled = task in ("office-vit", "bank-bert")
    names = ["train"]
    if pooled or (phase in ("tune", "smoke") and task in ("clinc-bert", "ledgar-bert")):
        names.append("val")
    if phase == "run":
        names.append("test")
    labels = []
    for name in names:
        path = folder / f"{name}.pt"
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        info, expected = receipt[name], cfg["features"][name]
        if actual != info["sha256"] or info["rows"] != expected["rows"]:
            raise ValueError(f"Invalid feature receipt or unexpected row count: {path}")
        if actual != expected["sha256"]:
            if strict:
                raise ValueError(f"Feature file differs from the reference cache: {path}")
            warnings.warn(f"Re-extracted cache differs from the reference SHA-256: {path}")
        if name == "train" or (pooled and name == "val"):
            labels.extend(s4.runner.features(folder, name)[1].tolist())
    if digest(compact(labels)) != cfg["labels_sha256"]:
        raise ValueError(f"Incorrect training pool label order: {task}")
    return {k: receipt[k] for k in names}


def make_job(task, cfg, files, root, receipt, setting, arm, seed, lock, phase):
    group = cfg["settings"][setting]
    meta = group["seeds"][str(seed)]
    paths = {k: Path("inputs") / task / meta[k] for k in ("split", "roster")}
    save(root / paths["split"], files[meta["split"]])
    roster_hash = save(root / paths["roster"], files[meta["roster"]])
    local = group["local"]
    batch = min(10, local) if arm in ("fedavg", "fedprox") else local
    config = lock["config"] | VARIANTS.get(arm, {})
    if "batch_size" in config:
        config["batch_size"] = batch
    validation = phase in ("tune", "smoke")
    evaluation = ("val" if task in ("clinc-bert", "ledgar-bert") else "holdout") if validation else "test"
    rounds = {"tune": 50, "smoke": 2}.get(phase, 200 if setting == ANCHOR else 128)
    return dict(
        task=task,
        setting=f"{task}-{setting}",
        scenario=setting,
        seed=seed,
        head="linear",
        id=f"{task}-{arm}-s{seed}",
        arm=arm,
        method="fhan_residual" if arm.startswith("warm_") or arm == "cg_zero" else arm,
        runner_phase="validation" if validation else "final",
        evaluation=evaluation,
        rounds=rounds,
        clients=group["clients"],
        k=group["k"],
        alpha=group["alpha"],
        participation=group["k"] / group["clients"],
        local=local,
        batch_size=batch,
        lam=0.005,
        bias=False,
        config=config,
        candidate=lock["candidate"],
        lock=digest(encode(lock)),
        features=receipt,
        participation_path=str(paths["roster"]),
        participation_sha256=roster_hash,
        split=dict(
            path=str(paths["split"]),
            partition_sha256=meta["partition_sha256"],
            initialization_sha256=meta["initialization_sha256"],
            eval_rows=cfg["valid_rows"]
            if validation
            else (0 if phase == "timing" else cfg["features"]["test"]["rows"]),
        ),
    )


def tune(args, task, cfg, files, receipt, arm):
    item = cfg["methods"][arm]

    def score(key, seed):
        lock = dict(candidate=key, config=item["grid"][key])
        job = make_job(task, cfg, files, args.out, receipt, ANCHOR, arm, seed, lock, "tune")
        dest = args.out / "validation" / task / arm / key / str(seed)
        optimizers.run(job, dest, args.device, features=args.features, inputs_root=args.out)
        status = read(dest / "status.json")
        if status.get("failure_type") == "numerical_failure":
            return None
        with (dest / "rounds.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert (
            status["status"] == "complete" and len(rows) == 51 and int(rows[-1]["count"]) == cfg["valid_rows"]
        )
        return int(rows[-1]["correct"])

    scores = {key: score(key, 101) for key in item["grid"]}
    top = shortlist(scores)
    review = {key: [scores[key], score(key, 102), score(key, 103)] for key in top}
    best = winner(review)
    lock = dict(
        candidate=best,
        config=item["grid"][best],
        count=cfg["valid_rows"],
        seeds=list(SEEDS),
        correct_R50=scores,
        top4=top,
        review_correct=review,
        features={k: v["sha256"] for k, v in receipt.items()},
    )
    path = args.out / "locks" / task / f"{arm}.json"
    save(path, lock)
    validate_lock(item, read(path), cfg["valid_rows"])
    print(task, arm, "selected", best)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep protocol checks enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "smoke", "tune", "run", "timing"))
    parser.add_argument("--features", type=Path)
    parser.add_argument("--out", type=Path, default=Path("work"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--arm")
    parser.add_argument("--setting", help="Use 'anchor' or an exact sensitivity setting, e.g. p_5")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument(
        "--locks", type=Path, help="Read a new validation lock directory instead of the reference locks"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--strict", action="store_true", help="Require the historical feature file SHA-256 values"
    )
    args = parser.parse_args()
    if args.phase != "check" and args.features is None:
        parser.error("--features is required for training and timing")
    if args.phase in ("tune", "timing") and (args.setting or args.seed):
        parser.error("Tuning and timing use fixed seeds and the main setting")
    if args.locks and args.phase not in ("run", "timing"):
        parser.error("--locks applies only to run and timing")
    if args.setting == "anchor":
        args.setting = ANCHOR
    if args.phase == "smoke":
        args.task = args.task or "ledgar-bert"
        args.setting = args.setting or ANCHOR
        args.seed = args.seed or 101
        args.arm = args.arm or "warm_1col"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    timing = args.phase == "timing"
    device = torch.device(args.device)
    if timing and device.type != "cuda":
        parser.error("Timing requires a CUDA GPU")
    timed = []
    total = 0
    for task in TASKS:
        if (args.task and task != args.task) or (timing and task not in PAIR):
            continue
        cfg, files = load_protocol(task)
        receipt = None
        for setting in cfg["settings"]:
            if args.setting and setting != args.setting:
                continue
            if (args.phase == "tune" or timing) and setting != ANCHOR:
                continue
            arms = SWEEP if timing or setting != ANCHOR else list(cfg["methods"])
            if setting == ANCHOR and args.phase != "tune" and not timing:
                arms += list(VARIANTS)
            for arm in arms:
                if args.arm and arm != args.arm:
                    continue
                source = "warm_1col" if arm in VARIANTS else arm
                item = cfg["methods"][source]
                lock = item["selection"]
                if args.locks:
                    lock = read(args.locks / task / f"{source}.json")
                    validate_lock(item, lock, cfg["valid_rows"])
                    # Check the tuning cache before opening any held-out test tensors.
                    if receipt is None:
                        validation = verify_features(args.features, task, cfg, "tune", args.strict)
                    if lock["features"] != {k: v["sha256"] for k, v in validation.items()}:
                        raise ValueError(f"Validation features changed for {task}/{source}")
                if args.phase != "check" and receipt is None:
                    receipt = verify_features(args.features, task, cfg, args.phase, args.strict)
                if args.phase == "tune":
                    tune(args, task, cfg, files, receipt, arm)
                    total += 1
                    continue
                for seed in (101,) if timing else SEEDS:
                    if args.seed and args.seed != seed:
                        continue
                    total += 1
                    if args.phase == "check":
                        continue
                    job = make_job(task, cfg, files, args.out, receipt, setting, arm, seed, lock, args.phase)
                    if timing:
                        from benchmark import benchmark

                        timed.append(benchmark(job, device, args.out, args.features))
                    else:
                        dest = args.out / ("smoke" if args.phase == "smoke" else "runs") / setting / job["id"]
                        optimizers.run(job, dest, args.device, features=args.features, inputs_root=args.out)
                        assert read(dest / "status.json")["status"] == "complete"
    if not total:
        parser.error("No jobs match the selected combination")
    if timing:
        save(
            args.out / "timing_raw.json",
            dict(
                gpu=torch.cuda.get_device_name(device),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                warmup=3,
                measured=10,
                runs=timed,
            ),
        )
    print(args.phase, total, "selection groups" if args.phase == "tune" else "jobs")


if __name__ == "__main__":
    main()
