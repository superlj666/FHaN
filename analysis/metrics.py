"""Paper estimands computed from integer counts and measured cumulative payloads."""
from bisect import bisect_right
from collections import defaultdict
import csv
import gzip
from itertools import product
from math import inf
from pathlib import Path
from statistics import mean, stdev
from typing import NamedTuple


RECORDS = Path(__file__).resolve().parents[1] / "records"
ANCHOR = "anchor_m100_a0.1_p10"
TASKS = {
    "c100-linear": "CIFAR-100 / ViT-B/16", "food-res": "Food-101 / ResNet-50",
    "office-vit": "Office-Home / ViT-B/16", "clinc-bert": "CLINC150 / BERT-Base",
    "bank-bert": "BANKING77 / BERT-Base", "ledgar-bert": "LEDGAR / BERT-Base",
}
SEEDS = (101, 102, 103)
MAIN = ("warm_1col", "fhan", "fedavg", "fedprox", "fedsophia", "localnewton",
        "fednew", "nysfed", "fonn", "fedns", "fedpm")
ABLATION = ("cg_zero", "warm_1col", "warm_4col", "warm_16col",
            "warm_1col_uniform", "warm_1col_noguard", "fhan")
SWEEP = ("warm_1col", "cg_zero", "fedavg", "localnewton", "fednew")
PAIR = ("food-res", "clinc-bert")
AXES = {
    "alpha": ("alpha_0.05", ANCHOR, "alpha_0.3", "alpha_0.5", "alpha_1.0"),
    "p": ("p_5", ANCHOR, "p_20", "p_30", "p_50"),
    "m": ("m_20", "m_50", ANCHOR, "m_150", "m_200"),
}
SETTINGS = tuple(dict.fromkeys(z for axis in AXES.values() for z in axis))
BUDGETS = (2, 4, 8, 16, 32, 64, 128)
SNAPSHOTS = (16, 64, 128)


class Point(NamedTuple):
    correct: int
    count: int
    payload: int
    hvps: int

    @property
    def acc(self):
        return 100 * self.correct / self.count


def expected_keys():
    arms = sorted(set(MAIN) | set(ABLATION))
    yield from product([ANCHOR], TASKS, arms, SEEDS)
    yield from product([z for z in SETTINGS if z != ANCHOR], PAIR, SWEEP, SEEDS)


def raw_rows(run_dir):
    """Read either the public compact log or the same fields from a training run."""
    if run_dir is None:
        with gzip.open(RECORDS / "rounds.csv.gz", "rt", newline="") as f:
            for r in csv.DictReader(f):
                yield (r["setting"], r["task"], r["arm"], int(r["seed"])), r
    else:
        for key in expected_keys():
            setting, task, arm, seed = key
            path = Path(run_dir) / setting / f"{task}-{arm}-s{seed}" / "rounds.csv"
            with path.open(newline="") as f:
                for r in csv.DictReader(f):
                    yield key, r


def load_runs(run_dir=None):
    runs = defaultdict(list)
    test_sizes = {}
    for key, r in raw_rows(run_dir):
        series = runs[key]
        i = int(r["round"])
        if i != len(series):
            raise ValueError(f"Missing, duplicate or unsorted round {key} R{i}")
        up, down, hv = (int(r[k] or ("0" if i == 0 else "")) for k in
                        ("up_bytes_cumulative", "down_bytes_cumulative", "hvp_evals"))
        x = Point(int(r["correct"]), int(r["count"]), up + down, hv)
        if (not 0 <= x.correct <= x.count or x.count == 0 or x.hvps < 0
                or x.count != test_sizes.setdefault(key[1], x.count)
                or (i == 0 and (x.payload or x.hvps))
                or (i and x.payload <= series[-1].payload)):
            raise ValueError(f"Invalid observation {key} R{i}")
        series.append(x)
    if set(runs) != set(expected_keys()):
        raise ValueError("Expected 288 anchor and 360 non-anchor trajectories")
    for key, series in runs.items():
        if len(series) != (201 if key[0] == ANCHOR else 129):
            raise ValueError(f"Unexpected trajectory length {key}: {len(series)}")
    return dict(runs)


def first_hit(series, reference_sum, horizon):
    """First round of the earliest three-round streak. R0 cannot qualify."""
    for i in range(1, horizon - 1):
        if 60 * min(x.correct for x in series[i:i+3]) >= 19 * reference_sum:
            return i
    return None


def affordable(series, byte_limit):
    """Use R0 when a first update is unaffordable. No interpolation."""
    return bisect_right(series, byte_limit, key=lambda x: x.payload) - 1


def benchmarks(runs):
    """Infer the bias-free FP32 head size from the observed 2D anchor payload."""
    classes = (100, 101, 65, 150, 77, 100)
    for task, n in zip(TASKS, classes, strict=True):
        row = runs[ANCHOR, task, "warm_1col", 101][1]
        # 10 active clients, upload and download, 4 bytes per scalar.
        width, extra = divmod(row.payload, 10 * 2 * 4 * n)
        if extra or width <= 0:
            raise ValueError(f"Invalid FP32 head payload on {task}")
        yield dict(task=task, name=TASKS[task], width=width, classes=n,
                   parameters=width*n, bytes_per_client=width*n*8, test_examples=row.count)


def seed_metrics(runs):
    targets = {task: sum(runs[ANCHOR, task, "fedavg", seed][200].correct for seed in SEEDS)
               for task in TASKS}
    results = {}
    for key in expected_keys():
        setting, task, arm, seed = key
        series = runs[key]
        anchor = runs[setting, task, "warm_1col", seed]
        info = dict(setting=setting, task=task, arm=arm, seed=seed,
                    target_pct=95 * targets[task] / (3 * series[0].count))
        for horizon in (128, 200):
            hit = first_hit(series, targets[task], horizon) if horizon < len(series) else None
            info[f"hit_R{horizon}"] = hit
            info[f"MB_R{horizon}"] = series[hit].payload / 1e6 if hit else None
        for b in BUDGETS:
            i = affordable(series, anchor[b].payload)
            info[f"B{b}_round"] = i
            info[f"B{b}_pct"] = series[i].acc
        for i in SNAPSHOTS:
            info[f"R{i}_pct"] = series[i].acc
            info[f"R{i}_MB"] = series[i].payload / 1e6
        info["HVP_R128"] = sum(x.hvps for x in series[1:129])
        info["drop_to_R200_pp"] = (max(x.acc for x in series[1:]) - series[-1].acc
                                   if len(series) == 201 else None)
        results[key] = info
    return results


def overview(metrics, arms):
    """One row per arm. Complete reach requires every paired seed in a dataset."""
    for arm in arms:
        rows = [metrics[ANCHOR, t, arm, s] for t, s in product(TASKS, SEEDS)]
        out = dict(arm=arm)
        for horizon in (200, 128):
            hits = 0
            for t in TASKS:
                values = [metrics[ANCHOR, t, arm, s][f"MB_R{horizon}"] for s in SEEDS]
                reached = None not in values
                hits += reached
                out[f"{t}_MB_R{horizon}"] = mean(values) if reached else inf
            out[f"tasks_R{horizon}"] = hits
            for field in ("MB", "hit"):
                k = f"{field}_R{horizon}"
                out[f"mean_{k}"] = mean(r[k] for r in rows) if hits == len(TASKS) else inf
        for field in ([f"B{i}_pct" for i in BUDGETS] +
                      [f"R{i}_pct" for i in SNAPSHOTS] + ["HVP_R128", "drop_to_R200_pp"]):
            out[field] = mean(r[field] for r in rows)
        yield out


def pareto(metrics):
    for i in SNAPSHOTS:
        points = {}
        for arm in MAIN:
            rows = [metrics[ANCHOR, t, arm, s] for t, s in product(TASKS, SEEDS)]
            points[arm] = (mean(r[f"R{i}_MB"] for r in rows), mean(r[f"R{i}_pct"] for r in rows))
        for arm, (x, y) in points.items():
            dominated = any(u <= x and v >= y and (u < x or v > y) for u, v in points.values())
            yield dict(round=i, arm=arm, MB=x, accuracy_pct=y, frontier=not dominated)


def sensitivity(metrics):
    for z, t, arm in product(SETTINGS, PAIR, SWEEP):
        rows = [metrics[z, t, arm, s] for s in SEEDS]
        mb = [r["MB_R128"] for r in rows if r["hit_R128"]]
        out = dict(setting=z, task=t, arm=arm, reached=len(mb),
                   MB=mean(mb) if len(mb) == 3 else inf,
                   MB_sd=stdev(mb) if len(mb) == 3 else None)
        for k in ("B16_pct", "B32_pct", "B64_pct", "B128_pct", "R128_pct", "HVP_R128"):
            out[k] = mean(r[k] for r in rows)
            out[k + "_sd"] = stdev(r[k] for r in rows)
        yield out


def timing(metrics, raw):
    """Synchronized local and server observations plus the per-link latency model."""
    cases = {(v["task"], v["arm"]): v for v in raw["runs"]}
    if len(raw["runs"]) != 10 or set(cases) != set(product(PAIR, SWEEP)):
        raise ValueError("Timing requires both datasets and all five methods")
    for (task, arm), case in cases.items():
        local, server = [], []
        if case["seed"] != 101 or len(case["rounds"]) != 13:
            raise ValueError("Timing uses seed 101 and rounds 1–13")
        for i, r in enumerate(case["rounds"], 1):
            if r["round"] != i or r["warmup"] != (i <= 3):
                raise ValueError("Invalid measurement window")
            if i <= 3:
                continue
            clients = [(c + d) / 1e6 for c, d in zip(r["client_ns"], r["dual_ns"], strict=True)]
            if len(clients) != 10 or min(clients) <= 0 or r["server_ns"] <= 0:
                raise ValueError("Missing timing observations")
            local.append(mean(clients))
            server.append(r["server_ns"] / 1e6)
        out = dict(task=task, arm=arm, local_ms=mean(local), local_sd=stdev(local),
                   server_ms=mean(server), server_sd=stdev(server))
        for bandwidth, q in product((10, 50, 100), (1, 10)):
            name = ("parallel" if q == 1 else "serial") + f"_{bandwidth}Mbps_s"
            times = []
            for seed in SEEDS:
                row = metrics[ANCHOR, task, arm, seed]
                hit, mb = row["hit_R200"], row["MB_R200"]
                value = (hit * (0.1 + (q * mean(local) + mean(server)) / 1000)
                         + 8 * mb / (10 * bandwidth)) if hit else inf
                times.append(value)
                out[f"{name}_{seed}"] = value
            out[name] = mean(times)
            out[name + "_sd"] = stdev(times) if inf not in times else None
        yield out
