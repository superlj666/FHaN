"""Run the nonconvex CIFAR-100 experiment, including the FedAvg grid search."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import warnings

import numpy as np

from reproduce import (ARMS, FIELDS, GRID, HERE, PROTOCOL, TEST_SEEDS, VALIDATION_SEEDS,
                       select, summarize)

sys.path.insert(0, str(HERE.parent / "training" / "stage4_runtime"))
import engine


def partition(labels, seed, clients=30, alpha=1.0, validation_per_class=None):
    """Stratified common holdout, followed by capacity-constrained label skew."""
    labels = np.asarray(labels)
    holdout_rng = np.random.default_rng(441)
    split_rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    validation, by_class = [], []
    for cls in classes:
        indices = holdout_rng.permutation(np.flatnonzero(labels == cls))
        nval = len(indices) // 10 if validation_per_class is None else validation_per_class
        validation.extend(indices[:nval].tolist())
        by_class.append(split_rng.permutation(indices[nval:]))
    remaining, extra = divmod(sum(map(len, by_class)), clients)
    if extra or remaining == 0:
        raise ValueError("Training data must partition into equally sized nonempty clients.")
    cap = np.full(clients, remaining, dtype=int)
    assignment = [[] for _ in range(clients)]
    for cls in split_rng.permutation(len(classes)):
        weights = split_rng.dirichlet(np.full(clients, alpha))
        for index in by_class[cls]:
            eligible = weights * (cap > 0)
            cid = split_rng.choice(clients, p=eligible / eligible.sum())
            assignment[cid].append(int(index))
            cap[cid] -= 1
    return assignment, sorted(validation)


def prepare_split(labels, seed, out):
    train, valid = partition(labels, seed, clients=30, alpha=1., validation_per_class=50)
    spec = PROTOCOL["splits"][str(seed)]
    digest = engine.runner.split_hash(train, valid)
    if digest != spec["partition_sha256"]:
        raise ValueError(f"Partition mismatch at seed {seed}. Check CIFAR-100 training order.")
    path = f"inputs/s{seed}.json"
    engine.write_json(out / path, {"train": train, "validation": valid, "hash": digest,
                                   "seed": seed, "groups": len(train)})
    return spec | {"path": path}


def load_split(source, cache, name, receipt):
    """Make the shared runner's input layout without changing the feature cache."""
    path = source / f"{name}.pt"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = PROTOCOL["features"][name]
    if sha != expected["sha256"]:
        warnings.warn(f"{name}.pt differs from the reference file. Check the feature extractor.")
    receipt[name] = expected | {"sha256": sha}
    target = cache / path.name
    try:
        target.symlink_to(path.resolve())
    except OSError:
        shutil.copyfile(path, target)
    engine.write_json(cache / "receipt.json", {"splits": receipt})


def run_phase(phase, arms, seeds, configs, labels, receipt, root, out, device):
    rows = []
    for seed in seeds:
        split = prepare_split(labels, seed, out)
        for arm in arms:
            name = f"{arm}-s{seed}"
            job = {"id": name, "task": "c100-linear", "setting": "c100-vit-a1",
                   "method": "fhan_residual" if arm in ("cg_zero", "fhan_res") else "fedavg",
                   "head": "mlp", "arm": arm, "seed": seed, "rounds": 10,
                   "runner_phase": phase, "config": configs[arm], "split": split, "features": receipt}
            engine.run(job, out / name, root, device, inputs_root=out)
            with (out / name / "rounds.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    rows.append({"phase": phase, "arm": arm, "seed": seed,
                                 **{k: row[k] for k in FIELDS[3:]}})
    return rows


def train(features, out, device):
    source = features / "c100-linear"
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Use a fresh output directory: {out}")
    (out / "inputs").mkdir()
    receipt = {}
    with TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        cache = root / "features" / "c100-linear"
        cache.mkdir(parents=True)
        load_split(source, cache, "train", receipt)
        labels = engine.runner.features(cache, "train")[1].tolist()
        configs = PROTOCOL["configs"]
        rows = run_phase("validation", GRID, VALIDATION_SEEDS, configs, labels, receipt,
                         root, out, device)
        lock = out / "selection.json"
        engine.write_json(lock, select(rows))
        selected = json.loads(lock.read_text())
        load_split(source, cache, "test", receipt)
        rows += run_phase("final", ARMS, TEST_SEEDS, configs | {"fedavg": selected["config"]},
                          labels, receipt, root, out, device)
    with (out / "rounds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/mlp-runs"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train(args.features, args.out, args.device)
