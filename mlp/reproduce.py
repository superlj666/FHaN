"""Recompute the CIFAR-100 MLP validation choice and paired R10 results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
GRID = ("g00", "g01", "g02", "g03")
ARMS = ("fhan_res", "cg_zero", "fedavg")
VALIDATION_SEEDS = (11, 23)
TEST_SEEDS = (101, 102, 103)
FLAGS = ("cg_nonpositive", "cg_negative", "cg_nonfinite", "cg_fallbacks")
FIELDS = ("phase", "arm", "seed", "round", "correct", "count", *FLAGS, "deduplicated_hvp")


def curves(rows, phase, arms, seeds):
    series = {(arm, seed): {} for arm in arms for seed in seeds}
    for row in rows:
        if row["phase"] != phase:
            continue
        key = row["arm"], int(row["seed"])
        r, correct, n = (int(row[k]) for k in ("round", "correct", "count"))
        if (key not in series or r in series[key] or not 0 <= correct <= n
                or n != PROTOCOL["splits"][str(key[1])]["eval_rows"]):
            raise ValueError(f"Invalid or repeated observation: {row}")
        series[key][r] = 100 * correct / n
    for key, points in series.items():
        if set(points) != set(range(11)):
            raise ValueError(f"Expected rounds 0–10 for {key}")
    return series


def select(rows):
    series = curves(rows, "validation", GRID, VALIDATION_SEEDS)
    scores = {}
    for arm in GRID:
        trials = [series[arm, seed] for seed in VALIDATION_SEEDS]
        scores[arm] = {
            "mean_accuracy": mean(t[10] for t in trials),
            "worst_end_to_peak_loss": max(max(t.values()) - t[10] for t in trials),
        }
    winner = min(GRID, key=lambda k: (-scores[k]["mean_accuracy"], k != "g00",
                                      scores[k]["worst_end_to_peak_loss"], k))
    return {"candidate": winner, "scores": scores, "config": PROTOCOL["configs"][winner]}


def summarize(rows, out):
    if {row["phase"] for row in rows} != {"validation", "final"}:
        raise ValueError("Expected validation and final records only")
    selection = select(rows)
    series = curves(rows, "final", ARMS, TEST_SEEDS)
    results = {}
    print("FedAvg selection", selection["candidate"])
    for arm in ARMS:
        acc = [series[arm, seed][10] for seed in TEST_SEEDS]
        result = {"accuracy_pct": acc, "mean": mean(acc), "sample_sd": stdev(acc)}
        if arm != "fedavg":
            updates = [r for r in rows if r["arm"] == arm and int(r["round"]) > 0]
            result["cg_events"] = {k: sum(int(r[k]) for r in updates) for k in FLAGS}
            result["deduplicated_hvp"] = sum(int(r["deduplicated_hvp"]) for r in updates)
        results[arm] = result
        print(f"{arm:>10}  {mean(acc):.2f} ± {stdev(acc):.2f}%")
    gap = results["fhan_res"]["mean"] - results["fedavg"]["mean"]
    print(f"FHaN-Res minus FedAvg at R10: {gap:+.2f} pp")
    report = {"selection": selection, "test_seeds": TEST_SEEDS, "r10": results,
              "fhan_res_minus_fedavg_pp": gap}
    out.mkdir(parents=True, exist_ok=True)
    (out / "mlp.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=HERE / "rounds.csv")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    with args.records.open(newline="") as stream:
        report = summarize(list(csv.DictReader(stream)), args.out)
    if args.records.resolve() == HERE / "rounds.csv":
        if (report["selection"]["candidate"] != PROTOCOL["fedavg_winner"]
                or round(report["fhan_res_minus_fedavg_pp"], 1) != -7.5):
            raise ValueError("Reference records disagree with the reported comparison")
