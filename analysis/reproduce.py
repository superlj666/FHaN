"""Rebuild the empirical tables and figures from compact or freshly trained logs."""
import argparse
import csv
import json
from pathlib import Path

from metrics import (ABLATION, MAIN, RECORDS, benchmarks, load_runs, overview, pareto,
                     seed_metrics, sensitivity, timing)


def write_csv(out, name, rows):
    rows = list(rows)
    with (out / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--runs", type=Path, help="Root of the 648 training run directories")
    parser.add_argument("--timing", type=Path, help="Override the archived timing observations")
    parser.add_argument("--tables-only", action="store_true", help="Do not import plotting dependencies")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.runs)
    metrics = seed_metrics(runs)
    points = list(pareto(metrics))
    sweep = list(sensitivity(metrics))
    write_csv(out, "benchmarks", benchmarks(runs))
    write_csv(out, "per_seed", metrics.values())
    write_csv(out, "main", overview(metrics, MAIN))
    write_csv(out, "ablation", overview(metrics, ABLATION))
    write_csv(out, "pareto", points)
    write_csv(out, "sensitivity", sweep)
    source = args.timing or RECORDS / "timing.json"
    print("Timing observations:", source)
    write_csv(out, "timing", timing(metrics, json.loads(source.read_text())))
    if not args.tables_only:
        from figures import curves, pareto_plot, robustness
        pareto_plot(points, out)
        curves(runs, metrics, out)
        curves(runs, metrics, out, ablation=True)
        robustness(sweep, out)
    print(f"Processed {len(runs)} trajectories. Wrote results to {out}")


if __name__ == "__main__":
    main()
