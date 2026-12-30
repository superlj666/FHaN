"""Small offline regression suite. Expected cells are transcribed from the two tables."""
import json
import unittest
from collections import Counter
from math import isfinite

from metrics import (ABLATION, ANCHOR, BUDGETS, MAIN, Point, RECORDS, SNAPSHOTS, TASKS,
                     affordable, benchmarks, first_hit, load_runs, overview, pareto,
                     seed_metrics, sensitivity, timing)


# Each row contains 6 task costs, mean MB, rounds, then 4D through 256D accuracy.
MAIN_CELLS = {
    "warm_1col": "143.4 275.8 93.2 135.2 63.1 45.1 125.9 16.4 26.76 39.89 51.97 59.99 63.56 65.80 67.03",
    "fhan": "643.1 1014.9 169.1 inf inf inf inf inf 17.02 21.86 27.25 35.16 40.52 46.07 52.23",
    "fedavg": "145.4 766.7 111.8 1216.5 287.0 194.6 453.7 53.7 20.88 29.40 38.10 44.81 52.17 58.13 59.85",
    "fedprox": "178.2 766.7 126.5 1342.5 394.2 163.8 495.3 60.4 20.26 28.90 38.56 46.64 53.27 59.25 60.67",
    "fedsophia": "inf inf inf inf inf inf inf inf 5.11 9.78 17.15 25.56 32.83 38.59 40.41",
    "localnewton": "215.0 507.5 147.8 291.8 97.8 81.9 223.6 28.1 20.54 31.70 44.85 54.04 59.64 62.14 63.22",
    "fednew": "82.9 430.2 97.8 294.9 137.2 132.1 195.9 16.3 7.82 15.10 28.54 41.74 62.43 73.21 67.44",
    "nysfed": "190.5 1092.2 101.8 972.3 991.1 734.2 680.3 62.2 8.89 18.29 23.14 30.22 35.70 45.85 58.49",
    "fonn": "503.8 3221.3 215.7 inf inf inf inf inf 8.80 13.76 19.04 25.75 31.24 36.29 41.06",
    "fedns": "1566.7 8588.3 682.9 inf 4342.9 3870.7 inf inf 1.14 1.14 1.14 10.30 20.06 29.04 36.28",
    "fedpm": "446.1 3317.8 386.2 350.0 349.3 178.4 838.0 12.7 1.14 1.58 9.68 27.90 44.88 58.14 64.97",
}

# Complete tasks, mean MB, three same-round accuracies and cumulative HVP count.
ABLATION_CELLS = {
    "cg_zero": "6 139.5 57.25 64.98 67.07 9433",
    "warm_1col": "6 125.9 59.99 65.80 67.03 14448",
    "warm_4col": "6 125.6 60.03 65.81 67.08 18077",
    "warm_16col": "6 124.1 60.65 65.78 66.84 32867",
    "warm_1col_uniform": "6 125.9 59.99 65.72 66.95 14384",
    "warm_1col_noguard": "3 inf 34.94 33.89 33.48 21083",
    "fhan": "3 inf 35.16 46.07 52.23 20480",
}


class PaperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = load_runs()
        cls.metrics = seed_metrics(cls.runs)

    def test_registration(self):
        self.assertEqual(Counter(map(len, self.runs.values())), {201: 288, 129: 360})
        self.assertEqual([b["parameters"] for b in benchmarks(self.runs)],
                         [76800, 206848, 49920, 115200, 59136, 76800])

    def test_main_table(self):
        for row in overview(self.metrics, MAIN):
            costs = [row[f"{t}_MB_R200"] for t in TASKS]
            self.assertEqual(row["tasks_R200"], sum(map(isfinite, costs)))
            values = [f"{x:.1f}" for x in costs + [row["mean_MB_R200"], row["mean_hit_R200"]]]
            values.extend(f"{row[f'B{i}_pct']:.2f}" for i in BUDGETS)
            self.assertEqual(" ".join(values), MAIN_CELLS[row["arm"]], row["arm"])

    def test_ablation_table_and_horizons(self):
        for row in overview(self.metrics, ABLATION):
            acc = " ".join(f"{row[f'R{i}_pct']:.2f}" for i in SNAPSHOTS)
            text = f"{row['tasks_R200']} {row['mean_MB_R200']:.1f} {acc} {row['HVP_R128']:.0f}"
            self.assertEqual(text, ABLATION_CELLS[row["arm"]], row["arm"])
            if row["arm"] == "fhan":
                self.assertEqual(row["tasks_R128"], 2)
        self.assertEqual(self.metrics[ANCHOR, "c100-linear", "fhan", 103]["hit_R200"], 132)

    def test_pareto(self):
        pts = list(pareto(self.metrics))
        self.assertEqual([set(p["arm"] for p in pts if p["round"] == i and p["frontier"])
                          for i in SNAPSHOTS], [{"warm_1col", "fedpm"}, {"warm_1col", "fednew"},
                                              {"warm_1col", "fednew", "fedpm"}])

    def test_sensitivity(self):
        values = {(v["task"], v["setting"], v["arm"]): v for v in sensitivity(self.metrics)}
        self.assertEqual(len(values), 130)
        self.assertEqual(values["food-res", "m_20", "warm_1col"]["reached"], 1)
        for r in self.metrics.values():
            if r["arm"] == "fednew":
                self.assertEqual([r[f"B{i}_round"] for i in (16, 32, 64, 128)], [10, 21, 42, 85])

    def test_timing(self):
        raw = json.loads((RECORDS / "timing.json").read_text())
        rows = {(r["task"], r["arm"]): r for r in timing(self.metrics, raw)}
        for task, times in [("food-res", [6.21, 8.65]), ("clinc-bert", [3.70, 6.90])]:
            self.assertEqual([round(rows[task, arm]["parallel_50Mbps_s"], 2)
                              for arm in ("warm_1col", "fednew")], times)

    def test_window_and_budget_boundaries(self):
        rows = [Point(correct, 20, i*20, 0) for i, correct in enumerate([19, 19, 19, 18, 19, 19, 19])]
        self.assertEqual(first_hit(rows, 60, 6), 4)
        self.assertIsNone(first_hit(rows, 60, 5))
        self.assertEqual(affordable(rows, 19), 0)
        self.assertEqual(affordable(rows, 20), 1)


if __name__ == "__main__":
    unittest.main()
