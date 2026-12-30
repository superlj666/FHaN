# Recompute the empirical results

Run from the repository root. The default path recomputes summary statistics and figures from archived observations on CPU. Only the plotting step needs NumPy and Matplotlib. Python 3.10 or newer is required.

```sh
python analysis/reproduce.py --out outputs
python analysis/test_analysis.py
```

Use `--tables-only` to run without plotting libraries. The tests compare the rounded main and ablation table entries against manuscript values and check the target window, byte cutoffs, Pareto frontiers, timing model and sweep coverage. The manuscript cells in the tests are independent checks. They are never read by the figure or table generators.

## Output guide

| Paper item | Output | Interpretation |
|---|---|---|
| Benchmark table | `benchmarks.csv` | Infer feature width from the R1 FP32 head payload, active count and class count. |
| Main comparison | `main.csv` | Read per-task `*_MB_R200`, `tasks_R200`, `mean_MB_R200`, `mean_hit_R200`, and `B2_pct` through `B128_pct`. |
| Fig. 2 | `fig_tpami_pareto.pdf`, `pareto.csv` | Mean same-round accuracy versus cumulative MB at R16, R64 and R128. A point is dominated if another uses at most its bytes with at least its accuracy and improves one of the two. |
| Fig. 3 | `fig_tpami_main_curves.pdf` | Six benchmarks, all 11 methods, R1–200. The x-axis is logarithmic. Shading covers one sample SD over three seeds for FHaN-Res and FedAvg. |
| Fig. 4 and ablation table | `fig_tpami_ablation.pdf`, `ablation.csv` | The table includes seven arms. The three illustrated tasks omit uniform sampling to match the plotted comparison. Read `R16_pct`, `R64_pct`, `R128_pct` and `HVP_R128` for same-round scores and work. |
| Fig. 5 | `fig_tpami_robustness.pdf`, `sensitivity.csv` | Five discrete levels per axis. The plot shows **B16**, the one-column R16 byte budget. The CSV also includes B32/B64/B128, same-round R128, cumulative HVPs and R128-capped target reach. |
| Timing discussion | `timing.csv` | Local and server milliseconds, and modeled seconds to target at 10, 50 and 100 Mbps for both client compute policies. |
| Audit trail | `per_seed.csv` | The 648 unique trajectories, with actual matched rounds, first qualifying rounds and per-run scores. |

The plotting code reconstructs the paper panels from scalar observations. Rendering may vary with fonts and Matplotlib versions. The empirical summaries use unrounded values. The overview tables weight the six tasks equally, each with three paired seeds. `drop_to_R200_pp` averages the difference between each run's best R1–200 score and its final score.

## Reading the two horizons

Each task has one threshold, 95% of the three-seed mean R200 accuracy of FedAvg at the 100-client anchor. The first qualifying round starts a streak of three consecutive hits. The comparison uses correct counts and excludes R0. The first round, rather than the end of the streak, determines the charged traffic. A missing hit is blank at seed level. A dataset cost is infinite if any of its three seeds misses the target. An incomplete dataset makes the six-task mean infinite.

**Ablation reach caveat.** The manuscript's traffic and reach entries match the full R200 logs. Its accuracy, work and plotted curves stop at R128. Applying a strict R128 cap to reach changes FHaN-Fix from 3/6 to 2/6 fully reached tasks because CIFAR-100 seed 103 first qualifies at R132. Both `tasks_R128` and `tasks_R200` are exported to make this distinction explicit.

For `B<n>`, use the latest round whose total bytes fit the same task, setting and seed's one-column budget at round *n*. For example, B16 uses FedNew R10. The main table's 4D–256D correspond to B2, B4, B8, B16, B32, B64 and B128. R0 supplies the initial score if the first update exceeds the budget. All MB values count aggregate uplink plus downlink divided by one million. A different number of active clients changes the absolute budget.

## Replay fresh training logs

```sh
python analysis/reproduce.py --runs path/to/runs --out new-results
```

Supply all 648 trajectories with the directory layout `<setting>/<task>-<arm>-s<seed>/rounds.csv` under `--runs`. The key list comes from `expected_keys()` in [metrics.py](metrics.py). Anchor runs include R0–200 and all other settings include R0–128. Required columns are `round`, `correct`, `count`, `up_bytes_cumulative`, `down_bytes_cumulative` and `hvp_evals`. The last three may be blank only at initialization.

By default even a fresh run uses the archived GPU microbenchmarks for the time model. Pass `--timing path/to/timing_raw.json` to use the training script’s timing output. The [record format](../records/README.md) specifies the two-dataset timing input. Measurements over rounds 4–13 give the mean client compute time L in milliseconds (including FedNew dual updates) and the mean server time S. Each round contributes one mean of 10 clients. Local and server SDs use 10 rounds. Times to target use the three R200 training trajectories' qualifying rounds R and total MB P. For per-client bandwidth B in Mbps the modeled seconds are

```text
R * (0.1 + (q * L + S) / 1000) + 8 * P / (10 * B)
```

Here q is 1 for parallel compute and 10 for serial compute. Both use independent per-client links. The model assumes a 0.1-second handshake per round and excludes the two subsequent confirmation rounds, evaluation, stragglers and network jitter. It estimates latency from single-GPU measurements. No physical fleet was timed.
