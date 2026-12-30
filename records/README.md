# Empirical observations

`rounds.csv.gz` contains integer observations from the original cross-device test logs. It preserves the task, setting, arm, seed, round, number of correct predictions, test set size, cumulative uplink and downlink bytes and per-round Hessian–vector product count. Empty initialization counters are recorded as zero. Scores, budgets, reach flags and plots are computed by [the analysis scripts](../analysis/README.md). The file excludes examples, feature vectors, predictions, trained weights, machine paths and deployment records.

| Source | Unique trajectories | Scope |
|---|---:|---|
| Stage 12b | 195 | Five retained tasks, 13 arms, three paired seeds |
| Stage 14 | 39 | LEDGAR, 13 cross-device arms, three paired seeds |
| Stage 15 | 54 | Three controlled variants on six tasks, three paired seeds |
| Stage 16b combined sweep | 360 | Twelve non-anchor settings on two tasks, five arms, three paired seeds |

All 288 anchor trajectories contain 201 rows including initialization. All 360 non-anchor trajectories contain 129 rows. The 30 shared anchor prefixes in the sensitivity export matched the corresponding original counts and payloads and are represented only once. The training methods are identified by the arm keys in [metrics.py](../analysis/metrics.py). `warm_1col` denotes FHaN-Res, `fhan` denotes FHaN-Fix and `cg_zero` denotes the zero-column CG control.

`timing.json` contains raw synchronized NVIDIA L40S measurements from the Food-101 and CLINC150 anchor experiments, taken in separate sessions. The top-level `runs` array contains one entry per task and arm, each with `task`, `arm`, `seed` (101) and 13 `rounds`. Each round records its one-based `round`, a `warmup` flag (true only at R1–3), 10-element arrays `client_ns` and `dual_ns` (the latter zero except for FedNew), and scalar `server_ns`. All times are in nanoseconds.

## Source fingerprints

These SHA-256 digests identify the upstream result archives before projection. No archive downloads are needed to regenerate the figures or tables.

| Source | SHA-256 |
|---|---|
| Stage 12b | `e68f3b1b71227418db1734f405ab007fa68d9284011d09dcb71595b50a572c0e` |
| Stage 14 cross-device | `52c11d1ecf08e1065e7e29eb5411eba6eaeeaf3bcfff35e677fc6b9eda07705a` |
| Stage 15 | `bd3e4ec02a8d43f6949641be13708ad7d1adbe6b73c0f24a4582b01593f1a80b` |
| Stage 16b combined | `23d1213e6b8884c48fe6e9892c62fb0009a4512a65c87f9afdef3339e7f21bf6` |
