# Cross-device training

Run commands from the repository root. Python 3.11–3.12, NumPy and PyTorch are sufficient for training on existing feature tensors. The reference runs used PyTorch 2.7.1 and NVIDIA L40S GPUs. Use one process per GPU. A CPU works for integration tests and small probes. Avoid Python's `-O` flag because the runtime checks paired inputs and work counts with assertions.

## Inputs and audit

```sh
python -m pip install -r training/requirements.txt
python training/train.py check
python training/test_training.py
```

[config/](config/) contains one JSON file per task and a corresponding compressed JSON bundle. The readable files specify the exact 16 candidates, validation correct counts, reviewed candidates, selected configuration, evaluation sizes and hashes. The bundles contain row indices for every paired split and ordered client IDs for 200 rounds. These are indices into the [documented feature order](../features/README.md). No input examples or embeddings are bundled.

`check` reads all six protocols, validates the 78 selections and recalculates partition, participation and initial-weight hashes. The expected total is 648 test jobs. The CPU tests exercise all 16 anchor arms, the pooled and held-out data paths, non-anchor participation, both timing kernels' step rules and a complete synthetic 24-run selection followed by R200 training.

Use `data/features/<task>/{train.pt,val.pt,test.pt,receipt.json}` as specified in the [feature guide](../features/README.md). CIFAR-100 and Food-101 take validation rows from the training cache. BANKING77 and Office-Home concatenate the train and validation caches in that order before applying the paired indices. CLINC150 and LEDGAR use official validation splits. The trainer checks file hashes against the local receipt and checks the pooled training label order. A difference from historical feature file bytes raises a warning. Add `--strict` to reject it.

## One task or a single trajectory

```sh
python training/train.py smoke --features data/features --task ledgar-bert --device cpu
python training/train.py run --features data/features --out work \
  --task food-res --setting anchor --arm warm_1col --seed 101
python training/train.py run --features data/features --out work \
  --task clinc-bert --setting p_5 --arm fednew --seed 102
```

The smoke test runs two validation rounds in `work/smoke/`. A regular run defaults to CUDA and reads the provided selections. Use `--device cuda:1` to choose a different GPU. Unspecified filters include every matching job. Use a separate output root for a different protocol or a new run of the same job. Existing trajectory directories are protected against overwrites. The commands below use fresh paths.

## Full replay with reference settings

Build all feature splits as described in the [feature guide](../features/README.md). The following commands perform the full training workload. Run timing separately on an idle GPU.

```sh
python training/train.py run --features data/features --out work/replay
python training/train.py timing --features data/features --out work/replay
python mlp/train.py --features data/features --out work/replay/mlp
python reproduce.py --out outputs/replay --runs work/replay/runs \
  --timing work/replay/timing_raw.json --mlp-records work/replay/mlp/rounds.csv
```

Each run writes `config.json`, `rounds.csv` and `status.json` under `runs/<setting>/<task>-<arm>-s<seed>/`. The first row records the shared initialization. The [analysis scripts](../analysis/README.md) require all 648 trajectories. They use the reference timing and MLP observations unless explicitly overridden. For a partial run, inspect its round log directly.

## Repeat the validation search

Start with `build_features train-val` from the feature guide. Use the same environment and shell for the later test extraction.

```sh
python training/train.py tune --features data/features --out work/search
# Once selection has completed for all tasks
build_features test
python training/train.py run --features data/features --out work/search --locks work/search/locks
python training/train.py timing --features data/features --out work/search --locks work/search/locks
python analysis/reproduce.py --runs work/search/runs --timing work/search/timing_raw.json --out outputs/search
```

For each of 6 tasks and 13 independently tuned arms, evaluate 16 candidates on seed 101 through R50. Review the top four on seeds 102 and 103. Rank by the sum of R50 validation correct counts over the three seeds, breaking ties by candidate ID. Numerical failures are ineligible. This takes 1,248 screening and 624 review runs. The script writes and reads back one lock per task and arm. The validation path never loads test tensors. Passing `--locks` requires the corresponding files and matching validation feature receipts. Final runs initialize independently. A partial search can use matching `--task` and `--arm` filters on both commands.

## What runs

- **Main setting** uses 100 clients, Dirichlet concentration 0.1, 10 active clients per round, seeds 101–103 and 200 rounds. The linear head is bias-free with ridge 0.005. Each second-order client takes one full-batch step. FedAvg and FedProx use minibatches of up to 10 and their selected local epoch counts.
- **Main comparison** includes `warm_1col` (FHaN-Res), `fhan` (FHaN-Fix), `fedavg`, `fedprox`, `fedsophia`, `localnewton`, `fednew`, `nysfed`, `fonn`, `fedns` and `fedpm` (FedPM-FOOF).
- **Ablations** reuse both FHaN arms and include separately tuned `warm_16col` and `cg_zero`. Three more arms inherit the one-column lock. `warm_4col` changes only column count. `warm_1col_uniform` changes only the sampler. `warm_1col_noguard` disables the safeguard bundle by setting damping, decay, warm-up and proximal anchoring to zero and using a constant step rule. See `VARIANTS` in [train.py](train.py). The union contains 16 arms × 6 tasks × 3 seeds = 288 trajectories.
- **Sensitivity** uses Food-101 and CLINC150 with the one-column method, zero-column CG, FedAvg, LocalNewton and FedNew. The other axes stay at the main setting. Each axis has five levels including the shared anchor. The 12 non-anchor settings × 2 tasks × 5 arms × 3 seeds contribute 360 R128 trajectories. Each method keeps its anchor lock, adapting the local batch to the new client size.
- **Timing** measures the same five arms at the anchor for seed 101. Three warm-up rounds precede ten measured rounds. CUDA synchronizes before and after each local update, server computation and FedNew dual update. Evaluation is excluded. See [benchmark.py](benchmark.py) and the [latency model](../analysis/README.md).

| Axis | Non-anchor `--setting` values |
|---|---|
| Concentration | `alpha_0.05`, `alpha_0.3`, `alpha_0.5`, `alpha_1.0` |
| Participation | `p_5`, `p_20`, `p_30`, `p_50` |
| Clients | `m_20`, `m_50`, `m_150`, `m_200` |

[optimizers.py](optimizers.py) handles client selection, Newton solves and communication checks. [participation.py](participation.py) preserves global client IDs for state and shuffling. The shared [runtime](stage4_runtime/engine.py) contains the original numerical kernels, including the [residual solver](stage4_runtime/experiments/fixed/tnnls_head_residual.py), [sampled-column update](stage4_runtime/experiments/fixed/fednw_core.py) and [MLP operators](stage4_runtime/experiments/cross_modal/mlp_operators.py). The historical stage names identify the shared implementation.
