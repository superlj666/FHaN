# FHaN: Leveraging Low-Rank Hessian Structures for Communication-Efficient Federated Learning

**Federated Hessian-column approximate Newton (FHaN)** uses second-order information with the same per-round communication as FedAvg. Each participating client downloads the model, computes a Newton step locally, and uploads a model-sized update. Clients can skip rounds without retaining optimizer state.

[FHaN-Fix](training/stage4_runtime/experiments/fixed/fednw_core.py) uses the local gradient to sample a fixed number of Hessian columns and construct an approximate Newton step. [FHaN-Res](training/stage4_runtime/experiments/fixed/tnnls_head_residual.py) refines that step with conjugate gradients only when the residual exceeds a tolerance.

[![FHaN exchanges a model and an update. The client samples Hessian columns and optionally refines the resulting step.](diagram/flow.png)](diagram/flow.pdf)

Across six image and text benchmarks with 10 of 100 clients participating per round, **one-column FHaN-Res used 125.9 MB** on average to reach the accuracy target, compared with 195.9 MB for FedNew and 453.7 MB for FedAvg. The target on each benchmark was 95% of FedAvg’s round-200 accuracy, sustained for three consecutive rounds.

## Code overview

The main experiments train linear classifiers on frozen features. All methods use the same client partitions and participation schedules.

| Directory | Role |
|---|---|
| [features/](features/README.md) | Extract image and text features with ViT, ResNet or BERT. |
| [training/](training/README.md) | Select hyperparameters, train FHaN and the baselines, and measure GPU time. |
| [records/](records/README.md) | Provide the paper’s round-by-round observations and timing measurements. |
| [analysis/](analysis/README.md) | Turn archived or new runs into equal-budget comparisons, ablations and sensitivity plots. |
| [mlp/](mlp/README.md) | Study how the method behaves with a nonlinear classifier on CIFAR-100. |
| [theory/](theory/README.md) | Test the convergence predictions on synthetic problems with known solutions. |

## Experiments

### Reproduce the tables and figures

With Python 3.11 or 3.12, run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python reproduce.py --out outputs
```

This uses the included records and reruns the synthetic experiments on CPU. No datasets or GPU are required. See [the results guide](analysis/README.md) for the output files, metric definitions and ablation time horizons.

### Train FHaN

Follow the [data preparation instructions](features/README.md) to extract features. For example, to train one-column FHaN-Res on Food-101 for 200 rounds with the paper’s selected hyperparameters, run

```bash
python -m pip install -r training/requirements.txt
python training/train.py run --features data/features --out work \
  --task food-res --setting anchor --arm warm_1col --seed 101
```

The [training guide](training/README.md) covers the full six-benchmark comparison, validation search and timing experiments.
