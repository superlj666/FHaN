# CIFAR-100 nonconvex boundary experiment

Section 5.4 reports a separate ten-round comparison on a bias-free
768 → 256 → 100 ReLU head over frozen ViT-B/16 features. It uses all 30
clients every round with Dirichlet concentration 1.0. The main experiments
use a different participation schedule and a linear head.

## Recompute the reported gap offline

Run from the repository root. This step needs only the Python standard library.

~~~sh
python mlp/reproduce.py --out outputs
~~~

[rounds.csv](rounds.csv) contains correct counts and evaluation sizes for
rounds 0–10 of all 8 validation runs and 9 final runs. The residual methods
also record CG event counts and Hessian-vector products. Blank entries mean
the measurement does not apply. The script checks the full matrix, reselects
FedAvg using the validation records and writes the per-seed results and
solver diagnostics to `outputs/mlp.json`.

| Method | R10 test accuracy, mean ± sample SD (%) |
| --- | ---: |
| FHaN-Res | 63.74 ± 0.17 |
| Zero-column CG | 62.92 ± 0.08 |
| FedAvg | 71.23 ± 0.49 |

FHaN-Res trails FedAvg by 7.49 percentage points, rounded to 7.5 in the paper.
Both residual methods recorded zero nonpositive, negative or nonfinite CG
events and zero fallbacks in these runs.

## Train from frozen features

Install NumPy and PyTorch. Follow the [feature instructions](../features/README.md)
for `c100-linear`. Provide `data/features/c100-linear/train.pt` and `test.pt`
as pairs of tensors `(X, y)` in the original order, with 50,000 and 10,000
rows respectively, width 768 and labels 0–99. Use a fresh output directory.

~~~sh
python mlp/train.py --features data/features --out outputs/mlp-runs --device cuda
python mlp/reproduce.py --records outputs/mlp-runs/rounds.csv --out outputs/mlp-runs
~~~

The training command runs the full selection and final evaluation, then
summarizes the results. The second command repeats only the summary.
Use `--device cpu` for a CPU run. Hardware, library versions and regenerated
features can affect numerical results.

1. Reserve 50 examples per class using a common holdout seed of 441. Each
   client receives 1,500 of the remaining examples. The code checks partition
   and initial parameter hashes against [protocol.json](protocol.json).
   A different serialized feature file triggers a warning since saving the
   same tensors again can change file bytes.
2. Evaluate FedAvg at learning rates 0.03 and 0.06 with one and two local
   epochs, batch size 10, on validation seeds 11 and 23. Select by mean R10
   validation accuracy. Ties favor the incumbent `g00`, then the smallest
   worst drop from peak accuracy, then the candidate ID. The original winner
   was `g01` (0.06, one epoch). Training writes and reads `selection.json`
   before opening the test feature file.
3. Independently initialize each method for paired seeds 101, 102 and 103.
   Both residual methods use one local epoch, batch size 500, damping 0.3,
   residual cap 0.25 and Armijo search starting at 0.1. FHaN-Res samples
   16 columns per layer block. Zero-column CG starts at zero. All three
   methods use regularization 0.02. The shared [training engine](../training/stage4_runtime/engine.py)
   writes a configuration, status and round log for each run.
