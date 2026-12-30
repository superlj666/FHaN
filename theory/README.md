# Controlled convergence experiments and Figure 6

Run from the repository root with NumPy and Matplotlib. The experiments
use CPU float64 arithmetic on three clients in 32 dimensions. They require
no external data, model weights or GPU.

~~~sh
python theory/test_instances.py
python theory/reproduce.py --out outputs
~~~

[instances.py](instances.py) computes the synthetic objectives, trajectories,
bounds and regressions. [reproduce.py](reproduce.py) saves all numerical
results to `outputs/theory.json` and renders the four panels as
`outputs/fig_stage5_theory.pdf` and `outputs/fig_stage5_theory.png`.
The plotting layout was reconstructed to match the paper. Fonts and marker
spacing can vary across Matplotlib versions.

| Panel | Check against Section 5.5 |
| --- | --- |
| (a) Quadratics | At condition numbers 10, 100 and 1,000, FedAvg takes 69, 691 and 6,908 rounds. Single-column FHaN-Fix takes 2, 1 and 1. |
| (b) Local order | FHaN-Fix 1.00, damped Newton 0.99, FHaN-Res 1.46 and 2.02, exact FedNewton 2.00. |
| (c) Basin | The sufficient radius is 1.0. The undamped axial transition occurs near 1.39. |
| (d) Drift | The bound is about 18.3 times the measured plateau. Decaying drift gives error near 1.71 × 10⁻¹² at round 60. |

Panel (b) displays trajectories starting at error 0.8. Its labels report
orders estimated from pooled log-error pairs across starts 0.50, 0.65, 0.80
and 1.00. The fit uses transitions with input error at most 0.1 and output
error at least 10⁻¹². The unit tests check analytic counts, residuals,
convergence classifications and drift bounds.
