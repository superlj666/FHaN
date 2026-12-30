"""Recompute all four controlled experiments and render Figure 6."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

from instances import compute, FLOOR, PLOT_INITIAL_ERROR


RED = "#C43828"
GREY = "#7F8C8D"
SLATE = "#5D6D7E"
BLUE = "#1F618D"
GREEN = "#0E9177"
NAVY = "#2C3E50"
PURPLE = "#80388F"
ORANGE = "#E88A00"


def quadratic(ax, data):
    cases = data["cases"]
    x = [case["kappa"] for case in cases]
    avg = [case["fedavg"]["rounds_to_target"] for case in cases]
    bound = [case["fedavg_theorem_round_lower_bound"] for case in cases]
    fixed = [case["fhan"]["rounds_to_target"] for case in cases]
    ax.loglog(x, avg, "^-", color=SLATE, ms=5.5, label="FedAvg (optimal step)")
    ax.plot(x, bound, "x", color=ORANGE, ms=5.5, mew=1.4, label="FedAvg lower bound")
    ax.plot(x, fixed, "o-", color=RED, ms=5, lw=1.8, label=r"FHaN-Fix ($d=1$)")
    ax.set_xticks(x, [str(k) for k in x])
    ax.set(ylim=(.55, 2.2e4), xlabel=r"Condition number $\kappa$",
           ylabel=r"Rounds to $10^{-6}$ error")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    slope = data["fedavg_round_scaling"]["slope"]
    ax.annotate(f"Slope {slope:.2f}", xy=(x[1], avg[1]), xytext=(28, 125),
                arrowprops={"arrowstyle": "-", "color": GREY, "lw": .8}, color=NAVY)
    ax.legend(loc="upper left")


def local_orders(ax, data):
    styles = {
        "fixed": (GREY, "s-", "FHaN-Fix ("),
        "damped_fednewton": (PURPLE, "^--", r"Damped ($\delta=0.25$, "),
        "residual_half": (BLUE, "D-.", r"FHaN-Res ($a=0.5$, "),
        "residual_one": (RED, "o-", r"FHaN-Res ($a=1$, "),
        "fednewton": (GREEN, "v:", "FedNewton ("),
    }
    for key, (color, fmt, label) in styles.items():
        method = data["methods"][key]
        trial = next(t for t in method["trials"] if t["initial_error"] == PLOT_INITIAL_ERROR)
        rows = [r for r in trial["rounds"] if r["error"] >= FLOOR]
        slope = method["pooled_fit"]["slope"]
        ax.plot([r["round"] for r in rows], [math.log10(r["error"]) for r in rows],
                fmt, color=color, ms=3.2 if key == "fixed" else 4,
                markevery=4 if key == "fixed" else 1, label=f"{label}{slope:.2f})")
    ax.set_xscale("symlog", linthresh=2, base=10)
    ticks = [0, 2, 4, 8, 16, 32, 64]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set(ylim=(-12.6, .6), xlabel="Communication round",
           ylabel=r"$\log_{10}\|w^t-w_*\|_2$")
    ax.legend(loc="lower left", fontsize=6.7, labelspacing=.15, handlelength=1.6)


def basin(ax, data):
    scan = data["scan"]
    radius, threshold = data["sufficient_theorem_radius"], data["axial_threshold"]
    ax.set_xscale("log")
    ax.axvspan(.025, radius, color=SLATE, alpha=.12, linewidth=0)
    ax.axvline(threshold, color=SLATE, ls=":", lw=1.3)
    ax.text(threshold * 1.12, 23.5, f"{threshold:.2f}", color=NAVY)
    for key, color, fmt, label in [
        ("unit", NAVY, "o-", "Unit Newton (conv.)"),
        ("unit", RED, "x", "Unit Newton (div.)"),
        ("damped", BLUE, "s-", "Damped Newton"),
        ("armijo", GREEN, "^-.", "Armijo Newton"),
    ]:
        status = "diverged" if fmt == "x" else "converged"
        points = [r for r in scan if r[key]["status"] == status]
        ax.plot([r["initial_error"] for r in points],
                [36 if fmt == "x" else r[key]["rounds_to_target"] for r in points],
                fmt, color=color, ms=4 if fmt == "x" else 3.3, lw=1.2, label=label)
    ax.set_yticks([5, 15, 25, 36], ["5", "15", "25", "Div."])
    ax.set(xlim=(.018, 45), ylim=(0, 41), xlabel=r"Initial distance $\|w^0-w_*\|_2$",
           ylabel=r"Rounds to $10^{-10}$ error")
    ax.legend(loc="center left", bbox_to_anchor=(.0, .56), labelspacing=.1)


def drift(ax, data):
    for key, color, fmt, label, stride in [
        ("zero", NAVY, "o-", "Zero drift", 2),
        ("constant", RED, "s-", "Constant drift", 7),
        ("decaying", BLUE, "^--", "Decaying drift", 7),
    ]:
        rows = data["rounds"][key]
        ax.semilogy([r["round"] for r in rows], [r["error_reference"] for r in rows],
                    fmt, color=color, ms=3.5, markevery=stride, label=label)
    ax.axhline(data["uniform_constants"]["B"], color=ORANGE, ls=":", label="Thm. 1 upper bound")
    ax.set(xlim=(0, 62), ylim=(1e-13, .45), xlabel="Communication round",
           ylabel=r"Error $\|w^t-w_*\|_*$")
    ax.set_yticks([10.**i for i in range(-13, 0, 2)])
    ax.legend(loc="center right", bbox_to_anchor=(.99, .44), labelspacing=.18)


def plot(data, out):
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlepad": 5,
        "axes.labelsize": 8.2, "axes.labelweight": "bold", "axes.labelpad": 4,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "grid.linestyle": ":", "grid.linewidth": .45,
        "lines.linewidth": 1.5, "lines.markersize": 4, "legend.fontsize": 7,
        "legend.edgecolor": "none", "legend.framealpha": .92, "legend.handlelength": 1.8,
        "legend.handletextpad": .6, "pdf.fonttype": 42,
    })
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.16, 4.25))
    fig.subplots_adjust(left=.088, right=.984, bottom=.106, top=.935, wspace=.22, hspace=.36)
    a.set_title("(a) Quadratic condition-number scaling")
    b.set_title("(b) Empirical local convergence orders")
    c.set_title("(c) Initialization radius and globalization")
    d.set_title("(d) Non-cancelling client drift")
    quadratic(a, data["quadratic_scaling"])
    local_orders(b, data["smooth_orders"])
    basin(c, data["basin_scan"])
    drift(d, data["drift_platform"])
    for extension in ("pdf", "png"):
        fig.savefig(out / f"fig_stage5_theory.{extension}", dpi=300)
    plt.close(fig)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    data = compute()
    data["figure_protocol"] = {
        "rate_panel_initial_error": PLOT_INITIAL_ERROR,
        "rate_legend_coefficients": "Pooled slopes over four starts",
        "display_precision_limits": "Rate trajectories stop before errors below 1e-12. "
                                    "Drift axes display errors at or above 1e-13.",
    }
    (out / "theory.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    plot(data, out)
    cases = data["quadratic_scaling"]["cases"]
    for key in ("fedavg", "fhan"):
        print(key, "rounds", [c[key]["rounds_to_target"] for c in cases])
    for name, method in data["smooth_orders"]["methods"].items():
        print(name, "order", round(method["pooled_fit"]["slope"], 2))
    print("Axial threshold", round(data["basin_scan"]["axial_threshold"], 2))
    values = data["drift_platform"]
    print("Bound / plateau", values["uniform_constants"]["B"] / values["measured_constant_platform_reference"])
    print("Decaying drift final error", values["rounds"]["decaying"][-1]["error_reference"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    main(parser.parse_args().out)
