"""Recreate the four empirical panels directly from round logs and scalar summaries."""
from itertools import product

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from metrics import ANCHOR, AXES, MAIN, PAIR, SEEDS, SNAPSHOTS, SWEEP, TASKS

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "font.size": 8, "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": .75,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9,
    "axes.titleweight": "bold", "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.major.width": .7, "ytick.major.width": .7, "xtick.direction": "out",
    "ytick.direction": "out", "axes.axisbelow": True, "grid.color": "#b5b5b5",
    "grid.linestyle": ":", "grid.linewidth": .4, "legend.frameon": False,
    "legend.columnspacing": .85, "legend.handletextpad": .45, "legend.borderaxespad": .15,
})

# Label, color and line pattern. Legends use the manuscript order.
STYLES = {
    "warm_1col": ("FHaN-Res (2D)", "#c73626", "-"),
    "fhan": ("FHaN-Fix (2D)", "#f57f20", "--"),
    "fedavg": ("FedAvg (2D)", "#2b8cbe", "-"),
    "fedprox": ("FedProx (2D)", "#66b5ff", ":"),
    "fedsophia": ("Fed-Sophia (2D)", "#0ba88b", "-."),
    "localnewton": ("LocalNewton (2D)", "#16639a", "--"),
    "fednew": ("FedNew (3D)", "#8338a0", "-"),
    "nysfed": ("Nys-Fed (3D)", "#bb80d4", "--"),
    "fonn": ("FONN (4D)", "#007a5d", "-."),
    "fedns": ("FedNS (5x-9x)", "#deab00", "-."),
    "fedpm": ("FedPM-FOOF", "#7f8c8d", ":"),
}
ABLATION_LINES = {
    "warm_1col": (r"FHaN-Res ($d=1$, default)", "#c73626", "-"),
    "warm_4col": (r"FHaN-Res ($d=4$)", "#f57f20", "--"),
    "warm_16col": (r"FHaN-Res ($d=16$)", "#079e86", ":"),
    "cg_zero": (r"CG only ($d=0$)", "#16639a", "-."),
    "warm_1col_noguard": (r"No safeguards ($d=1$)", "#8338a0", "--"),
    "fhan": ("FHaN-Fix (no CG)", "#7f8c8d", "-"),
}
RED = "#ac271c"
SLATE = "#5c6b7d"


def save(fig, out, name):
    fig.savefig(out / f"fig_tpami_{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def curves(runs, metrics, out, ablation=False):
    if ablation:
        tasks = ("c100-linear", "clinc-bert", "bank-bert")
        styles, horizon, bands = ABLATION_LINES, 128, ("warm_1col",)
        ylims = ((0, 84), (0, 76), (0, 66))
    else:
        tasks = tuple(TASKS)
        styles, horizon, bands = STYLES, 200, ("warm_1col", "fedavg")
        ylims = ((35, 85), (15, 67), (45, 88), (0, 86), (0, 78), (0, 73))
    fig, axes = plt.subplots(len(tasks) // 3, 3, figsize=(7.16, 2.58 if ablation else 3.85))
    fig.subplots_adjust(left=.068, right=.988, top=.72 if ablation else .84,
                        bottom=.18 if ablation else .112, wspace=.19 if ablation else .22, hspace=.35)
    for i, (ax, task) in enumerate(zip(axes.flat, tasks)):
        ax.grid(True)
        ax.set_xscale("log")
        prefix = f"({chr(97+i)}) " if ablation else ""
        ax.set_title(prefix + TASKS[task], pad=3)
        ax.set_ylim(*ylims[i])
        for arm, (label, color, ls) in styles.items():
            series = [runs[ANCHOR, task, arm, s][1:horizon+1] for s in SEEDS]
            mb = np.mean([[pt.payload / 1e6 for pt in rr] for rr in series], axis=0)
            acc = np.array([[pt.acc for pt in rr] for rr in series])
            center = acc.mean(axis=0)
            if arm in bands:
                sd = acc.std(axis=0, ddof=1)
                ax.fill_between(mb, center - sd, center + sd, color=color, alpha=.14, lw=0)
            ax.plot(mb, center, color=color, ls=ls, label=label,
                    lw=1.75 if arm == "warm_1col" else 1.2 if arm in ("fednew", "fedavg", "localnewton") else 1.05,
                    zorder=5 if arm == "warm_1col" else 2)
        ax.axhline(metrics[ANCHOR, task, "fedavg", 101]["target_pct"], color=SLATE,
                   ls="--", lw=.75, label="95% Target")
        if i % 3 == 0:
            ax.set_ylabel("Test Accuracy (%)", weight="bold" if ablation else "normal", labelpad=2)
        if ablation or i >= 3:
            ax.set_xlabel("Cumulative Payload (MB, log)" if ablation else "Cumulative Payload (MB, log scale)",
                          weight="bold" if ablation else "normal", labelpad=2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.52, .995), ncol=4 if ablation else 6,
               fontsize=7.5 if ablation else 7, handlelength=2.15 if ablation else 1.75)
    save(fig, out, "ablation" if ablation else "main_curves")


def robustness(sweep, out):
    lookup = {(x["setting"], x["task"], x["arm"]): x for x in sweep}
    titles = [r"(a) Heterogeneity ($\alpha$)", r"(b) Participation ($p$)", r"(c) Client Scale ($m$)"]
    ticks = [["0.05", "0.1*", "0.3", "0.5", "1.0"],
             ["5%", "10%*", "20%", "30%", "50%"], ["20", "50", "100*", "150", "200"]]
    labels = [r"FHaN-Res ($d=1$)", r"CG only ($d=0$)", "FedAvg", "LocalNewton", "FedNew (3D)"]
    colors = ["#c73626", "#16639a", SLATE, "#db890c", "#8338a0"]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.68), sharey="row")
    fig.subplots_adjust(left=.088, right=.988, bottom=.11, top=.84, wspace=.11, hspace=.21)
    for (i, task), (j, levels) in product(enumerate(PAIR), enumerate(AXES.values())):
        ax = axes[i, j]
        ax.grid(True, axis="y")
        ax.set_xticks(range(5), ticks[j])
        ax.set_ylim(0, 64 if i == 0 else 72)
        anchor = levels.index(ANCHOR)
        ax.axvspan(anchor - .31, anchor + .31, color="#ebedef", zorder=0)
        if i == 0:
            ax.set_title(titles[j], pad=4)
        if j == 0:
            ax.set_ylabel(TASKS[task].split(" / ")[0] + "\nEqual-Byte Acc. (%)", weight="bold")
        for k, arm in enumerate(SWEEP):
            rows = [lookup[z, task, arm] for z in levels]
            x = np.arange(5) + (k-2)*.045
            ax.errorbar(x, [r["B16_pct"] for r in rows], yerr=[r["B16_pct_sd"] for r in rows],
                        marker="os^Dv"[k], color=colors[k], ls=["-", "-.", ":", "--", "-"][k],
                        ms=4 if k == 0 else 3.5, lw=1.7 if k == 0 else 1.25, label=labels[k],
                        elinewidth=.75, capsize=2, markeredgewidth=.7, zorder=7-k)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5, loc="upper center",
               bbox_to_anchor=(.54, .99), fontsize=7.8)
    save(fig, out, "robustness")


# Offsets are in typographic points, not changes to observed scores or traffic.
PLACEMENT = {
    "warm_1col": [(-8, 7), (-8, 7), (-8, 7)],
    "fednew": [(6, 0), (6, 0), (0, 15)],
    "fedpm": [(-1, 14), (0, -13), (0, 15)],
    "fedavg": [(-6, -5), (-6, -8), (-6, -9)],
    "fedprox": [(-6, -2), (-6, -2), (-6, -4)],
    "localnewton": [(-6, -1), (-6, 0), (-6, 0)],
    "fhan": [(-6, 0)] * 3, "fedsophia": [(-6, 1)] * 3,
    "nysfed": [(6, 3), (6, 0), (6, -5)], "fonn": [(6, -1)] * 3, "fedns": [(-6, 0)] * 3,
}


def pareto_plot(points, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.85), sharey=True)
    fig.subplots_adjust(left=.068, right=.99, top=.827, bottom=.175, wspace=.08)
    titles = ["(a) Early Budget (R16)", "(b) Mid Horizon (R64)", "(c) Long Horizon (R128)"]
    for i, (ax, rnd) in enumerate(zip(axes, SNAPSHOTS)):
        panel = {p["arm"]: p for p in points if p["round"] == rnd}
        front = sorted((p["MB"], p["accuracy_pct"]) for p in panel.values() if p["frontier"])
        baseline = panel["warm_1col"]["MB"]
        ax.set_xscale("log")
        ax.grid(True)
        ax.set_ylim(20, 83)
        ax.set_xlim(baseline * .19, baseline * 15.5)
        ax.set_title(titles[i], pad=3)
        ax.set_xlabel(f"Traffic at R{rnd} (MB, log)", weight="bold", labelpad=2)
        if not i:
            ax.set_ylabel("6-Dataset Mean Accuracy (%)", weight="bold", labelpad=2)
        ax.annotate("Better", xy=(.06, .945), xytext=(.15, .87), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", lw=.85, color="#15843b"),
                    color="#15843b", fontsize=6.5, weight="bold")
        ax.axvline(baseline, color="#afc5d9", ls=":", lw=.7)
        ax.text(baseline*1.1, 21.5, "$2D$", color=SLATE, fontsize=6.3, rotation=90)
        ax.plot(*zip(*front), ls="--", lw=1.2, color=RED)
        for arm in reversed(MAIN):
            x, y = panel[arm]["MB"], panel[arm]["accuracy_pct"]
            label = STYLES[arm][0].split(" (")[0]
            marker, color, face, size = "o", "#185580", "#3b88b5", 6
            if arm == "warm_1col":
                marker, color, face, size = "*", "#8c221a", "#c73626", 13
                label += f"\n({y:.1f}%)"
            elif arm == "fhan":
                marker, color, face, size = "^", "#a34e0d", "#ee882b", 6.5
            elif arm in ("fednew", "nysfed"):
                marker, color, face = "s", "#502168", "white"
                if arm == "fednew":
                    label += f" (3D)\n({y:.1f}%)"
            elif arm in ("fedns", "fonn", "fedpm"):
                marker, color, face = "D", "#075f52", "#168b75"
                if arm == "fedpm":
                    label += f"\n({y:.1f}%, {x/baseline:.1f}×)"
            ax.plot(x, y, color=color, marker=marker, ms=size, mfc=face, mew=.9,
                    zorder=6 if arm == "warm_1col" else 4)
            dx, dy = PLACEMENT[arm][i]
            ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                        ha="center" if abs(dx) < 2 else "right" if dx < 0 else "left",
                        va="center", color=color, fontsize=6.3,
                        weight="bold" if arm in ("warm_1col", "fednew") else "normal")
    handles = [
        Line2D([], [], marker=m, ls="none", ms=ms, color=c, mfc=fill, label=name)
        for m, ms, c, fill, name in [
            ("*", 9, "#8c221a", RED, r"FHaN-Res (ours, $2D$ stateless)"),
            ("o", 5.5, "#185580", "#3b88b5", r"Other $2D$ stateless"),
            ("D", 5.5, "#075f52", "#168b75", r"$>2D$ stateless"),
            ("s", 5.5, "#502168", "white", r"$>2D$ stateful")]]
    handles.append(Line2D([], [], ls="--", lw=1.2, color=RED, label="Pareto frontier"))
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=7.5,
               handlelength=1.6, bbox_to_anchor=(.52, .994))
    save(fig, out, "pareto")
