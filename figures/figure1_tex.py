"""Figure 1. Free-field variance and the excess energy of two D=1 cTNS."""
import numpy as np
from matplotlib.ticker import LogLocator
from plot_style import BLUE, ORANGE, GRAY, DASH, axes, page, panel, save

from pathlib import Path
import csv
with (Path(__file__).resolve().parent/"data/figure1.csv").open() as f:
    rows = list(csv.DictReader(f))
data = {k:np.array([float(x[k]) for x in rows]) for k in rows[0]}


def make_figure():
    fig = page(246, 102)
    a = axes(fig, 28, 22, 86, 66)
    b = axes(fig, 153, 22, 89.5, 66)
    for ax, letter, title in [(a, "a", "Mode variance"), (b, "b", "Excess energy")]:
        panel(ax, letter, title, size=8.6, offset=3.4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\sqrt{q_i}/\Lambda$", labelpad=.4, fontsize=8.4)
        ax.tick_params(labelsize=7.6, pad=2, length=2.25)
        ax.minorticks_off()
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))

    x = data["k_a"]
    a.set(xlim=(x[0], x[-1]), ylim=(.064, 11))
    a.set_xticks([.1, 1, 10], [r"$0.1$", r"$1$", r"$10$"])
    a.set_yticks([.1, 1, 10], [r"$0.1$", r"$1$", r"$10$"])
    a.set_ylabel(r"$2\Lambda\,\mathrm{Var}(\phi_i)$", labelpad=1.8, fontsize=8.3)
    a.axhspan(.064, 1, facecolor="#f1f4f7", zorder=0)
    a.axhline(1, color=GRAY, linewidth=.78, ls=(0, (2.5, 2.2)))
    a.plot(x, data["regulated"], color=BLUE, lw=1.28)
    a.plot(x, data["unregulated"], color=ORANGE, lw=1.13, ls=DASH)
    a.text(.102, .75, "Bound", va="top", color=GRAY, fontsize=7.1)
    a.text(10.7, 3.25, "Regulated", ha="right", va="bottom", color=BLUE, fontsize=7.4)
    a.text(.105, .115, "Unregulated", va="bottom", color=ORANGE, fontsize=7.4)

    x = data["k_b"]
    b.set(xlim=(x[0], x[-1]), ylim=(4.5e-13, 1.95e-2))
    b.set_xticks([1, 10, 100], [r"$1$", r"$10$", r"$100$"])
    b.set_yticks([1e-12, 1e-9, 1e-6, 1e-3],
                 [r"$10^{-12}$", r"$10^{-9}$", r"$10^{-6}$", r"$10^{-3}$"])
    b.plot(x, data["half"], color=ORANGE, lw=1.12, ls=DASH)
    b.plot(x, data["matched"], color=BLUE, lw=1.28)
    b.text(114, 6.0e-4, r"$w=\tfrac{1}{4}\Lambda(\Lambda^2-\mu^2)$",
           ha="right", va="top", color=ORANGE, fontsize=7.45)
    b.text(.91, 1.25e-11, r"$w=\tfrac{1}{2}\Lambda(\Lambda^2-\mu^2)$",
           ha="left", va="center", color=BLUE, fontsize=7.45)
    save(fig, "figure1", "Free vacuum fluctuations and excess energy")


if __name__ == "__main__":
    make_figure()
