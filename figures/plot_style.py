"""Common Pyplot settings. All page sizes and text sizes are in PDF points."""
from pathlib import Path

import matplotlib as mpl
mpl.use("pdf")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE = "#115f9e"
ORANGE = "#c85415"
GREEN = "#007365"
INK = "#141c24"
GRAY = "#535e69"
GRID = "#dae1e7"
DASH = (0, (4, 2.2))

# Use LaTeX's default Computer Modern family, as in the REVTeX manuscript.
# Avoid graphical backends so a display and dvipng are unnecessary.
plt.style.use("default")
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["serif"],
    "font.sans-serif": ["sans-serif"],
    "font.monospace": ["Courier"],
    "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
    "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK,
    "axes.labelsize": 9, "axes.labelpad": 1.8, "axes.edgecolor": INK,
    "axes.linewidth": .56, "axes.axisbelow": True, "axes.unicode_minus": False,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.width": .52, "ytick.major.width": .52,
    "xtick.minor.width": .38, "ytick.minor.width": .38,
    "xtick.major.size": 2.7, "ytick.major.size": 2.7,
    "xtick.minor.size": 1.4, "ytick.minor.size": 1.4,
    "xtick.major.pad": 2.7, "ytick.major.pad": 2.7,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.15, "legend.frameon": False,
    "legend.fontsize": 8.2, "legend.handlelength": 1.65,
    "legend.handletextpad": .45, "legend.labelspacing": .25,
    "legend.borderaxespad": .35, "legend.borderpad": .1,
    "savefig.transparent": False, "savefig.facecolor": "white",
    "pdf.use14corefonts": False,
})


def page(width, height):
    return plt.figure(figsize=(width / 72, height / 72))


def axes(fig, left, bottom, width, height):
    w, h = fig.get_size_inches() * 72
    return fig.add_axes((left / w, bottom / h, width / w, height / h))


def panel(ax, letter, title, size=9, offset=3.3):
    """Left-aligned caption, with a consistent bold panel letter."""
    ax.set_title(r"\textbf{(" + letter + r")}\enspace " + title,
                 loc="left", pad=offset, color=INK, fontsize=size)


def grid(ax):
    ax.grid(axis="y", color=GRID, linewidth=.36)


def save(fig, name, title):
    path = HERE / "figures" / (name + ".pdf")
    fig.savefig(path, format="pdf", metadata={"Title": title, "Author": "Yijian Zou",
                "CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"Wrote {path.name}", flush=True)
