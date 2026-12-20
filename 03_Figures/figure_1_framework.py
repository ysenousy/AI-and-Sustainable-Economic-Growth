"""Draw Figure 1 of the article: the conceptual framework. Schematic only; no data are read or plotted.

Run from the repository root:

    python 03_Figures/figure_1_framework.py

The script writes Figure_1.pdf and Figure_1.png to 03_Figures/ and copies the PDF to 01_Manuscript/. It needs only
matplotlib (3.11.2, the version pinned in 05_Replication_Package/requirements.txt) and uses the colours and type sizes
of the other figures. The replication package draws the same figure (framework_figure in
05_Replication_Package/src/paper_outputs/build.py); a change to one must be made in the other.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

INK, BLUE, GOLD, MUTED, LIGHT = "#173342", "#006d75", "#ae4a15", "#7f97a3", "#eef4f5"
LEFT, RIGHT = -0.6, 10.6


def channels(ax) -> None:
    ax.set(xlim=(0, 100), ylim=(0, 66))

    def box(x, y, w, h, text, face="white", edge=INK, size=8.0, style="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.4", fc=face, ec=edge, lw=.9,
                                    ls=style))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.4)

    def arrow(x0, x1, y):
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1, shrinkA=0, shrinkB=0, mutation_scale=9))

    ax.text(0, 65, "(a) Channels and observed outcomes", fontsize=9.5, weight="bold", va="top")
    for x, label in [(8, "Exposure"), (35, "Channels (not observed)"), (67.5, "Outcomes (observed)"),
                     (92, "Joint criterion")]:
        ax.text(x, 53.5, label, ha="center", fontsize=8, color=MUTED, style="italic")
    box(1, 4, 14, 46, "AI diffusion\n\nchange in the\nshare of\nenterprises\nusing AI", face=LIGHT, size=8.3)
    rows = [(44, "task productivity\nprices and product demand", "Real output (GVA)  $g$"),
            (27, "displacement, new tasks\nworking time", "Labour input (hours)  $h$"),
            (10, "scale, technique, composition\nrelocation to other producers", "Direct GHG emissions  $e$")]
    for y, channel, outcome in rows:
        box(20.5, y - 6, 29, 12, channel, edge=MUTED, size=7.5, style="--")
        box(55, y - 6, 25, 12, outcome, edge=BLUE)
        arrow(15.6, 19.9, y)
        arrow(50.1, 54.4, y)
        arrow(80.6, 84.9, y)
    box(85.5, 4, 14.1, 46, "Productivity\n$p = g - h > 0$\n\nLabour input\n$h \\geq -\\delta$\n\n"
        "Direct emissions\n$e = g + i < 0$", face=LIGHT, size=7.4)


def axis_line(ax) -> None:
    ax.annotate("", xy=(10.5, 0), xytext=(-0.5, 0),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, shrinkA=0, shrinkB=0, mutation_scale=10))
    ax.text(10.5, -.62, "output growth $g$", ha="right", va="top", fontsize=8, linespacing=1.2)


def endpoint(ax, x, label, closed) -> None:
    ax.plot([x], [0], "o", ms=7, color=BLUE, mfc=BLUE if closed else "white", mec=BLUE, mew=1.5, zorder=4)
    ax.text(x, -.62, label, ha="center", va="top", fontsize=9.5)


def note(ax, x, text, color) -> None:
    ax.text(x, .62, text, ha="center", va="bottom", fontsize=8, color=color, linespacing=1.3)


def nonempty(ax) -> None:
    lo, hi = 3.4, 7.0
    ax.set(xlim=(LEFT, RIGHT), ylim=(-2.0, 3.6))
    ax.text(LEFT, 3.55, "(b) Non-empty compatible range:  $p + i < \\delta$", fontsize=9.5, weight="bold", va="top")
    ax.add_patch(plt.Rectangle((lo, -.3), hi - lo, .6, color=BLUE, alpha=.18, lw=0))
    axis_line(ax)
    endpoint(ax, lo, "$p - \\delta$", True)
    endpoint(ax, hi, "$-i$", False)
    note(ax, lo / 2 - .3, "labour condition fails\n$h < -\\delta$", GOLD)
    note(ax, (lo + hi) / 2, "both conditions hold\n$p - \\delta \\leq g < -i$", BLUE)
    note(ax, (hi + 10.5) / 2, "emissions condition fails\n$e \\geq 0$", GOLD)


def empty(ax) -> None:
    hi, lo = 3.4, 7.0
    ax.set(xlim=(LEFT, RIGHT), ylim=(-2.0, 3.6))
    ax.text(LEFT, 3.55, "(c) Empty compatible range:  $p + i \\geq \\delta$", fontsize=9.5, weight="bold", va="top")
    ax.add_patch(plt.Rectangle((hi, -.3), lo - hi, .6, facecolor="white", edgecolor=GOLD, hatch="////", lw=0, alpha=.55))
    axis_line(ax)
    endpoint(ax, hi, "$-i$", False)
    endpoint(ax, lo, "$p - \\delta$", True)
    note(ax, hi / 2 - .3, "labour condition fails\n$h < -\\delta$", GOLD)
    note(ax, (lo + hi) / 2, "both conditions fail\n$-i \\leq g < p - \\delta$", GOLD)
    note(ax, (lo + 10.5) / 2, "emissions condition fails\n$e \\geq 0$", GOLD)


def main(root: Path) -> None:
    mpl.rcParams.update({"font.size": 9, "text.color": INK, "pdf.fonttype": 42, "hatch.linewidth": .6})
    fig, axes = plt.subplots(3, 1, figsize=(7.8, 6.6), gridspec_kw={"height_ratios": [1.95, 1, 1], "hspace": .1})
    for ax, draw in zip(axes, (channels, nonempty, empty)):
        ax.set_axis_off()
        draw(ax)
    target = root / "03_Figures"
    for ext, meta in (("pdf", {"CreationDate": None, "ModDate": None}), ("png", {})):
        fig.savefig(target / f"Figure_1.{ext}", format=ext, metadata=meta, dpi=360, bbox_inches="tight", pad_inches=.09)
    shutil.copyfile(target / "Figure_1.pdf", root / "01_Manuscript" / "Figure_1.pdf")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
