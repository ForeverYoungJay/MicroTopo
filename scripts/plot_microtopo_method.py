"""Draw the MicroTopo Self-Prompt workflow for the project README."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon


ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "figures/segmentation_comparison/assets/images/AG_NOISE453.png"
OUTPUT = ROOT / "figures/microtopo_method.png"
INK = "#17283B"
MUTED = "#40556A"
BLUE = "#0F4D92"
TEAL = "#11766A"
RED = "#AF363D"

GRAINS = (
    ([(0, 0), (0.40, 0), (0.46, 0.27), (0.26, 0.53), (0, 0.43)], "#6DA8D5"),
    ([(0.40, 0), (0.78, 0), (0.69, 0.30), (0.46, 0.27)], "#A995CF"),
    ([(0.78, 0), (1, 0), (1, 0.43), (0.69, 0.30)], "#E2BF76"),
    ([(0, 0.43), (0.26, 0.53), (0.36, 0.78), (0.25, 1), (0, 1)], "#E2BF76"),
    ([(0.46, 0.27), (0.69, 0.30), (0.76, 0.60), (0.61, 0.76), (0.36, 0.78), (0.26, 0.53)], "#72C7AE"),
    ([(0.69, 0.30), (1, 0.43), (1, 0.77), (0.76, 0.60)], "#6DA8D5"),
    ([(0.36, 0.78), (0.61, 0.76), (0.68, 1), (0.25, 1)], "#A995CF"),
    ([(0.76, 0.60), (1, 0.77), (1, 1), (0.68, 1), (0.61, 0.76)], "#D38D83"),
)
SPILL = [(0.45, 0.27), (0.70, 0.28), (0.65, 0.47), (0.38, 0.38)]


def thumbnail(ax, x, y, mode, micrograph):
    tile = ax.inset_axes([x + 0.18, y + 0.20, 1.02, 1.02], transform=ax.transData)
    tile.set(xlim=(0, 1), ylim=(1, 0), aspect="equal")
    tile.set_axis_off()
    tile.imshow(micrograph, extent=(0, 1, 1, 0), cmap="gray", interpolation="nearest")
    if mode == "image":
        return
    for index, (vertices, color) in enumerate(GRAINS):
        if index == 4 and mode != "refined":
            continue
        tile.add_patch(Polygon(vertices, facecolor=color, edgecolor="white", alpha=0.83, lw=0.8))
    if mode != "refined":
        tile.add_patch(Polygon(SPILL, facecolor="#A995CF", edgecolor="white", alpha=0.83, lw=0.8))
    if mode == "prompts":
        for point, sign, color in [((0.57, 0.62), "+", TEAL), ((0.57, 0.38), "−", RED)]:
            tile.add_patch(Circle(point, 0.090, facecolor=color, edgecolor="white", lw=1.1))
            tile.text(*point, sign, ha="center", va="center", color="white", weight="bold", fontsize=12)


def draw():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(11.7, 5.85), facecolor="white")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 11.7), ylim=(0, 5.85))
    ax.set_axis_off()
    micrograph = plt.imread(ASSET)

    def label(x, y, text, size=12, *, color=INK, weight="normal"):
        ax.text(x, y, text, fontsize=size, color=color, weight=weight, va="center", linespacing=1.38)

    def card(x, y, number, title, body, *, mode=None, highlight=False):
        fill = "#F0F7FA" if highlight else "#F5F7FA"
        edge = "#B2CDD9" if highlight else "#D9E2EA"
        ax.add_patch(FancyBboxPatch((x, y), 3.44, 1.73, boxstyle="round,pad=0,rounding_size=0.10",
                                    facecolor=fill, edgecolor=edge, linewidth=1.0))
        label(x + 0.18, y + 1.47, number, 11, color=BLUE, weight="bold")
        label(x + 0.53, y + 1.47, title, 15, weight="bold")
        if mode:
            thumbnail(ax, x, y, mode, micrograph)
        label(x + (1.36 if mode else 0.20), y + 0.72, body, 11.4, color=MUTED)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                    color=BLUE, linewidth=1.7, shrinkA=0, shrinkB=0))

    label(0.32, 5.47, "MicroTopo | Self-Prompt workflow", 26, weight="bold")
    label(0.34, 5.05, "One feedback round with a frozen SAM2 decoder", 14, color=MUTED)
    left, middle, right = 0.32, 4.13, 7.94
    top, bottom = 2.96, 0.73
    card(left, top, "01", "Micrograph", "Grayscale or RGB\nmicroscopy image", mode="image")
    card(middle, top, "02", "First-pass masks", "MatSAM-style prompts\nor automatic SAM2\nmask generation", mode="initial")
    card(right, top, "03", "Audit the masks",
         "Decoder boundary agreement\nMulti-scale agreement and logit stability\nTexture consistency and edge alignment")
    card(right, bottom, "04", "Propose points", "+  Missed or merged grain\n−  Foreground outlier", mode="prompts", highlight=True)
    card(middle, bottom, "05", "Re-prompt and filter",
         "Decode local proposals with frozen SAM2.\nApply evidence and geometry checks.\nKeep originals when repairs fail.", highlight=True)
    card(left, bottom, "06", "Refined instances",
         "Instance labels and\naudit trail for grain\ncounts and sizes", mode="refined")

    for x in (left, middle):
        arrow((x + 3.49, top + 0.87), (x + 3.76, top + 0.87))
        arrow((x + 3.76, bottom + 0.87), (x + 3.49, bottom + 0.87))
    arrow((right + 1.72, top - 0.06), (right + 1.72, bottom + 1.79))
    label(0.34, 0.35, "Synthetic Voronoi input. Mask overlays and point locations are schematic.", 11, color=MUTED)
    fig.savefig(OUTPUT, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    draw()
