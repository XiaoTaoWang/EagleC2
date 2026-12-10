"""Shared Matplotlib layout for Figure 6."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


MM_PER_INCH = 25.4


def set_figure_style():
    plt.rcParams.update({
        "text.usetex": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.linewidth": 0.5,
        "legend.fontsize": 6.5,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": None,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def axes_mm(fig, left, bottom, width, height, **kwargs):
    fig_width, fig_height = fig.get_size_inches() * MM_PER_INCH
    return fig.add_axes([left / fig_width, bottom / fig_height,
                         width / fig_width, height / fig_height], **kwargs)


def draw_umap(cells, category, palette, letter, alpha=0.9):
    xy = cells[["umap_1", "umap_2"]].to_numpy(dtype=np.float32)
    order = np.random.default_rng(0).permutation(len(xy))
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    radius = float(np.ptp(xy, axis=0).max() * 0.55)

    fig = plt.figure(figsize=(50 / MM_PER_INCH, 68 / MM_PER_INCH))
    ax = axes_mm(fig, 7, 17, 41, 41)
    ax.scatter(
        xy[order, 0], xy[order, 1], s=0.65,
        c=cells[category].map(palette).to_numpy()[order], alpha=alpha, linewidths=0,
    )
    ax.set(
        xlim=(center[0] - radius, center[0] + radius),
        ylim=(center[1] - radius, center[1] + radius),
        xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2", aspect="equal",
    )
    ax.xaxis.labelpad = ax.yaxis.labelpad = 3
    ax.xaxis.label.set_fontsize(6.5)
    ax.yaxis.label.set_fontsize(6.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.75)
    fig.text(1 / 50, 63 / 68, letter, fontsize=10, weight="bold", va="center")
    return fig, ax


def draw_composition(counts, sample_names, cluster_colors):
    fig = plt.figure(figsize=(32 / MM_PER_INCH, 68 / MM_PER_INCH))
    fig.text(1 / 32, 63 / 68, "d", fontsize=10, weight="bold", va="center")
    fig.text(17 / 32, 63 / 68, "Composition", fontsize=5.5, ha="center", va="center")

    positions = [(36, 57.4), (11.5, 32.9)]
    for (sample, name), (bottom, title_y) in zip(sample_names.items(), positions):
        ax = axes_mm(fig, 6, bottom, 18, 18)
        sample_counts = counts[sample]
        total = sample_counts.sum()
        fig.text(15 / 32, title_y / 68, name, ha="center", fontsize=6.5)
        fig.text(15 / 32, (title_y - 2.9) / 68, f"n={total}", ha="center", fontsize=5.5)
        wedges, _ = ax.pie(
            sample_counts, colors=[cluster_colors[cluster] for cluster in counts.index],
            startangle=90, counterclock=False,
            wedgeprops={"linewidth": 0.3, "edgecolor": "white"},
        )
        ax.set(xlim=(-1.04, 1.04), ylim=(-1.04, 1.04), aspect="equal")

        for percentage, wedge in zip(100 * sample_counts / total, wedges):
            angle = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
            x, y = np.cos(angle), np.sin(angle)
            if percentage >= 10:
                ax.text(0.55 * x, 0.55 * y, f"{percentage:.1f}%",
                        ha="center", va="center", fontsize=5.5, color="black")
            elif percentage >= 2:
                ax.annotate(
                    f"{percentage:.1f}%", xy=(0.95 * x, 0.95 * y), xytext=(0.98, 0.85),
                    ha="center", va="center", fontsize=5.5, color="black", annotation_clip=False,
                    arrowprops={
                        "arrowstyle": "-", "color": "#444444", "linewidth": 0.4,
                        "shrinkA": 1, "shrinkB": 0, "connectionstyle": "angle3,angleA=0,angleB=90",
                    },
                )
    handles = [Patch(facecolor=cluster_colors[cluster], label=cluster) for cluster in counts.index]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(15 / 32, 1.8 / 68),
        ncol=3, frameon=False, handlelength=0.8, handletextpad=0.25,
        columnspacing=0.65, labelspacing=0.25, borderaxespad=0, fontsize=5.5,
    )
    return fig
