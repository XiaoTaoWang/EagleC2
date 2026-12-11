"""Extract and plot the three ecDNA contact-map windows in Panel e."""

import gzip
import json
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle

from .plotting import MM_PER_INCH, axes_mm


RESOLUTION = 25_000
REGIONS = {
    "EGFR": ("chr7", 54_000_000, 57_000_000),
    "MYC": ("chr8", 126_000_000, 131_000_000),
    "MDM2": ("chr12", 68_000_000, 71_000_000),
}
COLOR_LIMITS = (0.004, 0.85)


def gene_models_in_windows(gtf_path, cancer_genes_path):
    """Select one transcript per gene by MANE, canonical tag, then exon length."""
    cancer_genes = pd.read_csv(
        cancer_genes_path, sep="\t", header=None, names=["gene", "chrom", "start", "end"],
    )
    names_by_chrom = defaultdict(set)
    for target, (chrom, start, end) in REGIONS.items():
        overlaps = ((cancer_genes["chrom"] == chrom)
                    & (cancer_genes["start"] < end) & (cancer_genes["end"] > start))
        names_by_chrom[chrom].update(cancer_genes.loc[overlaps, "gene"])
        names_by_chrom[chrom].add(target)

    transcripts, exons = [], defaultdict(list)
    with gzip.open(gtf_path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            chrom, _, feature, start, end, _, strand, _, attributes = line.rstrip().split("\t")
            if chrom not in names_by_chrom or feature not in ("transcript", "exon"):
                continue
            symbol = re.search(r'gene_name "([^"]+)"', attributes)
            if symbol is None or symbol.group(1) not in names_by_chrom[chrom]:
                continue
            attrs = dict(re.findall(r'(\w+) "([^"]+)"', attributes))
            transcript = attrs["transcript_id"]
            interval = (int(start) - 1, int(end))  # GTF to 0-based, half-open coordinates
            if feature == "exon":
                exons[transcript].append(interval)
                continue
            priority = 2
            if 'tag "MANE_Select"' in attributes:
                priority = 0
            elif 'tag "Ensembl_canonical"' in attributes:
                priority = 1
            transcripts.append({
                "gene": attrs["gene_name"], "gene_id": attrs["gene_id"], "chrom": chrom,
                "start": interval[0], "end": interval[1], "strand": strand,
                "transcript": transcript, "priority": priority,
            })

    if not transcripts:
        raise ValueError("No matching transcripts in the GENCODE annotation")
    models = pd.DataFrame(transcripts)
    models["exon_bp"] = [sum(end - start for start, end in exons[tx]) for tx in models["transcript"]]
    models = models.loc[models["exon_bp"] > 0].sort_values(
        ["priority", "exon_bp", "transcript"], ascending=[True, False, True],
    )
    models = models.drop_duplicates(["chrom", "gene"]).copy()
    models["exons"] = [json.dumps(sorted(exons[tx])) for tx in models["transcript"]]

    tracks = []
    for target, (chrom, start, end) in REGIONS.items():
        selected = models.loc[models["chrom"] == chrom].copy()
        selected["is_target"] = selected["gene"] == target
        target_model = selected.loc[selected["is_target"]]
        if not ((target_model["start"] < end) & (target_model["end"] > start)).any():
            raise ValueError(f"No transcript for {target} overlaps its plotting window")
        selected.insert(0, "locus", target)
        tracks.append(selected.sort_values(["is_target", "start"]))
    return pd.concat(tracks, ignore_index=True).drop(columns=["priority", "exon_bp", "is_target"])


def fetch_windows(raw_dir, cancer_genes_path, clusters):
    """Read three unbalanced count windows from each existing 25 kb Cooler."""
    import cooler

    counts = {}
    for cluster in clusters:
        path = raw_dir / f"cluster_{cluster}.sorted.pairs.gz.mcool"
        contact_map = cooler.Cooler(f"{path}::resolutions/{RESOLUTION}")
        for gene, region in REGIONS.items():
            counts[f"{gene}_{cluster}"] = contact_map.matrix(balance=False).fetch(region)
    genes = gene_models_in_windows(raw_dir / "gencode.v49.annotation.gtf.gz", cancer_genes_path)
    return counts, genes


def contacts_per_cell(counts, cells_per_cluster):
    """Remove the main diagonal and divide the off-diagonal counts by cluster size."""
    matrices = {}
    for gene, (_, start, end) in REGIONS.items():
        bins = (end - start) // RESOLUTION
        for cluster, n_cells in cells_per_cluster.items():
            key = f"{gene}_{cluster}"
            matrix = counts[key]
            if matrix.shape != (bins, bins):
                raise ValueError(f"Unexpected bin count in {key}: {matrix.shape}")
            values = matrix / n_cells
            np.fill_diagonal(values, 0)
            matrices[key] = values
    return matrices


def draw_gene_track(ax, genes, target, start, end):
    x, exon_width = 0.15, 0.16
    ax.set(xlim=(0, 1), ylim=(end, start))
    for gene in genes.loc[genes["locus"] == target].itertuples(index=False):
        highlight = gene.gene == target
        depth = 4 if highlight else 1
        ax.plot([x, x], [gene.start, gene.end], color="black",
                lw=0.65 if highlight else 0.35, zorder=depth)
        for exon_start, exon_end in json.loads(gene.exons):
            if exon_end > start and exon_start < end:
                ax.add_patch(Rectangle(
                    (x - exon_width / 2, exon_start), exon_width, exon_end - exon_start,
                    facecolor="black", edgecolor="black",
                    linewidth=0.1 if highlight else 0.055, zorder=depth + 1,
                ))
        if highlight:
            middle = (max(gene.start, start) + min(gene.end, end)) / 2
            ax.text(0.72, middle, target, rotation=90, ha="center", va="center", fontsize=6)
    ax.axis("off")


def draw_contact_maps(matrices, genes, cluster_labels):
    """Plot the three loci in rows and the six manuscript clusters in columns."""
    fig = plt.figure(figsize=(180 / MM_PER_INCH, 80 / MM_PER_INCH))
    map_size = 19.05
    columns = 30.03 + np.arange(len(cluster_labels)) * (map_size + 3)
    rows = 4.2 + np.arange(len(REGIONS) - 1, -1, -1) * (map_size + 5.74)
    cmap = LinearSegmentedColormap.from_list(
        "contacts", ["#FFFFFF", "#FFDFDF", "#FF7575", "#FF2626", "#F70000"],
    )
    norm = LogNorm(*COLOR_LIMITS)
    for row, (gene, (chrom, start, end)) in enumerate(REGIONS.items()):
        for column, (cluster, label) in enumerate(cluster_labels.items()):
            ax = axes_mm(fig, columns[column], rows[row], map_size, map_size)
            image = ax.matshow(
                matrices[f"{gene}_{cluster}"], cmap=cmap, norm=norm,
                extent=(start, end, end, start), aspect="equal", interpolation="nearest",
            )
            ax.set(xticks=[], yticks=[])
            if column == 0:
                first_ax = ax
                ax.set_yticks([start, end], [f"{start / 1e6:g}", f"{end / 1e6:g}"], rotation=90)
                ax.get_yticklabels()[0].set_va("top")
                ax.get_yticklabels()[1].set_va("bottom")
                ax.set_ylabel(f"{chrom}(Mb)", fontsize=6, labelpad=6)
                ax.tick_params(axis="y", which="both", left=False, right=False, labelsize=6, pad=0.5)
                ax.text(-0.6, 0.5, f"ec{gene}", transform=ax.transAxes,
                        ha="center", va="center", fontsize=6, rotation=90)
            if row == 0:
                ax.set_title(label, fontsize=6.5, fontweight="bold", pad=4)
            for spine in ax.spines.values():
                spine.set_color("black")
                spine.set_linewidth(0.75)
        track = axes_mm(fig, columns[-1] + map_size + 0.8, rows[row], 5, map_size, sharey=first_ax)
        draw_gene_track(track, genes, gene, start, end)

    cax = axes_mm(fig, 168, rows[0] + (map_size - 8) / 2, 1.5, 8)
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_ticks(COLOR_LIMITS, labels=[f"{limit:g}" for limit in COLOR_LIMITS])
    colorbar.ax.minorticks_off()
    colorbar.ax.tick_params(labelsize=6, width=0.5, length=2, pad=1)
    colorbar.outline.set_linewidth(0.5)
    return fig
