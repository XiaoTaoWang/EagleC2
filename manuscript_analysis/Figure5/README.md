# Figure 5 | GM12878

[figure5.ipynb](figure5.ipynb) follows the EagleC2 predictions through breakpoint matching, WGS read support, the downsampled Hi-C benchmark, and the two cohort comparisons in Supplementary Figure 10. It generates Figure 5 panels a, b, d, e, f, h and i and Supplementary Figure 10 panels a–c.

Run the notebook from this directory with a Python 3.11 Jupyter kernel.


Run all cells to write PNG, SVG and PDF figures under `outputs/figures/` and TSV source data under `outputs/source_data/`.

## Predictions and reference

`data/inputs/` contains the original and filtered EagleC2 predictions for the full-depth dataset and for each of the 15 downsampled datasets. Both use the same [filterSV command](data/inputs/filter.sh). `--min-span-bins 10` retains intra-chromosomal calls whose breakpoint span is strictly greater than ten times the fine-mapped resolution. The resulting full-depth input contains 3,180 calls.

The NA12878 high-quality v1.2 WGS reference table uses GRCh38. Its six columns retain the first occurrence of each identical record in the reference VCF extraction. The first breakpoint is the VCF position and the second is `POS + abs(SVLEN)` for deletions and inversions. The notebook selects deletions and inversions with `abs(SVLEN) > 100 bp` for full-depth matching. Panel i uses the 1,471 WGS calls matched at full depth as its fixed reference across all downsampled runs.

Set `REFILTER_PREDICTIONS = True` in the notebook to repeat both filters from the original prediction tables with EagleC2 2.3.0 `filterSV` on `PATH`. The notebook writes those outputs to `outputs/filtered_predictions/` and checks them against the bundled filtered tables. [Input checksums and provenance](data/manifest.json)

## WGS read support and repeat overlaps

`data/intermediate/` contains the per-SV, per-BAM counts at minimum MAPQ 1 and the precomputed RepeatMasker overlap coverage for the Supplementary Figure 10c breakpoint windows. The notebook recomputes the cumulative WGS support fractions, the two supplementary cohorts, and repeat hit rates and fold enrichment from those tables.

To repeat read counting, install `pysam==0.24.1`, place the following BAMs and their `.bam.bai` indexes in `data/raw/`, and set `RECOUNT_WGS = True` in the notebook. Local files in `data/raw/` can be symbolic links. Download links for the manuscript BAMs and indexes will be added here.

| Library | BAM filename |
| --- | --- |
| Element short read | `2188-E.GRCh38.merged.sort.bam` |
| Element short read | `2188.v4.2.4.grc38.bam` |
| ONT long read | `NA12878.minimap2.bam` |
| PacBio HiFi long read | `NA12878.GRCh38.haplotagged.bam` |
| PacBio Revio long read | `NA12878-cell-line-revio.GRCh38.haplotagged.bam` |

The optional [read counter](wgs_support/count_read_support.py) accepts the unmatched prediction table exported by the notebook and writes the recomputed counts under `outputs/`. The default notebook run uses the bundled count table.
