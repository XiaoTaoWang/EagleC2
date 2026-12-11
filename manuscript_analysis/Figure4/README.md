# Figure 4 | HCC1954 Arima

[figure4.ipynb](figure4.ipynb) follows the analysis from ICE predictions and WGS read evidence through the main and supplementary panels. Run the notebook from this directory with a Python 3.11 Jupyter kernel with NumPy, pandas, SciPy and Matplotlib. The bundled tables and matrices are used to write PNG, SVG, PDF and source-data exports under `outputs/`.

## ICE predictions

`data/inputs/` contains the unfiltered EagleC2 prediction table, the filtered table used by the notebook, and the filtering command from `filter.1130.sh`. To repeat filtering, use an EagleC2 2.3.0 `filterSV` build that supports `--min-span-length`.

```bash
bash data/inputs/filter.sh
```

The command retains 1,029 predictions. Its span rule keeps intra-chromosomal calls longer than 5 kb. The notebook reads all 1,029 rows. `ice_unfiltered_line` is the one-based line number in the unfiltered file, including the header, and identifies the same prediction across filtered versions.

## Intermediate data and raw inputs

`data/intermediate/` contains the MAPQ 1 WGS read support counts used in the manuscript, APA matrices, exact 50 bp mappability window means, and RepeatMasker overlap lengths. The notebook recomputes the group summaries, tests and enrichment from these inputs. The count table records its original `ice_filtered_line` values for provenance and joins on `ice_unfiltered_line`. [WGS read support script](wgs_support/count_read_support.py) · [Count provenance](data/intermediate/wgs_support_summary.json)

The input summaries record SHA-256 fingerprints for provenance. The default notebook checks that the analysis cohorts and read counts agree with the bundled inputs.

Set `RECOMPUTE_FROM_RAW = True` in the notebook to repeat the BAM, APA, mappability and repeat calculations. This path also requires `pysam`, `cooler`, `joblib` and `pyBigWig`. The three short-read BAMs use the saved insert-size calibration, which checks the original BAM size and modification time.

Place the following files in `data/raw/` for that run. Local copies of this directory can use symbolic links. The manuscript data download link is pending.

| Input | Filename |
| --- | --- |
| Hi-C | `HCC1954-Arima-allReps-filtered.mcool` |
| Short-read BAMs | `PRJDB10898_merged.dedup.bam`, `PRJNA1086849_merged.dedup.bam`, `PRJNA523380_merged.dedup.bam` |
| Long-read BAMs | `PRJDB10898_merged.sorted.bam`, `PRJNA1086849_merged.sorted.bam` |
| BAM indexes | Each BAM's corresponding `.bam.bai` |
| Mappability | `hg38.fa.mappability_50bp.bw` |
| Repeats | `hg38.repeatmasker.bed` |
