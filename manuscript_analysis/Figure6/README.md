# Figure 6 | Single-cell Hi-C in GBM39

[figure6.ipynb](figure6.ipynb) follows the SV-score analysis of GBM39 (LC499) and GBM39-ER (LC500) and draws main panels a–e. Run the notebook from this directory with a Python 3.11 Jupyter kernel.

```bash
python -m pip install -r requirements.txt
jupyter lab figure6.ipynb
```

Run all cells to start from the included score tables and generate panels a–e. The notebook writes the AnnData file and filter and QC tables to `outputs/analysis/`, individual PDF, SVG and 600-dpi PNG panels to `outputs/main/`, and plotting source data to `outputs/source_data/`.

## SV analysis and panels a–d

`data/inputs/` contains the `pred.101326` score tables `contact_LC499_100000.csv.gz` and `contact_LC500_100000.csv.gz` and the corresponding SV probabilities in `merge_union_probs_max.pkl`. The two tables share **1,233 candidate SVs** across 9,204 cells, with 846 intra-chromosomal SVs scored at 100 kb and 387 inter-chromosomal SVs scored at 250 kb. The directory also contains hg38 chromosome sizes, the Higashi and ecDNA annotations, and the coordinate list `prediction_union.txt` used for upstream scoring.

SV filtering retained 729 candidates. Breakpoint-based merging yielded 536 SV groups, and cell QC retained 8,223 cells (2,756 LC499 and 5,467 LC500). Leiden clustering used the joint SV feature matrix. The manuscript uses the selected UMAP on this neighbor graph and displays original clusters 2, 5, 0, 1, 4 and 3 as C0–C5, respectively.

The notebook contains the filtering, merging, QC, clustering and UMAP steps in order, and panels a–d use the results from that run. [Archived filter counts](data/intermediate/filter_summary.json)

## Panel e | ecDNA contact maps

We pooled the single-cell pairs by their original Leiden cluster using sample and cell barcode. For each cluster, we retained pairs on the hg38 autosomes and chromosome X, built a 5 kb Cooler matrix and coarsened it into a multiresolution `.mcool` containing the 25 kb layer.

The notebook uses three windows per cluster around EGFR, MYC and MDM2. It removes the main diagonal and divides the remaining unbalanced contact counts by the number of cells in that cluster. The gene tracks use representative GENCODE v49 transcripts selected from the cancer gene list by MANE Select, Ensembl canonical tag and then total exon length.

The 18 bundled count matrices and their gene tracks are in `data/intermediate/`. The notebook checks the cell assignments against the archived pseudobulk cohort in `data/intermediate/paper_cells.tsv.gz`. To extract the windows again from the existing `.mcool` files, place the following files in `data/raw/` and set `REFETCH_PANEL_E = True`. The directory accepts local symbolic links. [Window extraction code](analysis/panel_e.py)

| Input | File in `data/raw/` |
| --- | --- |
| Pseudobulk Hi-C | `cluster_0.sorted.pairs.gz.mcool` through `cluster_5.sorted.pairs.gz.mcool` |
| Gene annotation | `gencode.v49.annotation.gtf.gz` |

The manuscript download link for the six pseudobulk files is pending. The gene annotation is available from GENCODE. [GENCODE v49 GTF](https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/gencode.v49.annotation.gtf.gz)

[Data manifest](data/manifest.json) records the source and SHA-256 fingerprints of the figure inputs. The two score tables are losslessly gzip-compressed, and the manifest includes their uncompressed fingerprints.
