# Figure 3 — Hi-C SV benchmark

This folder reproduces **panel a** and **panel b** of Figure 3.

- `fig3_panels.ipynb` — complete pipeline: reference construction, prediction parsing, counting and plotting.
- `data/predictions/` — predictions from seven Hi-C SV methods on three cell lines.
- `data/reference/` — WGS and Nanopore calls (SV ≥ 5 kb) used to build the reference sets.
- `figures/` — output panels.

## Data

The notebook rebuilds the reference sets from the six `*.min5kb.txt` files:

1. keep all inter-chromosomal calls and intra-chromosomal calls longer than 10 kb;
2. union = WGS followed by Nanopore (no deduplication);
3. intersection = WGS calls with both breakpoints within 500 bp of a Nanopore call
   (greedy deduplication in WGS order).

Expected reference sizes:

| cell | WGS >10 kb | Nanopore >10 kb | union (unique) | intersection |
|---|---:|---:|---:|---:|
| BT-474 | 6,453 | 193,391 | 199,826 | 789 |
| HCC1954 | 6,461 | 591,718 | 598,156 | 1,072 |
| MCF7 | 5,836 | 34,864 | 40,687 | 714 |

## Panels

- **Panel a**: for each prediction, check support in WGS and Nanopore calls with a
  10 kb buffer. Categories: short-read & Nanopore, short-read only, Nanopore only,
  unique to Hi-C.
- **Panel b**: precision–recall for matching tolerances of 100 kb, 10 kb and 2 kb.
  Predictions are filtered to intra-chromosomal calls >10 kb; inter-chromosomal calls
  are kept. Recall uses the intersection, precision uses the union. chrY calls are
  excluded from the recall reference.
