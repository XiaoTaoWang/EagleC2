# Figure 3 — Hi-C SV benchmark

This folder reproduces **panel a** and **panel b** of Figure 3.

- `fig3_panels.ipynb` — complete pipeline: reference construction, prediction parsing, counting and plotting.
- `data/predictions/` — predictions from seven Hi-C SV methods on three cell lines.
- `data/reference/` — WGS and Nanopore calls (SV ≥ 5 kb) used to build the reference sets.
- `figures/` — output panels.

## Data

The notebook rebuilds the reference sets from the six `*.min5kb.txt` files:

1. keep all calls (no additional length filter);
2. union = WGS followed by Nanopore (no deduplication);
3. intersection = WGS calls with both breakpoints within 500 bp of a Nanopore call
   (greedy deduplication in WGS order).

Expected reference sizes:

| cell | WGS min5kb | Nanopore min5kb | union (unique) | intersection | intersection (no chrY) |
|---|---:|---:|---:|---:|---:|
| BT-474 | 6,922 | 201,981 | 208,884 | 961 | 945 |
| HCC1954 | 6,926 | 595,817 | 602,720 | 1,265 | 1,239 |
| MCF7 | 6,297 | 44,017 | 50,300 | 899 | 879 |

## Panels

- **Panel a**: for each prediction, check support in WGS and Nanopore min5kb calls with a
  10 kb buffer. Categories: short-read & Nanopore, short-read only, Nanopore only,
  unique to Hi-C.
- **Panel b**: precision–recall for matching tolerances of 100 kb, 10 kb and 2 kb.
  No length filter is applied to the predictions. Recall uses the intersection
  (chrY calls excluded), precision uses the union.

## Run

Open and run `fig3_panels.ipynb` from this directory. Executing all cells takes a few minutes.

## Notes

- The prediction parsers detect headers automatically, so the first data line is
  never dropped.
- EagleC2 predictions are the `1109` filtered calls; no probability/resolution filtering
  is applied.
