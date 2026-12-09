#!/usr/bin/env python3
"""Score candidate SVs in one cell and write a tab-separated score file."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import cooler
from joblib import Parallel, cpu_count, delayed, parallel_config
import numpy as np
from sklearn.isotonic import IsotonicRegression


CHROMS = tuple(f"chr{i}" for i in range(1, 23)) + ("chrX",)
RADIUS = 10
WINDOW_BINS = 2 * RADIUS + 1
TRANS_TILE_BINS = 512
LOG = logging.getLogger(__name__)


def resolution_list(value):
    try:
        resolutions = [int(part) for part in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected comma-separated positive integers in bp, such as 50000,100000"
        ) from error
    if min(resolutions) <= 0:
        raise argparse.ArgumentTypeError("resolutions must be positive")
    if len(set(resolutions)) != len(resolutions):
        raise argparse.ArgumentTypeError("resolutions must be unique within each list")
    return resolutions


def read_svs(path):
    svs = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) != 4:
                raise ValueError(f"{path}, line {number}: expected chrom1 chrom2 pos1 pos2")
            chrom1, chrom2, pos1, pos2 = fields
            try:
                pos1, pos2 = int(pos1), int(pos2)
            except ValueError as error:
                raise ValueError(f"{path}, line {number}: coordinates must be integers") from error
            if chrom1 not in CHROMS or chrom2 not in CHROMS:
                raise ValueError(f"{path}, line {number}: expected chromosomes chr1 to chr22 or chrX")
            if min(pos1, pos2) < 0:
                raise ValueError(f"{path}, line {number}: coordinates must be nonnegative")
            svs.append((chrom1, chrom2, pos1, pos2))
    if not svs:
        raise ValueError(f"no SV records in {path}")
    return svs


def canonical_sv(sv):
    chrom1, chrom2, pos1, pos2 = sv
    if chrom1 > chrom2 or (chrom1 == chrom2 and pos1 < pos2):
        return chrom2, chrom1, pos2, pos1
    return sv


def open_coolers(path, resolutions):
    available = set(cooler.fileops.list_coolers(str(path)))
    groups = {res: f"/resolutions/{res}" for res in resolutions}
    missing = [str(res) for res, group in groups.items() if group not in available]
    if missing:
        raise ValueError(f"{path} is missing resolution(s) {', '.join(missing)} bp")

    layers = {res: cooler.Cooler(f"{path}::{group}") for res, group in groups.items()}
    sizes = dict(next(iter(layers.values())).chromsizes.items())
    for res, clr in layers.items():
        if clr.binsize != res:
            raise ValueError(f"{path} does not have fixed {res} bp bins in {groups[res]}")
        if dict(clr.chromsizes.items()) != sizes:
            raise ValueError(f"chromosome sizes differ between resolutions in {path}")
    return layers, sizes


def calculate_expected_core(clr, chrom, max_distance):
    matrix = clr.matrix(balance=False, sparse=True).fetch(chrom).tocsr()
    marginal = np.asarray(matrix.sum(axis=0)).ravel()
    positive = marginal[marginal > 0]
    if not positive.size:
        return chrom, {}

    log_marginal = np.log(positive)
    median = np.median(log_marginal)
    mad = np.median(np.abs(log_marginal - median))
    cutoff = np.exp(median - 30 * mad)
    marginal[marginal < cutoff] = 0
    valid_bins = marginal > 0
    expected = {}
    for distance in range(min(matrix.shape[0] - 1, max_distance) + 1):
        valid = valid_bins
        if distance:
            valid = valid_bins[:-distance] & valid_bins[distance:]
        diagonal = matrix.diagonal(distance)[valid]
        if diagonal.size:
            expected[distance] = diagonal.sum(), diagonal.size
    return chrom, expected


def calculate_expected(clr, chroms, max_distance):
    diag_sums = {chrom: np.zeros(max_distance + 1) for chrom in [*chroms, "genome"]}
    pixel_counts = {chrom: np.zeros(max_distance + 1) for chrom in diag_sums}
    results = Parallel()(
        delayed(calculate_expected_core)(clr, chrom, max_distance) for chrom in chroms
    )
    for chrom, diagonals in results:
        for distance, (count, pixels) in diagonals.items():
            diag_sums[chrom][distance] = count
            pixel_counts[chrom][distance] = pixels
            diag_sums["genome"][distance] += count
            pixel_counts["genome"][distance] += pixels

    curves = {}
    for chrom in diag_sums:
        curve = {}
        for distance in range(max_distance + 1):
            for width in range(3):
                region = slice(max(distance - width, 0), distance + width + 1)
                pixels = sum(pixel_counts[chrom][region])
                if pixels > 50:
                    curve[distance] = sum(diag_sums[chrom][region]) / pixels
                    break
        curves[chrom] = curve

    distances = np.arange(max_distance + 1)
    genome_curve = curves["genome"]
    expected = {}
    for chrom in chroms:
        curve = curves[chrom]
        if len(curve) < 0.9 * len(genome_curve):
            curve = genome_curve
        if not curve:
            LOG.warning("No estimable expected curve for %s at %s bp", chrom, clr.binsize)
            expected[chrom] = np.full(distances.shape, np.nan)
            continue
        model = IsotonicRegression(increasing=False, out_of_bounds="clip")
        model.fit(list(curve), list(curve.values()))
        expected[chrom] = model.predict(distances)
    return expected


def window_sum_stats(block):
    integral = np.zeros((block.shape[0] + 1, block.shape[1] + 1))
    integral[1:, 1:] = block.toarray()
    np.cumsum(integral, axis=0, out=integral)
    np.cumsum(integral, axis=1, out=integral)
    sums = (integral[WINDOW_BINS:, WINDOW_BINS:] - integral[:-WINDOW_BINS, WINDOW_BINS:]
            - integral[WINDOW_BINS:, :-WINDOW_BINS] + integral[:-WINDOW_BINS, :-WINDOW_BINS])
    nonzero = sums != 0
    return float(sums[nonzero].sum()), int(np.count_nonzero(nonzero))


def scan_pair(clr, pair):
    matrix = clr.matrix(balance=False, sparse=True).fetch(*pair).tocsr()
    rows, cols = matrix.shape
    if not matrix.nnz or min(rows, cols) < WINDOW_BINS:
        return 0.0, 0

    total, windows = 0.0, 0
    # Give each tile distinct window starts and retain the bins those windows extend into.
    span = TRANS_TILE_BINS + WINDOW_BINS - 1
    for row in range(0, rows - WINDOW_BINS + 1, TRANS_TILE_BINS):
        row_block = matrix[row:row + span]
        if not row_block.nnz:
            continue
        for col in range(0, cols - WINDOW_BINS + 1, TRANS_TILE_BINS):
            block = row_block[:, col:col + span]
            if block.nnz:
                count, nonzero = window_sum_stats(block)
                total += count
                windows += nonzero
    return total, windows


def bounds(chrom, position, resolution, sizes):
    center = position // resolution * resolution
    return (max(0, center - RADIUS * resolution),
            min(sizes[chrom], center + (RADIUS + 1) * resolution))


def observed_window(matrix, sv, resolution, sizes):
    chrom1, chrom2, pos1, pos2 = sv
    start1, end1 = bounds(chrom1, pos1, resolution, sizes)
    start2, end2 = bounds(chrom2, pos2, resolution, sizes)
    # The observed slice includes the terminal partial bin, as Cooler fetch does.
    block = matrix[start1 // resolution:(end1 + resolution - 1) // resolution,
                   start2 // resolution:(end2 + resolution - 1) // resolution].toarray()
    block[np.isnan(block)] = 0
    return block, (start1, end1, start2, end2)


def safe_score(observed, expected):
    if not np.isfinite(observed) or observed < 0 or not np.isfinite(expected) or expected <= 0:
        return np.nan
    return float(observed / expected)


def intra_scores(clr, groups, chroms, sizes):
    if not groups:
        return {}
    resolution = clr.binsize
    max_distance = max(sizes[chrom] for chrom in chroms) // resolution + 1
    expected = calculate_expected(clr, chroms, max_distance)
    scores = {}
    for chrom, svs in groups.items():
        matrix = clr.matrix(balance=False, sparse=True).fetch(chrom).tocsr()
        for sv in svs:
            block, (start1, end1, start2, end2) = observed_window(matrix, sv, resolution, sizes)
            # Retain the terminal-bin floor used in the production cis expected calculation.
            x = np.arange(start1 // resolution, end1 // resolution)
            y = np.arange(start2 // resolution, end2 // resolution)
            distances = np.abs(y - x[:, None])
            exp_block = np.zeros(block.shape)
            exp_block[:x.size, :y.size] = expected[chrom][distances]
            scores[sv] = safe_score(block.sum(), exp_block.sum())
    return scores


def inter_scores(clr, groups, chroms, sizes):
    if not groups:
        return {}
    results = Parallel()(delayed(scan_pair)(clr, pair) for pair in combinations(chroms, 2))
    total = sum(count for count, _ in results)
    windows = sum(nonzero for _, nonzero in results)
    background = total / windows if windows else np.nan
    scores = {}
    for pair, svs in groups.items():
        matrix = clr.matrix(balance=False, sparse=True).fetch(*pair).tocsr()
        for sv in svs:
            block, _ = observed_window(matrix, sv, clr.binsize, sizes)
            expected = background * block.size / WINDOW_BINS ** 2
            scores[sv] = safe_score(block.sum(), expected)
    return scores


def score_cell(mcool, svs, intra_resolutions, inter_resolutions):
    resolutions = dict.fromkeys([*intra_resolutions, *inter_resolutions])
    layers, sizes = open_coolers(mcool, resolutions)
    chroms = [chrom for chrom in CHROMS if chrom in sizes]
    intra, inter = defaultdict(list), defaultdict(list)
    for sv in dict.fromkeys(svs):
        chrom1, chrom2, pos1, pos2 = sv
        for chrom, pos in ((chrom1, pos1), (chrom2, pos2)):
            if chrom not in sizes:
                raise ValueError(f"SV chromosome {chrom} is absent from {mcool}")
            if pos >= sizes[chrom]:
                raise ValueError(f"SV position outside chromosome: {chrom}:{pos}")
        if chrom1 == chrom2:
            intra[chrom1].append(sv)
        else:
            inter[(chrom1, chrom2)].append(sv)

    with parallel_config(backend="loky", n_jobs=min(4, cpu_count()), inner_max_num_threads=1):
        intra_by_res = {res: intra_scores(layers[res], intra, chroms, sizes)
                        for res in intra_resolutions}
        inter_by_res = {res: inter_scores(layers[res], inter, chroms, sizes)
                        for res in inter_resolutions}
    return intra_by_res, inter_by_res


def write_scores(path, svs, canonical_svs, intra_by_res, inter_by_res):
    header = ["chrom1", "chrom2", "pos1", "pos2"]
    header.extend(f"intra_score_{res}" for res in intra_by_res)
    header.extend(f"inter_score_{res}" for res in inter_by_res)
    columns = [*intra_by_res.values(), *inter_by_res.values()]

    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                   dir=path.parent, prefix=".sv_scores.")
    temp_path = Path(temporary.name)
    try:
        with temporary as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(header)
            for sv, key in zip(svs, canonical_svs, strict=True):
                values = []
                for column in columns:
                    score = column.get(key)
                    if score is None:
                        values.append("")
                    else:
                        values.append("NaN" if np.isnan(score) else score)
                writer.writerow([*sv, *values])
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Run with the LC499/LC500 scoring settings\n"
            "  python score_single_cell.py --mcool cell.mcool --sv-list svs.txt \\\n"
            "    --intra-res 50000,100000,250000 --inter-res 250000 --output sv_scores.txt"
        ),
    )
    parser.add_argument("--mcool", required=True, type=Path, help="input .mcool for one cell")
    parser.add_argument("--sv-list", required=True, type=Path,
                        help="headerless SV text file with chrom1 chrom2 pos1 pos2 in bp")
    parser.add_argument("--intra-res", required=True, type=resolution_list, metavar="BP[,BP...]",
                        help="comma-separated intra resolutions in bp")
    parser.add_argument("--inter-res", required=True, type=resolution_list, metavar="BP[,BP...]",
                        help="comma-separated inter resolutions in bp")
    parser.add_argument("--output", required=True, type=Path,
                        help="output TXT with a header and tab-separated columns")
    args = parser.parse_args()
    try:
        if args.output.resolve() in (args.mcool.resolve(), args.sv_list.resolve()):
            raise ValueError("the output path must differ from both input paths")
        if not args.output.parent.is_dir():
            raise ValueError(f"output directory does not exist: {args.output.parent}")
        svs = read_svs(args.sv_list)
        canonical_svs = [canonical_sv(sv) for sv in svs]
        intra, inter = score_cell(args.mcool, canonical_svs, args.intra_res, args.inter_res)
        write_scores(args.output, svs, canonical_svs, intra, inter)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
