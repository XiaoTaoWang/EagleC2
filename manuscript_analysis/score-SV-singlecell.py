#!/usr/bin/env python3
"""Score the single-cell .mcool files in one directory and write a cell-by-SV CSV."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
from tempfile import NamedTemporaryFile, TemporaryDirectory

# Each worker scores one cell and uses one CPU for native numerical operations.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import cooler
from joblib import cpu_count
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.isotonic import IsotonicRegression


CHROMS = tuple(f"chr{i}" for i in range(1, 23)) + ("chrX",)
RADIUS = 10
WINDOW_BINS = 2 * RADIUS + 1
TRANS_TILE_BINS = 512
MAX_CELL_WORKERS = 12
LOG = logging.getLogger(__name__)
WORKER_CONFIG = None
SV = tuple[str, str, int, int]


@dataclass(frozen=True)
class ScoringPlan:
    intra_resolutions: tuple[int, ...]
    inter_resolutions: tuple[int, ...]
    intra_groups: dict[str, list[SV]]
    inter_groups: dict[tuple[str, str], list[SV]]
    columns: tuple[tuple[int, SV], ...]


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
        return {}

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
    return expected


def calculate_expected(clr, chroms, max_distance):
    diag_sums = {chrom: np.zeros(max_distance + 1) for chrom in [*chroms, "genome"]}
    pixel_counts = {chrom: np.zeros(max_distance + 1) for chrom in diag_sums}
    for chrom in chroms:
        diagonals = calculate_expected_core(clr, chrom, max_distance)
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
    total, windows = 0.0, 0
    for pair in combinations(chroms, 2):
        count, nonzero = scan_pair(clr, pair)
        total += count
        windows += nonzero
    background = total / windows if windows else np.nan
    scores = {}
    for pair, svs in groups.items():
        matrix = clr.matrix(balance=False, sparse=True).fetch(*pair).tocsr()
        for sv in svs:
            block, _ = observed_window(matrix, sv, clr.binsize, sizes)
            expected = background * block.size / WINDOW_BINS ** 2
            scores[sv] = safe_score(block.sum(), expected)
    return scores


def build_plan(sv_path, intra_resolutions, inter_resolutions):
    intra_groups, inter_groups = defaultdict(list), defaultdict(list)
    for sv in dict.fromkeys(canonical_sv(sv) for sv in read_svs(sv_path)):
        chrom1, chrom2 = sv[:2]
        if chrom1 == chrom2:
            intra_groups[chrom1].append(sv)
        else:
            inter_groups[(chrom1, chrom2)].append(sv)

    # Match the production CSV order: inter by chromosome pair, then intra by chromosome.
    inter_svs = [sv for group in inter_groups.values() for sv in group]
    intra_svs = [sv for group in intra_groups.values() for sv in group]
    columns = [(res, sv) for sv in inter_svs for res in inter_resolutions]
    columns.extend((res, sv) for sv in intra_svs for res in intra_resolutions)
    return ScoringPlan(tuple(intra_resolutions), tuple(inter_resolutions),
                       dict(intra_groups), dict(inter_groups), tuple(columns))


def score_cell(mcool, plan):
    resolutions = dict.fromkeys([*plan.intra_resolutions, *plan.inter_resolutions])
    layers, sizes = open_coolers(mcool, resolutions)
    chroms = [chrom for chrom in CHROMS if chrom in sizes]

    for _, (chrom1, chrom2, pos1, pos2) in plan.columns:
        for chrom, pos in ((chrom1, pos1), (chrom2, pos2)):
            if chrom not in sizes:
                raise ValueError(f"SV chromosome {chrom} is absent from the mcool")
            if pos >= sizes[chrom]:
                raise ValueError(f"SV position outside chromosome {chrom}:{pos}")

    scores_by_res = {}
    for res in plan.inter_resolutions:
        scores_by_res[res] = inter_scores(layers[res], plan.inter_groups, chroms, sizes)
    for res in plan.intra_resolutions:
        scores_by_res.setdefault(res, {}).update(
            intra_scores(layers[res], plan.intra_groups, chroms, sizes)
        )

    values = [scores_by_res[res][sv] for res, sv in plan.columns]
    return [None if math.isnan(value) else value for value in values]


def file_identity(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns]


def json_digest(value):
    encoded = json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def configuration_signature(mcool_dir, plan):
    return json_digest({
        "mcool_dir": str(mcool_dir.resolve()),
        "intra_resolutions": plan.intra_resolutions,
        "inter_resolutions": plan.inter_resolutions,
        "columns": plan.columns,
        "script": sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": [cooler.__version__, np.__version__, sklearn_version],
    })


def valid_scores(values, num_columns):
    return isinstance(values, list) and len(values) == num_columns and all(
        value is None or (type(value) in (int, float) and math.isfinite(value) and value >= 0)
        for value in values
    )


def read_checkpoint(path, identity, num_columns):
    try:
        with path.open(encoding="utf-8") as stream:
            record = json.load(stream)
        values = record["values"]
        if (record["input"] == identity and valid_scores(values, num_columns)
                and record["sha256"] == json_digest(values)):
            return values
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        pass
    return None


@contextmanager
def atomic_text(path):
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                   dir=path.parent, prefix=".sv_scores.", suffix=".tmp")
    temp_path = Path(temporary.name)
    try:
        with temporary as stream:
            yield stream
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def init_worker(plan, checkpoint_dir):
    global WORKER_CONFIG
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    WORKER_CONFIG = (plan, checkpoint_dir)


def run_cell(mcool):
    plan, checkpoint_dir = WORKER_CONFIG
    checkpoint = checkpoint_dir / f"{mcool.stem}.json"
    identity = file_identity(mcool)
    if read_checkpoint(checkpoint, identity, len(plan.columns)) is not None:
        return "reused"

    with TemporaryDirectory(prefix="sv-score-") as scratch:
        local = Path(scratch) / "cell.mcool"
        shutil.copyfile(mcool, local)
        values = score_cell(local, plan)
    if file_identity(mcool) != identity:
        raise ValueError("Input mcool changed during scoring")
    if not valid_scores(values, len(plan.columns)):
        raise ValueError("Invalid score row")

    with atomic_text(checkpoint) as stream:
        json.dump({"input": identity, "values": values, "sha256": json_digest(values)}, stream,
                  separators=(",", ":"), allow_nan=False)
    return "scored"


def run_cells(cells, plan, checkpoint_dir):
    workers = min(len(cells), MAX_CELL_WORKERS, cpu_count())
    LOG.info("Scoring %d cells with %d workers", len(cells), workers)
    LOG.info("Checkpoints are in %s", checkpoint_dir)

    pool = ProcessPoolExecutor(max_workers=workers,
                               mp_context=multiprocessing.get_context("spawn"),
                               initializer=init_worker, initargs=(plan, checkpoint_dir))
    remaining = iter(cells)
    pending = {}
    counts = Counter()

    def submit_next():
        cell = next(remaining, None)
        if cell is not None:
            pending[pool.submit(run_cell, cell)] = cell

    try:
        for _ in range(workers):
            submit_next()
        last_report = 0
        while pending:
            done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                cell = pending.pop(future)
                try:
                    counts[future.result()] += 1
                except Exception as error:
                    counts["failed"] += 1
                    LOG.error("%s failed (%s)", cell.name, error)
                submit_next()
            finished = sum(counts.values())
            if not done or finished - last_report >= 10 or not pending:
                LOG.info("%d/%d finished, %d scored, %d reused, %d failed",
                         finished, len(cells), counts["scored"], counts["reused"], counts["failed"])
                last_report = finished
    except KeyboardInterrupt:
        LOG.warning("Stopping after active cells finish. Rerun the command to resume.")
        return 130
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    if counts["failed"]:
        LOG.error("Resolve the failed cells and rerun to complete the CSV")
        return 1
    return 0


def write_csv(output, cells, plan, checkpoint_dir):
    if len(plan.intra_resolutions) == len(plan.inter_resolutions) == 1:
        columns = [str(sv) for _, sv in plan.columns]
    else:
        columns = [f"{sv}@{res}" for res, sv in plan.columns]
    with atomic_text(output) as stream:
        writer = csv.writer(stream)
        writer.writerow(["", *columns])
        for cell in cells:
            checkpoint = checkpoint_dir / f"{cell.stem}.json"
            values = read_checkpoint(checkpoint, file_identity(cell), len(columns))
            if values is None:
                raise ValueError(f"Missing or invalid score row for {cell.name}. Rerun to resume.")
            writer.writerow([cell.stem, *values])
    LOG.info("Wrote %s with %d cells and %d score columns", output, len(cells), len(columns))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Use Python 3.10+ with cooler, numpy, joblib and scikit-learn.\n"
            "The CSV has one row per filename stem and empty fields for undefined scores.\n"
            "With multiple resolutions, score column names end in @ followed by the bin size.\n\n"
            "Example for the LC499 analysis\n"
            "  python score-SV-singlecell.py --mcool-dir data/LC499 --sv-list prediction_union.txt \\\n"
            "    --intra-res 100000 --inter-res 250000 --output contact_LC499_100000.csv"
        ),
    )
    parser.add_argument("--mcool-dir", required=True, type=Path,
                        help="directory containing the single-cell .mcool files")
    parser.add_argument("--sv-list", required=True, type=Path,
                        help="headerless text file with chrom1 chrom2 pos1 pos2 in bp")
    parser.add_argument("--intra-res", required=True, type=resolution_list, metavar="BP[,BP...]",
                        help="comma-separated intra resolutions in bp")
    parser.add_argument("--inter-res", required=True, type=resolution_list, metavar="BP[,BP...]",
                        help="comma-separated inter resolutions in bp")
    parser.add_argument("--output", required=True, type=Path, help="output CSV path")
    args = parser.parse_args()

    try:
        mcool_dir = args.mcool_dir.resolve(strict=True)
        cells = sorted(path for path in mcool_dir.glob("*.mcool") if path.is_file())
        if not cells:
            raise ValueError(f"No .mcool files in {mcool_dir}")
        output = args.output.resolve()
        if output.is_dir():
            raise ValueError(f"Expected a CSV file path, found directory {output}")
        if output == args.sv_list.resolve() or any(output == path.resolve() for path in cells):
            raise ValueError("The output CSV path must differ from the input paths")

        plan = build_plan(args.sv_list, args.intra_res, args.inter_res)
        signature = configuration_signature(mcool_dir, plan)
        # Different configurations use distinct checkpoint directories.
        checkpoint_dir = output.parent / f".{output.name}.work" / signature
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        status = run_cells(cells, plan, checkpoint_dir)
        if status == 0:
            write_csv(output, cells, plan, checkpoint_dir)
        return status
    except (OSError, ValueError, RuntimeError) as error:
        LOG.error("%s", error)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
