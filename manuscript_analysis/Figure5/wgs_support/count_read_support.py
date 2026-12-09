"""Recount the Figure 5 WGS support from indexed BAMs using MAPQ 1."""

import argparse
import atexit
from collections import defaultdict
import csv
import json
from math import ceil
from multiprocessing import Pool
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pysam

from alignment_evidence import (
    _CIGAR_PATTERN,
    _SIGNS,
    _cigar_deletions,
    _fetch_regions,
    _junction_patterns,
    _record_key,
    _sa_segments,
    _segment,
    _split_junctions,
)


MANIFEST = Path(__file__).resolve().parents[1] / "data" / "manifest.json"
WGS = json.loads(MANIFEST.read_text())["wgs_read_support"]
SHORT_BAMS = WGS["short_read_bams"]
LONG_BAMS = WGS["long_read_bams"]
DEFAULT_MIN_MAPQ = WGS["min_mapq"]
MAX_NORMAL_INSERT = WGS["max_normal_insert_bp"]
PURE_STRANDS = ("++", "+-", "-+", "--")
_BAM = None
_KIND = None


def normalize_strand(strand, swapped):
    if strand not in {*PURE_STRANDS, "++/--", "+-/-+"}:
        raise ValueError(f"Unknown strand class: {strand}")
    return {"+-": "-+", "-+": "+-"}.get(strand, strand) if swapped else strand


def count_short_support(
    bam, c1, c2, p1, p2, window,
    *,
    max_normal_insert,
    strand=None,
    min_mapq=DEFAULT_MIN_MAPQ,
    min_anchor=20,
    min_sv_length=10,
    max_query_gap=20,
    max_query_overlap=15,
    return_details=False,
):
    """
    Count short-read WGS supporting fragments using:

    1. Paired-end evidence
    2. Split-read evidence
    3. CIGAR deletion evidence

    Breakpoints are zero-based interbase coordinates.
    Assumes a standard FR paired-end WGS library.
    """

    if max_normal_insert <= 0:
        raise ValueError("max_normal_insert must be positive")

    if window < 0:
        raise ValueError("window must be nonnegative")

    intra = c1 == c2

    if intra and strand not in (
        None, "++", "+-", "-+", "--", "++/--", "+-/-+"
    ):
        raise ValueError(f"Invalid strand: {strand}")

    # Normalize intra-SV breakpoint order.
    if intra and p1 > p2:
        p1, p2 = p2, p1
        strand = {"+-": "-+", "-+": "+-"}.get(strand, strand)

    # Decide whether paired-end strand matching is required.
    strict_strand = (
        intra
        and abs(p2 - p1) - 2 * window <= max_normal_insert
    )

    if strict_strand and strand is None:
        raise ValueError(
            "Strand is required for short-distance intra-SVs"
        )

    allowed = (
        frozenset(strand.split("/"))
        if intra and strand is not None
        else _SIGNS
    )

    # Supporting fragment sets.
    paired_names = set()
    split_names = set()
    cigar_names = set()

    # Collect records for split-read and paired-end evidence.
    segments = defaultdict(set)
    primary_records = {}
    pair_candidates = []
    rejected = set()

    # Preserve the original paired-end anchor search interval.
    anchor_start = max(int(p1 - window), 0)
    anchor_end = min(
        int(p1 + window),
        bam.get_reference_length(c1)
    )

    # ========================================================
    # 1. Fetch BAM records around both breakpoints
    # ========================================================

    for read in _fetch_regions(
        c1, c2, p1, p2, ceil(window), bam
    ):

        if (
            read.is_unmapped
            or read.is_secondary
            or not read.cigartuples
            or read.query_name is None
        ):
            continue

        key = _record_key(read)
        frag = key[:2]
        primary = not read.is_supplementary

        # Cache actual primary records, including low-MAPQ mates,
        # so their mapping quality can be checked when available.
        if primary and key[2] in (1, 2):
            placement = (
                key,
                read.reference_id,
                read.reference_start,
                read.is_reverse,
            )
            primary_records[placement] = read

        if read.is_duplicate or read.is_qcfail:
            if primary:
                rejected.add(frag)
            continue

        if not min_mapq <= read.mapping_quality < 255:
            continue

        segment = _segment(
            read.reference_name,
            read.reference_start,
            read.is_reverse,
            read.cigartuples,
        )

        if segment is None:
            continue

        # ----------------------------------------------------
        # 1.1 Collect paired-end candidates using legacy matching
        # ----------------------------------------------------

        if (
            primary
            and read.is_paired
            and key[2] in (1, 2)
            and not read.mate_is_unmapped
            and segment.aligned >= min_anchor
            and read.reference_name == c1
            and read.reference_start < anchor_end
            and read.reference_end > anchor_start
            and read.next_reference_name == c2
            and read.next_reference_start >= 0
            and abs(read.next_reference_start - p2) < window
        ):
            pair_candidates.append((key, read))

        # ----------------------------------------------------
        # 1.2 Collect split alignments
        # ----------------------------------------------------

        if segment.aligned >= min_anchor:
            segments[key].add(segment)

        if read.has_tag("SA"):
            segments[key].update(
                s for s in _sa_segments(read, min_mapq)
                if s.aligned >= min_anchor
            )

        # ----------------------------------------------------
        # 1.3 CIGAR deletion rescue
        # ----------------------------------------------------

        if intra and read.query_alignment_length >= 2 * min_anchor:

            for a, b in _cigar_deletions(
                read, min_anchor, min_sv_length
            ):

                if any(_junction_patterns(
                    a, b,
                    c1, c2, p1, p2,
                    window, allowed, min_sv_length,
                )):
                    cigar_names.add(frag)

    # ========================================================
    # 2. Evaluate paired-end evidence
    # ========================================================

    for key, read in pair_candidates:

        frag = key[:2]

        if frag in rejected:
            continue

        # Check mate MAPQ when an actual record or MQ tag exists.
        mate_key = (
            (key[0], key[1], 3 - key[2]),
            read.next_reference_id,
            read.next_reference_start,
            read.mate_is_reverse,
        )

        mate = primary_records.get(mate_key)

        if mate is not None:
            if (
                mate.is_duplicate
                or mate.is_qcfail
                or not min_mapq <= mate.mapping_quality < 255
            ):
                continue

        elif read.has_tag("MQ"):
            if not min_mapq <= read.get_tag("MQ") < 255:
                continue

        # ----------------------------------------------------
        # 2.1 Interchromosomal SV: retain legacy position matching
        # ----------------------------------------------------

        if not intra:
            paired_names.add(frag)
            continue

        # ----------------------------------------------------
        # 2.2 Intrachromosomal SV: determine pair orientation
        # ----------------------------------------------------

        pattern = (
            ("-" if read.is_reverse else "+")
            + ("-" if read.mate_is_reverse else "+")
        )

        same_direction = (
            read.is_reverse == read.mate_is_reverse
        )

        large_insert = (
            abs(read.template_length) > max_normal_insert
        )

        # Determine whether opposite-strand reads genuinely
        # face outward, using their reference 5' coordinates.
        outward = False

        if not same_direction:

            if read.is_reverse:
                forward_start = read.next_reference_start
                reverse_end = read.reference_end

            else:
                forward_start = read.reference_start

                if mate is not None:
                    reverse_end = mate.reference_end

                elif read.has_tag("MC"):
                    mc = read.get_tag("MC")
                    tokens = _CIGAR_PATTERN.findall(mc)

                    if tokens and "".join(
                        n + op for n, op in tokens
                    ) == mc:
                        reverse_end = (
                            read.next_reference_start
                            + sum(
                                int(n) for n, op in tokens
                                if op in "MDN=X"
                            )
                        )
                    else:
                        reverse_end = None

                else:
                    reverse_end = None

            outward = (
                reverse_end is not None
                and forward_start > reverse_end
                and not read.is_proper_pair
            )

        # ----------------------------------------------------
        # 2.3 Short-distance intra-SV: require strand consistency
        # ----------------------------------------------------

        if strict_strand:

            if pattern not in allowed:
                continue

            if pattern == "+-":
                # DEL-like junction:
                # exclude normal inward-facing fragments.
                if not large_insert:
                    continue

            elif pattern == "-+":
                # Tandem duplication-like junction:
                # require genuinely outward-facing reads.
                if not outward:
                    continue

            # ++ and -- already have abnormal orientation.

        # ----------------------------------------------------
        # 2.4 Long-distance intra-SV: no strand restriction
        # ----------------------------------------------------

        else:

            # Exclude normal read pairs.
            if not (same_direction or outward or large_insert):
                continue

        paired_names.add(frag)

    # ========================================================
    # 3. Evaluate split-read evidence
    # ========================================================

    for key, aln_segments in segments.items():

        frag = key[:2]

        if frag in rejected or len(aln_segments) < 2:
            continue

        for a, b in _split_junctions(
            aln_segments,
            max_query_gap,
            max_query_overlap,
            min_sv_length,
        ):

            if any(_junction_patterns(
                a, b,
                c1, c2, p1, p2,
                window, allowed, min_sv_length,
            )):
                split_names.add(frag)
                break

    # ========================================================
    # 4. Aggregate and deduplicate supporting fragments
    # ========================================================

    paired_names -= rejected
    split_names -= rejected
    cigar_names -= rejected

    supporting_names = (
        paired_names | split_names | cigar_names
    )

    if return_details:
        return {
            "n_paired_end_support": len(paired_names),
            "n_split_read_support": len(split_names),
            "n_cigar_deletion_support": len(cigar_names),
            "n_total_support": len(supporting_names),
            "n_rescued_fragments": len(
                (split_names | cigar_names) - paired_names
            ),
            "strict_strand": strict_strand,
        }

    return len(supporting_names)


def count_long_support(
    bam, c1, c2, p1, p2, window,
    min_sv_size=30,
    min_anchor=50,
    *,
    min_mapq=DEFAULT_MIN_MAPQ,
):
    names = set()

    # CIGAR operations consuming reference bases
    # M, D, N, =, X
    ref_ops = {0, 2, 3, 7, 8}
    match_ops = {0, 7, 8}

    def anchor_length(cigar):
        """Calculate aligned bases adjacent to an indel."""
        anchor = 0

        for op, length in cigar:
            if op in match_ops:
                anchor += length

            elif op in (3, 4, 5):
                break

            elif op in (1, 2) and length >= min_sv_size:
                break

        return anchor

    def cigar_support(read):
        """Check whether a CIGAR indel supports the predicted SV."""
        if c1 != c2 or not read.cigartuples:
            return False

        bp1, bp2 = sorted((p1, p2))
        cigar = read.cigartuples
        pos = read.reference_start

        for i, (op, length) in enumerate(cigar):

            if op in (1, 2) and length >= min_sv_size:

                # Deletion: two reference breakpoints
                if op == 2:
                    cut1 = pos
                    cut2 = pos + length

                # Insertion: one reference breakpoint
                else:
                    cut1 = pos
                    cut2 = pos

                # Match both predicted breakpoints
                if (
                    abs(cut1 - bp1) < window
                    and abs(cut2 - bp2) < window
                    and (op != 1 or bp1 == bp2)
                ):
                    left_anchor = anchor_length(
                        reversed(cigar[:i])
                    )
                    right_anchor = anchor_length(
                        cigar[i + 1:]
                    )

                    if min(left_anchor, right_anchor) >= min_anchor:
                        return True

            # Advance reference position
            if op in ref_ops:
                pos += length

        return False

    # Bidirectional search, same as the original version
    for chrom, position, partner, partner_position in (
        (c1, p1, c2, p2),
        (c2, p2, c1, p1),
    ):
        for read in bam.fetch(
            chrom,
            max(int(position - window), 0),
            int(position + window),
        ):
            # Original quality filters
            if (
                read.is_unmapped
                or read.is_secondary
                or read.mapping_quality < min_mapq
            ):
                continue

            if read.query_name in names:
                continue

            # ========================================
            # Evidence 1: SA start/end matching
            # ========================================
            if read.has_tag("SA"):
                for entry in read.get_tag("SA").split(";"):
                    fields = entry.split(",")

                    if len(fields) < 4:
                        continue

                    target, start, _, sa_cigar = fields[:4]

                    if target != partner:
                        continue

                    try:
                        # SA POS: 1-based -> 0-based
                        start = int(start) - 1
                    except ValueError:
                        continue

                    # SA start matching
                    if abs(start - partner_position) < window:
                        names.add(read.query_name)
                        break

                    # Calculate SA reference end
                    tokens = re.findall(
                        r"(\d+)([MIDNSHP=X])",
                        sa_cigar,
                    )

                    if not tokens or "".join(
                        n + op for n, op in tokens
                    ) != sa_cigar:
                        continue

                    ref_length = sum(
                        int(length)
                        for length, op in tokens
                        if op in "MDN=X"
                    )

                    end = start + ref_length

                    # SA end matching
                    if abs(end - partner_position) < window:
                        names.add(read.query_name)
                        break

            # ========================================
            # Evidence 2: CIGAR indel rescue
            # ========================================
            if read.query_name not in names:
                if cigar_support(read):
                    names.add(read.query_name)

    return len(names)


def close_worker():
    if _BAM is not None:
        _BAM.close()


def initialize_worker(path, kind):
    global _BAM, _KIND
    _BAM = pysam.AlignmentFile(path, "rb")
    _KIND = kind
    atexit.register(close_worker)


def count_job(job):

    source_row, c1, c2, p1, p2, window, strand, max_insert, min_mapq = job

    if _KIND == "short":

        count = count_short_support(
            _BAM,
            c1, c2, p1, p2, window,
            strand=strand,
            max_normal_insert=max_insert,
            min_mapq=min_mapq,
        )

    else:

        count = count_long_support(
            _BAM,
            c1, c2, p1, p2, window,
            min_mapq=min_mapq,
        )

    return source_row, count


def count_bam(path, kind, records, workers, *, min_mapq=DEFAULT_MIN_MAPQ):
    if kind not in {"short", "long"}:
        raise ValueError(f"Unknown BAM kind: {kind}")
    with pysam.AlignmentFile(str(path), "rb") as bam:
        if not bam.has_index():
            raise ValueError(f"Missing BAM index: {path}")
        contigs = {name: index for index, name in enumerate(bam.references)}
        for row in records:
            if row["c1"] not in contigs or row["c2"] not in contigs:
                raise ValueError(f"Candidate contig missing from {path}: {row}")
    ordered = sorted(records, key=lambda row: (contigs[row["c1"]], row["p1"], row["p2"]))
    max_insert = (
        MAX_NORMAL_INSERT[path.name]
        if kind == "short"
        else None
    )

    jobs = [
        (
            row["candidate_row"],
            row["c1"],
            row["c2"],
            row["p1"],
            row["p2"],
            row["window_bp"],
            row["strand"],
            max_insert,
            min_mapq,
        )
        for row in ordered
    ]
    values = {}
    with Pool(workers, initializer=initialize_worker, initargs=(str(path), kind)) as pool:
        for source_row, count in pool.imap_unordered(count_job, jobs, chunksize=8):
            values[source_row] = count
            if len(values) % 200 == 0 or len(values) == len(records):
                print(f"{kind}: {path.name}: {len(values)}/{len(records)}", flush=True)
    if len(values) != len(records):
        raise AssertionError(f"Incomplete BAM results: {path}")
    return values


def aggregate_counts(records):
    for row in records:
        row["ont_support_reads"] = row[LONG_BAMS[0]]
        row["hifi_support_reads"] = sum(row[name] for name in LONG_BAMS[1:])
        row["short_support_reads"] = sum(row[name] for name in SHORT_BAMS)
        row["long_support_reads"] = sum(row[name] for name in LONG_BAMS)
        row["total_support_reads"] = row["short_support_reads"] + row["long_support_reads"]
        row["bam_supported"] = int(row["total_support_reads"] >= 2)


def load_candidates(path):
    """Read unmatched predictions and keep the source breakpoint order for joins."""
    records = []
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        for index, row in enumerate(rows, start=1):
            c1, p1, c2, p2 = row["c1"], int(row["p1"]), row["c2"], int(row["p2"])
            resolution = int(row["res_finemapped"])
            swapped = (c1, p1) > (c2, p2)
            first, second = ((c2, p2), (c1, p1)) if swapped else ((c1, p1), (c2, p2))
            window = min(resolution, 0.2 * abs(p2 - p1)) if c1 == c2 else resolution
            if window <= 0:
                raise ValueError(f"Invalid breakpoint window in candidate {index}")
            records.append(dict(
                candidate_row=index, c1=first[0], p1=first[1], c2=second[0], p2=second[1],
                res_finemapped=resolution, window_bp=window, breakpoints_swapped=int(swapped),
                source_c1=c1, source_p1=p1, source_c2=c2, source_p2=p2,
                probability=row["probability"], source_strand=row["strand"],
                strand=normalize_strand(row["strand"], swapped),
            ))
    if not records:
        raise ValueError(f"No predictions in {path}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--bam-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")

    records = load_candidates(args.candidates)
    for kind, names in (("short", SHORT_BAMS), ("long", LONG_BAMS)):
        for name in names:
            counts = count_bam(args.bam_dir / name, kind, records, args.workers)
            for row in records:
                row[name] = counts[row["candidate_row"]]
    aggregate_counts(records)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".read-counts-", dir=args.output.parent) as working:
        staged = Path(working) / args.output.name
        with staged.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(records[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        staged.replace(args.output)
    print(f"Wrote MAPQ {DEFAULT_MIN_MAPQ} read counts for {len(records):,} predictions to {args.output}")


if __name__ == "__main__":
    main()
