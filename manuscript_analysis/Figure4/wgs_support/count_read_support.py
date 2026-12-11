"""Count HCC1954 Figure 4 BAM support with a configurable minimum MAPQ."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from math import ceil
from multiprocessing import Pool
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import pysam


HERE = Path(__file__).resolve().parent
INSERT_TABLE = HERE.parent / "data/inputs/max_normal_insert.tsv"
LONG_CIGAR_PATTERN = re.compile(r"(\d+)([MIDNSHP=X])")

# The local modules provide the input and counting helpers.
sys.path.insert(0, str(HERE))
from support_io import (  # noqa: E402
    BAM_PASS,
    CALIBRATION_MIN_MAPQ,
    FIGURE,
    ROOT,
    default_count_workers,
    library_inputs,
    load_calls,
    load_insert_sizes,
    positive_int,
    sha256,
    write_sv_table,
)
from alignment_evidence import (  # noqa: E402
    AlignmentRecord,
    BreakpointEvidence,
    bam_record,
    mate_record,
)
from short_read_helpers import (  # noqa: E402
    _CIGAR_OPS,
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

DEFAULT_MIN_MAPQ = 20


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
    evidence=None,
):
    """
    Count short-read WGS supporting fragments using:

    1. Paired-end evidence
    2. Split-read evidence
    3. CIGAR deletion evidence

    Breakpoints are zero-based interbase coordinates.
    Assumes a standard FR paired-end WGS library.
    An optional empty evidence dict receives one match per evidence type
    for each counted (read group, read name).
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
    segments = defaultdict(dict)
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
            segments[key][segment] = read if evidence is not None else None

        if read.has_tag("SA"):
            for tagged_segment, alignment in _sa_segments(
                read, min_mapq, include_alignments=evidence is not None,
            ):
                if tagged_segment.aligned >= min_anchor:
                    segments[key].setdefault(tagged_segment, alignment)

        # ----------------------------------------------------
        # 1.3 CIGAR deletion rescue
        # ----------------------------------------------------

        if intra and read.query_alignment_length >= 2 * min_anchor:

            for a, b in _cigar_deletions(
                read, min_anchor, min_sv_length
            ):

                match = next(_junction_patterns(
                    a, b,
                    c1, c2, p1, p2,
                    window, allowed, min_sv_length,
                ), None)
                if match is not None:
                    if evidence is not None and frag not in cigar_names:
                        _, cut1, cut2, _ = match
                        evidence.setdefault(frag, {})["cigar_deletion"] = BreakpointEvidence(
                            bam_record(read, segment), cut1=cut1, cut2=cut2,
                        )
                    cigar_names.add(frag)

    # ========================================================
    # 2. Evaluate paired-end evidence
    # ========================================================

    def accept_pair(frag, read, mate):
        if evidence is not None and frag not in paired_names:
            evidence.setdefault(frag, {})["mate"] = BreakpointEvidence(
                bam_record(read), mate_record(read, mate),
            )
        paired_names.add(frag)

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
            accept_pair(frag, read, mate)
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

        accept_pair(frag, read, mate)

    # ========================================================
    # 3. Evaluate split-read evidence
    # ========================================================

    for key, aln_segments in segments.items():

        frag = key[:2]

        if frag in rejected or len(aln_segments) < 2:
            continue

        for a, b, first, second, _ in _split_junctions(
            aln_segments,
            max_query_gap,
            max_query_overlap,
            min_sv_length,
        ):

            match = next(_junction_patterns(
                a, b,
                c1, c2, p1, p2,
                window, allowed, min_sv_length,
            ), None)
            if match is not None:
                if evidence is not None and frag not in split_names:
                    _, cut1, cut2, swapped = match
                    if swapped:
                        first, second = second, first
                    alignments = []
                    for segment in (first, second):
                        source = aln_segments[segment]
                        alignment = source if isinstance(source, AlignmentRecord) else bam_record(source, segment)
                        alignments.append(alignment)
                    evidence.setdefault(frag, {})["split_read"] = BreakpointEvidence(
                        alignments[0], alignments[1], cut1, cut2,
                    )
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
    if evidence is not None:
        for frag in rejected:
            evidence.pop(frag, None)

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
    evidence=None,
):
    """Count long reads and optionally record the first match per read name."""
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

    def cigar_cuts(read):
        """Return the cuts of the first CIGAR indel supporting the SV."""
        if c1 != c2 or not read.cigartuples:
            return None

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
                        return cut1, cut2

            # Advance reference position
            if op in ref_ops:
                pos += length

        return None

    def local_alignment(read):
        segment = _segment(read.reference_name, read.reference_start, read.is_reverse, read.cigartuples)
        return bam_record(read, segment)

    def collect_sa(read, fields, entry, start, cut, first_anchor):
        target, _, strand, cigar = fields[:4]
        tokens = LONG_CIGAR_PATTERN.findall(cigar)
        segment = None
        if tokens and "".join(n + op for n, op in tokens) == cigar:
            operations = tuple((_CIGAR_OPS[op], int(n)) for n, op in tokens)
            segment = _segment(target, start, strand == "-", operations)
        try:
            mapq = int(fields[4])
        except (IndexError, ValueError):
            mapq = None
        tagged = AlignmentRecord(
            target, start, segment.end if segment else None, strand, mapq, cigar, "SA",
            query_start=segment.qstart if segment else None,
            query_end=segment.qend if segment else None, raw_sa=entry,
        )
        local = local_alignment(read)
        record = (BreakpointEvidence(local, tagged, cut2=cut) if first_anchor
                  else BreakpointEvidence(tagged, local, cut1=cut))
        evidence["", read.query_name] = {"SA": record}

    # Bidirectional search, same as the original version
    for index, (chrom, position, partner, partner_position) in enumerate((
        (c1, p1, c2, p2),
        (c2, p2, c1, p1),
    )):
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
                        if evidence is not None:
                            collect_sa(read, fields, entry, start, start, index == 0)
                        break

                    # Calculate SA reference end
                    tokens = LONG_CIGAR_PATTERN.findall(sa_cigar)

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
                        if evidence is not None:
                            collect_sa(read, fields, entry, start, end, index == 0)
                        break

            # ========================================
            # Evidence 2: CIGAR indel rescue
            # ========================================
            if read.query_name not in names:
                cuts = cigar_cuts(read)
                if cuts is not None:
                    names.add(read.query_name)
                    if evidence is not None:
                        cut1, cut2 = cuts
                        kind = "cigar_insertion" if cut1 == cut2 else "cigar_deletion"
                        evidence["", read.query_name] = {
                            kind: BreakpointEvidence(local_alignment(read), cut1=cut1, cut2=cut2),
                        }

    return len(names)


def normalize_call(call):
    if (call.c1, call.p1) <= (call.c2, call.p2):
        return call
    strand = {"+-": "-+", "-+": "+-"}.get(call.strand, call.strand)
    return replace(call, c1=call.c2, p1=call.p2, c2=call.c1, p2=call.p1, strand=strand)


def count_call(bam, call, insert_limit, min_mapq):
    args = (bam, call.c1, call.c2, call.p1, call.p2, call.window)
    if insert_limit is None:
        count = count_long_support(*args, min_mapq=min_mapq)
    else:
        count = count_short_support(
            *args, strand=call.strand, max_normal_insert=insert_limit, min_mapq=min_mapq,
        )
    return call.source_line, count


_worker_bam = None
_worker_insert_limit = None
_worker_min_mapq = DEFAULT_MIN_MAPQ


def initialize_worker(path, insert_limit, min_mapq):
    global _worker_bam, _worker_insert_limit, _worker_min_mapq
    _worker_bam = pysam.AlignmentFile(path, "rb", require_index=True, threads=1)
    _worker_insert_limit = insert_limit
    _worker_min_mapq = min_mapq


def count_job(call):
    return count_call(_worker_bam, call, _worker_insert_limit, _worker_min_mapq)


def count_library(library, calls, insert_limit, workers, min_mapq):
    print(f"Checking {len(calls)} SVs in {library.name} "
          f"(min_mapq={min_mapq}, max_normal_insert={insert_limit})", flush=True)
    with pysam.AlignmentFile(library.path, "rb", require_index=True) as bam:
        contigs = {name: index for index, name in enumerate(bam.references)}
        missing = {chrom for call in calls for chrom in (call.c1, call.c2)} - contigs.keys()
        if missing:
            raise ValueError(f"Chromosomes missing from {library.path}: {sorted(missing)}")
        ordered = sorted(calls, key=lambda call: (contigs[call.c1], call.p1, call.p2))
        if workers == 1 or len(ordered) == 1:
            return dict(count_call(bam, call, insert_limit, min_mapq) for call in ordered)

    values = {}
    with Pool(min(workers, len(ordered)), initializer=initialize_worker,
              initargs=(library.path, insert_limit, min_mapq)) as pool:
        for source_line, count in pool.imap_unordered(count_job, ordered, chunksize=8):
            values[source_line] = count
            if len(values) % 100 == 0:
                print(f"  {len(values)}/{len(ordered)} checked", flush=True)
    return values


def run_count(args):
    label = "hic_unique" if args.cohort == "hic-only" else "all_ice"
    min_mapq = args.min_mapq
    default_output = "results" if args.cohort == "hic-only" else "results.all"
    output = args.output_dir or ROOT / "outputs" / f"{default_output}.mapq{min_mapq}"
    if output.exists():
        raise FileExistsError(f"Choose a new --output-dir: {output} already exists")

    figure = json.loads((FIGURE / "summary.json").read_text(encoding="utf-8"))
    libraries = library_inputs(figure)
    raw_header, source_calls, inputs = load_calls(figure, args.cohort, args.source_line)
    calls = [normalize_call(call) for call in source_calls]
    insert_table_sha256 = sha256(args.insert_size_table)
    insert_sizes = load_insert_sizes(args.insert_size_table, libraries)
    counts = {call.source_line: {} for call in calls}
    bam_metadata = {}
    for library in libraries:
        size, mtime = library.fingerprint()
        insert_limit = insert_sizes[library.name] if library.short else None
        values = count_library(library, calls, insert_limit, args.workers, min_mapq)
        if values.keys() != counts.keys():
            raise ValueError(f"Incomplete SV counts for {library.path}")
        for source_line, count in values.items():
            counts[source_line][library.name] = count
        bam_metadata[library.name] = {
            "path": str(library.path.relative_to(ROOT)), "size_bytes": size,
            "mtime_ns": mtime, "platform": "short" if library.short else "long",
        }
        print(f"  {len(values)}/{len(calls)} checked, {sum(values.values()):,} support keys", flush=True)

    for library in libraries:
        metadata = bam_metadata[library.name]
        if library.fingerprint() != (metadata["size_bytes"], metadata["mtime_ns"]):
            raise ValueError(f"BAM changed during counting: {library.path}")
    if sha256(args.insert_size_table) != insert_table_sha256:
        raise ValueError(f"Calibration table changed during counting: {args.insert_size_table}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wgs-support-", dir=output.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        summary = write_sv_table(stage / f"{label}.sv_records.tsv", raw_header, calls, libraries, counts)
        summary.update({
            "cohort": args.cohort,
            "min_mapq": min_mapq,
            "selected_source_lines": args.source_line,
            "n_svs": len(calls),
            "support_keys_per_bam": {name: sum(row[name] for row in counts.values()) for name in bam_metadata},
            "bams": bam_metadata,
            "inputs_sha256": inputs,
            "methods": {
                "source": "wgs_support/count_read_support.py",
                "source_version": "1128",
                "counter_sha256": sha256(Path(__file__)),
                "short_helpers_sha256": sha256(HERE / "short_read_helpers.py"),
                "common_helpers_sha256": sha256(HERE / "support_io.py"),
                "evidence_helpers_sha256": sha256(HERE / "alignment_evidence.py"),
                "short_pair": "Anchor overlaps breakpoint 1 window; mate start is < window from breakpoint 2. "
                              "Intra pairs require strand consistency when span - 2 * window <= max_normal_insert, "
                              "and are screened for abnormal orientation or insert size.",
                "short_split_or_deletion": "Both cuts within <= window; intra strand must match. "
                                           "Minimum 20 bp anchors and 10 bp SV length.",
                "short_filters": "Filter duplicate and QC-failed records and secondary alignments. "
                                 f"Require {min_mapq} <= MAPQ < 255. "
                                 "Check mate MAPQ when the primary record or MQ tag is available.",
                "long_evidence": "Bidirectional SA start/end within < window or CIGAR indel within < window "
                                 "(minimum 30 bp indel and 50 bp anchors).",
                "long_filters": f"Mapped, non-secondary local alignments with MAPQ >= {min_mapq}.",
            },
            "window": {"inter": "res_finemapped", "intra": "min(res_finemapped, floor(span / 5))"},
            "breakpoint_order": "Lexicographic (chromosome, position); reverse strand signs if breakends swap",
            "coordinate_convention": "0-based interbase",
            "counting_units": {"short": ["RG", "QNAME"], "long": ["QNAME"]},
            "max_normal_insert": insert_sizes,
            "insert_size_table": {
                "path": str(args.insert_size_table.resolve()),
                "sha256": insert_table_sha256,
                "min_mapq": CALIBRATION_MIN_MAPQ,
            },
            "bam_pass": BAM_PASS,
        })
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(f"Wrote {len(calls)} SVs to {output}", flush=True)


def parse_min_mapq(value):
    score = int(value)
    if not 0 <= score <= 255:
        raise argparse.ArgumentTypeError("expected an integer between 0 and 255")
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("hic-only", "all"), default="hic-only",
                        help="388 Hi-C unique calls (default), or all 1,029 retained ICE calls.")
    parser.add_argument("--min-mapq", metavar="N", type=parse_min_mapq, default=DEFAULT_MIN_MAPQ,
                        help="Inclusive minimum MAPQ for BAM support counting (default: %(default)s).")
    parser.add_argument("--insert-size-table", type=Path, default=INSERT_TABLE,
                        help="Calibrated insert-size TSV (default: data/inputs/max_normal_insert.tsv).")
    parser.add_argument("--workers", type=positive_int, default=min(4, default_count_workers()),
                        help="Worker processes (default: up to 4).")
    parser.add_argument("--output-dir", type=Path,
                        help="New results directory (default: results.mapqN or results.all.mapqN).")
    parser.add_argument("--source-line", type=positive_int, nargs="+",
                        help="Only query these filtered ICE line numbers, including the header in the numbering.")
    args = parser.parse_args()
    if args.source_line and args.output_dir is None:
        parser.error("--source-line requires a separate --output-dir")
    run_count(args)


if __name__ == "__main__":
    main()
