"""CIGAR and junction helpers for short-read evidence."""

from dataclasses import dataclass
from itertools import combinations, takewhile
import re

from alignment_evidence import sa_record

_SIGNS = frozenset(("++", "+-", "-+", "--"))


_CIGAR_OPS = {op: i for i, op in enumerate("MIDNSHP=X")}


_CIGAR_PATTERN = re.compile(r"([1-9][0-9]*)([MIDNSHP=X])")


_MATCH = frozenset((0, 7, 8))


_REFERENCE = _MATCH | {2, 3}


_QUERY = _MATCH | {1, 4, 5}


_CLIP = frozenset((4, 5))


@dataclass(frozen=True)
class _Segment:
    chrom: str
    start: int
    end: int
    reverse: bool
    qstart: int
    qend: int
    qlength: int
    aligned: int


def _segment(chrom, start, reverse, cigar):
    if not cigar:
        return None
    qlength = sum(length for op, length in cigar if op in _QUERY)
    left_clip = sum(length for op, length in takewhile(
        lambda item: item[0] in _CLIP, cigar
    ))
    right_clip = sum(length for op, length in takewhile(
        lambda item: item[0] in _CLIP, reversed(cigar)
    ))
    if reverse:
        left_clip, right_clip = right_clip, left_clip
    end = start + sum(length for op, length in cigar if op in _REFERENCE)
    aligned = sum(length for op, length in cigar if op in _MATCH)
    return _Segment(chrom, start, end, reverse, left_clip,
                    qlength - right_clip, qlength, aligned)


def _sa_segments(read, min_mapq, include_alignments):
    if not read.has_tag("SA"):
        return
    for entry in read.get_tag("SA").rstrip(";").split(";"):
        try:
            chrom, pos, strand, cigar_text, mapq, _ = entry.split(",")
            start = int(pos) - 1
            quality = int(mapq)
        except ValueError:
            continue
        if start < 0 or strand not in ("+", "-") or not min_mapq <= quality < 255:
            continue
        tokens = _CIGAR_PATTERN.findall(cigar_text)
        if "".join(n + op for n, op in tokens) != cigar_text:
            continue
        cigar = tuple((_CIGAR_OPS[op], int(n)) for n, op in tokens)
        segment = _segment(chrom, start, strand == "-", cigar)
        if segment is not None:
            record = sa_record(entry, segment, quality, cigar_text) if include_alignments else None
            yield segment, record


def _record_key(read):
    rg = read.get_tag("RG") if read.has_tag("RG") else ""
    end = 1 if read.is_read1 else 2 if read.is_read2 else 0
    return rg, read.query_name, end


def _fetch_regions(c1, c2, p1, p2, reach, bam):
    regions = []
    for chrom, pos in sorted(((c1, p1), (c2, p2))):
        length = bam.get_reference_length(chrom)
        # Include alignments abutting a cut from either side.
        start, end = max(0, pos - reach - 1), min(length, pos + reach + 1)
        if regions and regions[-1][0] == chrom and start <= regions[-1][2]:
            _, prev_start, prev_end = regions.pop()
            start, end = prev_start, max(prev_end, end)
        regions.append((chrom, start, end))
    for chrom, start, end in regions:
        yield from bam.fetch(chrom, start, end)


def _matches_flank(chrom, cut, target_chrom, target, other_target, window):
    return (chrom == target_chrom and abs(cut - target) <= window
            and (other_target is None or abs(cut - target) <= abs(cut - other_target)))


def _junction_patterns(first, second, c1, c2, p1, p2, window, allowed, min_sv_length):
    # Each end is a (chromosome, interbase coordinate, retained-side sign).
    if c1 == c2 and abs(first[1] - second[1]) < min_sv_length:
        return
    for swapped, (a, b) in enumerate(((first, second), (second, first))):
        if (_matches_flank(a[0], a[1], c1, p1, p2 if c1 == c2 else None, window)
                and _matches_flank(b[0], b[1], c2, p2, p1 if c1 == c2 else None, window)):
            pattern = a[2] + b[2]
            if pattern in allowed:
                yield pattern, a[1], b[1], swapped


def _split_junctions(segments, max_query_gap, max_query_overlap, min_sv_length):
    # qstart/qend refer to the same original sequencing direction for both strands.
    ordered = sorted(segments, key=lambda s: (s.qstart, s.qend))
    for first, second in combinations(ordered, 2):
        gap = second.qstart - first.qend
        if (first.qlength != second.qlength or first.qstart >= second.qstart
                or first.qend >= second.qend or not -max_query_overlap <= gap <= max_query_gap):
            continue
        # Another aligned piece between these pieces separates their junctions.
        if any(s.qstart >= first.qend and s.qend <= second.qstart for s in ordered):
            continue
        exit_cut = first.start if first.reverse else first.end
        entry_cut = second.end if second.reverse else second.start
        if first.chrom == second.chrom and first.reverse == second.reverse:
            ref_gap = (entry_cut - exit_cut) * (-1 if first.reverse else 1)
            if abs(ref_gap - gap) < min_sv_length:
                continue
        yield ((first.chrom, exit_cut, "-" if first.reverse else "+"),
               (second.chrom, entry_cut, "+" if second.reverse else "-"),
               first, second, gap)


def _cigar_deletions(read, min_anchor, min_sv_length):
    cigar = read.cigartuples
    cursor = read.reference_start
    for i, (op, length) in enumerate(cigar):
        if op == 2 and length >= min_sv_length:
            # Adjacent =/X blocks are a continuous anchor. Permit small indels
            # within each anchor, but stop at another SV-sized gap or a clip.
            def anchor(operations):
                nearby = takewhile(
                    lambda item: item[0] in _MATCH
                    or (item[0] in (1, 2) and item[1] < min_sv_length),
                    operations,
                )
                return sum(n for code, n in nearby if code in _MATCH)
            if min(anchor(reversed(cigar[:i])), anchor(cigar[i + 1:])) >= min_anchor:
                yield ((read.reference_name, cursor, "+"),
                       (read.reference_name, cursor + length, "-"))
        if op in _REFERENCE:
            cursor += length
