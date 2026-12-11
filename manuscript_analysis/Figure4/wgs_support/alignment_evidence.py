"""Alignment records for WGS read support evidence."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AlignmentRecord:
    chrom: str
    start: int
    end: int | None
    strand: str
    mapq: int | None
    cigar: str | None
    source: str
    flag: int | None = None
    query_start: int | None = None
    query_end: int | None = None
    raw_sa: str | None = None


@dataclass(frozen=True)
class BreakpointEvidence:
    bp1: AlignmentRecord
    bp2: AlignmentRecord | None = None
    cut1: int | None = None
    cut2: int | None = None


def bam_record(read, segment=None):
    return AlignmentRecord(
        read.reference_name, read.reference_start, read.reference_end,
        "-" if read.is_reverse else "+", read.mapping_quality, read.cigarstring, "BAM",
        flag=read.flag, query_start=segment.qstart if segment else None,
        query_end=segment.qend if segment else None,
        raw_sa=read.get_tag("SA") if read.has_tag("SA") else None,
    )


def mate_record(read, mate):
    if mate is not None:
        return bam_record(mate)
    return AlignmentRecord(
        read.next_reference_name, read.next_reference_start, None,
        "-" if read.mate_is_reverse else "+",
        read.get_tag("MQ") if read.has_tag("MQ") else None,
        read.get_tag("MC") if read.has_tag("MC") else None, "mate_fields",
    )


def sa_record(entry, segment, mapq, cigar):
    return AlignmentRecord(
        segment.chrom, segment.start, segment.end, '-' if segment.reverse else '+', mapq, cigar, 'SA',
        query_start=segment.qstart, query_end=segment.qend, raw_sa=entry,
    )
