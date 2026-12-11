"""Read the bundled Figure 4 inputs and export per-SV BAM support counts."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGURE = ROOT / "data/inputs"
BAM_DIR = ROOT / "data/raw"

# The saved normal insert sizes were calibrated at this threshold.
CALIBRATION_MIN_MAPQ = 20


BAM_PASS = 2


STRANDS = ("++", "+-", "-+", "--", "++/--", "+-/-+")


CALL_FIELDS = ("ice_filtered_line", "ice_unfiltered_line")


WINDOW_FIELDS = ("c1", "p1", "c2", "p2", "res_finemapped", "strand", "window_bp")


@dataclass(frozen=True)
class Library:
    path: Path
    short: bool

    @property
    def name(self):
        return self.path.name

    def fingerprint(self):
        stat = self.path.stat()
        return stat.st_size, stat.st_mtime_ns


@dataclass(frozen=True)
class Call:
    source_line: int
    unfiltered_line: int
    raw_fields: tuple[str, ...]
    c1: str
    p1: int
    c2: str
    p2: int
    resolution: int
    strand: str
    old_total: int

    @property
    def window(self):
        if self.c1 == self.c2:
            return min(self.resolution, abs(self.p1 - self.p2) // 5)
        return self.resolution

    def identifiers(self):
        return self.source_line, self.unfiltered_line

    def window_values(self):
        return self.c1, self.p1, self.c2, self.p2, self.resolution, self.strand, self.window


def read_tsv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def library_inputs(figure):
    policy = figure["read_support_policy"]
    short = policy["active_short_bams"]
    long = policy["active_long_bams"]
    names = short + long
    if (len(names) != policy["active_bam_count"] or len(set(names)) != len(names)
            or set(names) & set(policy["excluded_bams"])):
        raise ValueError("Invalid BAM list in the Figure 4 read-support policy")
    return [Library(BAM_DIR / name, name in short) for name in names]


def load_insert_sizes(path, libraries):
    if path is None:
        return {}
    rows = read_tsv(path)
    by_name = {r["bam"]: r for r in rows}
    short = {library.name: library for library in libraries if library.short}
    if len(rows) != len(by_name) or by_name.keys() != short.keys():
        raise ValueError(f"Expected one calibration for each active short-read BAM in {path}")
    sizes = {}
    for name, row in by_name.items():
        fingerprint = (int(row["bam_size_bytes"]), int(row["bam_mtime_ns"]))
        value = int(row["max_normal_insert"])
        if (short[name].fingerprint() != fingerprint or int(row["min_mapq"]) != CALIBRATION_MIN_MAPQ
                or row["quantile"] != "0.995" or int(row["n_proper_pairs"]) <= 0 or value <= 0):
            raise ValueError(f"Calibration for {name} does not match the BAM and counting policy")
        sizes[name] = value
    return sizes


def load_calls(figure, cohort, selected):
    if cohort == "hic-only":
        cohort_path = FIGURE / "hic_only.tsv"
        expected = figure["hic_only"]
    else:
        cohort_path = FIGURE / "sv_groups.all.tsv"
        expected = figure["retained_rows"]
    cohort_rows = read_tsv(cohort_path)
    by_line = {int(r["source_line"]): r for r in cohort_rows}
    if len(by_line) != len(cohort_rows) or len(by_line) != expected:
        raise ValueError(f"Unexpected ICE source line count in {cohort_path}")
    if cohort == "hic-only" and any(r["venn_region"] != "001" or r["full_caller_match"] != "none" for r in cohort_rows):
        raise ValueError(f"Unexpected reference overlap in {cohort_path}")

    requested = set(selected) if selected else set(by_line)
    if missing := sorted(requested - by_line.keys()):
        raise ValueError(f"Filtered ICE lines absent from the selected cohort: {missing}")
    filtered_path = ROOT / figure["prediction"]["path"]
    if sha256(filtered_path) != figure["prediction"]["sha256"]:
        raise ValueError(f"Filtered ICE file differs from the manifest: {filtered_path}")
    raw_path = filtered_path.with_name(filtered_path.name.removesuffix(".filtered.txt") + ".txt")
    filtered = filtered_path.read_text(encoding="utf-8").splitlines()
    raw = raw_path.read_text(encoding="utf-8").splitlines()
    if sha256(raw_path) != figure["prediction"]["unfiltered_sha256"]:
        raise ValueError(f"Unfiltered ICE file differs from the manifest: {raw_path}")
    if raw[0] != filtered[0]:
        raise ValueError("Unfiltered and filtered ICE headers differ")
    raw_header = filtered[0].split("\t")
    raw_index = defaultdict(list)
    for line, record in enumerate(raw[1:], start=2):
        raw_index[record].append(line)

    calls = []
    for line in sorted(requested):
        stored = by_line[line]
        if not 2 <= line <= len(filtered) or len(raw_index[filtered[line - 1]]) != 1:
            raise ValueError(f"Expected one exact unfiltered match at ICE line {line}")
        record = filtered[line - 1]
        unfiltered_line = raw_index[record][0]
        if unfiltered_line != int(stored["ice_unfiltered_line"]):
            raise ValueError(f"Unfiltered ICE line differs from the cohort at line {line}")
        values = tuple(record.split("\t"))
        if len(values) != len(raw_header):
            raise ValueError(f"Unexpected number of ICE fields at line {line}")
        fields = dict(zip(raw_header, values))
        c1, c2 = fields["chrom1"], fields["chrom2"]
        p1, p2 = int(fields["pos1"]), int(fields["pos2"])
        resolution = int(fields["fine-mapped resolution"])
        strand = max(STRANDS, key=lambda name: float(fields[name]))
        old_ends = ((stored["c1"], int(stored["p1"])), (stored["c2"], int(stored["p2"])))
        if (tuple(sorted(((c1, p1), (c2, p2)))) != old_ends
                or resolution != int(stored["res_finemapped"]) or strand != stored["strand"]):
            raise ValueError(f"ICE and cohort coordinates, resolution or strand differ at line {line}")
        calls.append(Call(line, unfiltered_line, values, c1, p1, c2, p2, resolution, strand,
                          int(stored["total_support_reads"])))
    inputs = {str(p.relative_to(ROOT)): sha256(p) for p in (cohort_path, filtered_path, raw_path)}
    return raw_header, calls, inputs


def write_sv_table(path, raw_header, calls, libraries, counts):
    support = Counter()
    transitions = Counter()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow((
            *CALL_FIELDS, *raw_header, *WINDOW_FIELDS, *(library.name for library in libraries),
            "short_support_reads", "long_support_reads", "total_support_reads", "bam_supported",
            "old_total_support_reads", "old_bam_supported", "support_delta",
        ))
        for call in calls:
            by_bam = counts[call.source_line]
            total = sum(by_bam.values())
            short = sum(by_bam[library.name] for library in libraries if library.short)
            support[min(total, BAM_PASS)] += 1
            transitions[min(call.old_total, BAM_PASS), min(total, BAM_PASS)] += 1
            writer.writerow((
                *call.identifiers(), *call.raw_fields, *call.window_values(),
                *(by_bam[library.name] for library in libraries), short, total - short, total,
                total >= BAM_PASS, call.old_total, call.old_total >= BAM_PASS, total - call.old_total,
            ))
    labels = ("0", "1", ">=2")
    return {
        "support_sv_counts": {state: support[i] for i, state in enumerate(labels)},
        "old_to_new_sv_counts": {old: {new: transitions[i, j] for j, new in enumerate(labels)}
                                 for i, old in enumerate(labels)},
    }


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def default_count_workers():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    allocation = os.environ.get("SLURM_CPUS_PER_TASK", "")
    if allocation.isdigit() and int(allocation) > 0:
        cpus = min(cpus, int(allocation))
    return min(24, cpus)
