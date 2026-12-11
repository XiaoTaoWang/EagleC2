#!/usr/bin/env python3
"""Draw the long reads supporting one SV breakpoint pair as an SVG."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET


SA_CIGAR_PATTERN = re.compile(r"(\d+)([MIDNSHP=X])")
MATCH_OPS = {0, 7, 8}
REFERENCE_OPS = MATCH_OPS | {2, 3}
MIN_INDEL_BP = 30
MIN_ANCHOR_BP = 50

READ_WIDTH_MM = 35
READ_HEIGHT_MM = 8
ROW_GAP_FRACTION = 0.12
SIDE_COLORS = ("#5086AF", "#CF9E71")
SVG_NS = "http://www.w3.org/2000/svg"


@dataclass(frozen=True)
class ReferenceSpan:
    start: int
    end: int

    @property
    def length(self):
        return self.end - self.start


@dataclass(frozen=True)
class PassRead:
    name: str
    left: ReferenceSpan
    right: ReferenceSpan


def matching_sa_span(read, chrom, position, window_bp):
    if not read.has_tag("SA"):
        return None
    tag = read.get_tag("SA")
    if not isinstance(tag, str):
        return None

    for entry in tag.split(";"):
        fields = entry.split(",")
        if len(fields) < 4 or fields[0] != chrom:
            continue
        try:
            start = int(fields[1]) - 1  # SAM SA positions are 1-based.
        except ValueError:
            continue
        if start < 0:
            continue

        cigar = fields[3]
        tokens = SA_CIGAR_PATTERN.findall(cigar)
        if "".join(length + op for length, op in tokens) != cigar:
            continue
        end = start + sum(int(length) for length, op in tokens if op in "MDN=X")
        if end > start and min(abs(start - position), abs(end - position)) < window_bp:
            return ReferenceSpan(start, end)

    return None


def anchor_length(cigar):
    """Count aligned bases next to an indel using the 1128 anchor rule."""
    length = 0
    for op, bases in cigar:
        if op in MATCH_OPS:
            length += bases
        elif op in (3, 4, 5) or (op in (1, 2) and bases >= MIN_INDEL_BP):
            break
    return length


def matching_indel_cuts(cigar, start, first_position, second_position, window_bp):
    position = start
    for index, (op, length) in enumerate(cigar):
        if op in (1, 2) and length >= MIN_INDEL_BP:
            end = position + length if op == 2 else position
            if (
                abs(position - first_position) < window_bp
                and abs(end - second_position) < window_bp
                and (op == 2 or first_position == second_position)
                and anchor_length(reversed(cigar[:index])) >= MIN_ANCHOR_BP
                and anchor_length(cigar[index + 1:]) >= MIN_ANCHOR_BP
            ):
                return position, end
        if op in REFERENCE_OPS:
            position += length
    return None


def find_supporting_reads(bam, breakpoints, window_bp, min_mapq):
    """Find the first drawable BAM-pass 1128 hit per read name."""
    # Search in the 1128 counter's order and display in the input order.
    ordered = tuple(sorted(breakpoints))
    reverse_display = breakpoints[0] != ordered[0]
    reference_lengths = dict(zip(bam.references, bam.lengths))
    for chrom, position in ordered:
        if chrom not in reference_lengths:
            raise ValueError(f"Reference {chrom!r} is absent from the BAM header.")
        if position > reference_lengths[chrom]:
            raise ValueError(
                f"Breakpoint {chrom}:{position} exceeds the reference length "
                f"of {reference_lengths[chrom]} bp."
            )

    reads = []
    seen = set()
    for side, (chrom, position) in enumerate(ordered):
        partner, partner_position = ordered[1 - side]
        start = max(0, position - window_bp)
        stop = min(reference_lengths[chrom], position + window_bp)
        for read in bam.fetch(chrom, start, stop):
            name = read.query_name
            if (
                read.is_unmapped
                or read.is_secondary
                or read.mapping_quality < min_mapq
                or name is None
                or name in seen
            ):
                continue

            end = read.reference_end
            if end is None or end <= read.reference_start:
                continue

            tagged_span = matching_sa_span(read, partner, partner_position, window_bp)
            if tagged_span is not None:
                local_span = ReferenceSpan(read.reference_start, end)
                spans = (local_span, tagged_span) if side == 0 else (tagged_span, local_span)
            elif chrom == partner and read.cigartuples:
                cuts = matching_indel_cuts(
                    read.cigartuples, read.reference_start, ordered[0][1], ordered[1][1], window_bp,
                )
                if cuts is None:
                    continue
                spans = (ReferenceSpan(read.reference_start, cuts[0]), ReferenceSpan(cuts[1], end))
            else:
                continue

            if reverse_display:
                spans = spans[::-1]
            reads.append(PassRead(name, *spans))
            seen.add(name)

    return reads


def length_axis(max_span):
    target = max(1, max_span / 3)
    base = 10 ** int(math.floor(math.log10(target)))
    step = next(multiple * base for multiple in (1, 2, 5, 10) if multiple * base >= target)
    limit = ((max_span + step - 1) // step) * step
    return limit, range(step, limit + 1, step)


def number(value):
    return f"{value:.10g}"


def add_text(parent, label, x, y, size, anchor="middle", color="#222222",
             *, max_width=None, font_family="Helvetica"):
    if max_width is not None:
        size = min(size, max_width / (0.64 * max(len(label), 1)))
    ET.SubElement(parent, "text", {
        "x": number(x), "y": number(y), "font-size": number(size), "text-anchor": anchor,
        "fill": color, "font-family": font_family,
    }).text = label


def add_line(parent, x1, y1, x2, y2, color, width):
    ET.SubElement(parent, "line", {
        "x1": number(x1), "y1": number(y1), "x2": number(x2), "y2": number(y2),
        "fill": "none", "stroke": color, "stroke-width": number(width),
    })


def add_read_bar(parent, left, top, right, bottom, color):
    # Use page coordinates for editable paths in vector graphics editors.
    corners = ((left, top), (right, top), (right, bottom), (left, bottom))
    path = "M " + " L ".join(f"{number(x)} {number(y)}" for x, y in corners) + " Z"
    ET.SubElement(parent, "path", {"class": "read", "fill": color, "d": path})


def add_length_axes(root, x, y, scales):
    axis = ET.SubElement(root, "g", {"id": "length-axes"})
    ET.SubElement(axis, "desc").text = f"{READ_WIDTH_MM} × 7 mm"
    half_width = READ_WIDTH_MM / 2
    center = x + half_width
    axis_font = min(1.5, half_width / 10)
    for side, ((limit, ticks), color) in enumerate(zip(scales, SIDE_COLORS)):
        panel_x = x + side * half_width
        add_line(axis, panel_x, y + 3.2, panel_x + half_width, y + 3.2, color, 0.27)
        direction = -1 if side == 0 else 1
        for length in ticks:
            tick_x = center + direction * half_width * length / limit
            add_line(axis, tick_x, y + 3.2, tick_x, y + 4.25, "#000000", 0.09)
            label = f"{length / 1000:g}"
            half_text = len(label) * axis_font * 0.32
            label_x = max(panel_x + half_text, min(tick_x, panel_x + half_width - half_text))
            add_text(axis, label, label_x, y + 6.1, axis_font)
    add_line(axis, center, y + 3.2, center, y + 4.25, "#000000", 0.09)
    add_text(axis, "0", center, y + 6.1, axis_font)


def render_svg(bam_name, breakpoints, reads):
    read_x, read_y = 1.5, 5.5
    width, height = READ_WIDTH_MM + 3, READ_HEIGHT_MM + 14.1
    half_width = READ_WIDTH_MM / 2
    center = read_x + half_width
    left_scale = length_axis(max((read.left.length for read in reads), default=0))
    right_scale = length_axis(max((read.right.length for read in reads), default=0))
    read_count = f"{len(reads)} BAM-pass reads"
    end_labels = [f"{chrom}:{position}" for chrom, position in breakpoints]
    font_family = "Helvetica,Arial,sans-serif"

    root = ET.Element("svg", {
        "xmlns": SVG_NS, "version": "1.1", "width": f"{number(width)}mm",
        "height": f"{number(height)}mm", "viewBox": f"0 0 {number(width)} {number(height)}",
    })
    ET.SubElement(root, "title").text = " · ".join((*end_labels, bam_name, read_count))
    ET.SubElement(root, "desc").text = (
        "One row per BAM-pass read. Both BAM reference spans are aligned to the center for display. "
        "The left and right axes have independent length scales in kb."
    )
    suffix = "_merged.sorted.bam"
    label = bam_name[:-len(suffix)] if bam_name.endswith(suffix) else Path(bam_name).stem
    add_text(root, label, read_x, 2.6, 2.15, "start",
             max_width=READ_WIDTH_MM * 0.54, font_family=font_family)
    add_text(root, read_count, read_x + READ_WIDTH_MM, 2.6, 2.15, "end",
             max_width=READ_WIDTH_MM * 0.44, font_family=font_family)
    for side, (label, color) in enumerate(zip(end_labels, SIDE_COLORS)):
        add_text(root, label, read_x + READ_WIDTH_MM * side, 4.7, 1.6,
                 "start" if side == 0 else "end", color, max_width=half_width, font_family=font_family)

    pileup = ET.SubElement(root, "g", {"id": "bam-pass-reads"})
    ET.SubElement(pileup, "desc").text = f"{READ_WIDTH_MM} × {READ_HEIGHT_MM} mm"
    ordered = sorted(reads, key=lambda read: (
        read.left.start, read.left.end, read.right.start, read.right.end, read.name,
    ))
    pitch = READ_HEIGHT_MM / len(reads) if reads else 0
    thickness = pitch * (1 - ROW_GAP_FRACTION)
    for index, read in enumerate(ordered):
        y = read_y + (index + 0.5) * pitch - thickness / 2
        left = center - half_width * read.left.length / left_scale[0]
        right = center + half_width * read.right.length / right_scale[0]
        add_read_bar(pileup, left, y, center, y + thickness, SIDE_COLORS[0])
        add_read_bar(pileup, center, y, right, y + thickness, SIDE_COLORS[1])
    add_line(pileup, center, read_y, center, read_y + READ_HEIGHT_MM, "#000000", 0.12)

    axis_y = read_y + READ_HEIGHT_MM + 0.6
    add_text(root, "Aligned span from center (kb)", width / 2, read_y + READ_HEIGHT_MM + 2.1,
             1.35, max_width=READ_WIDTH_MM, font_family=font_family)
    add_length_axes(root, read_x, axis_y, (left_scale, right_scale))
    return root


def write_svg(root, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".svviz-nanopore-", dir=output.parent) as directory:
        staged = Path(directory) / output.name
        ET.ElementTree(root).write(staged, encoding="utf-8", xml_declaration=True)
        staged.replace(output)


def parse_breakpoint(value):
    chrom, _, position_text = value.rpartition(":")
    try:
        position = int(position_text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected CHR:POS with a nonnegative integer position") from None
    if not chrom or position < 0:
        raise argparse.ArgumentTypeError("expected CHR:POS with a nonnegative integer position")
    return chrom, position


def parse_window(value):
    window = int(value)
    if window <= 0:
        raise argparse.ArgumentTypeError("expected a positive window in bp")
    return window


def parse_min_mapq(value):
    score = int(value)
    if not 0 <= score <= 255:
        raise argparse.ArgumentTypeError("expected a MAPQ between 0 and 255")
    return score


def default_output(breakpoints):
    name = "_".join(f"{chrom}_{position}" for chrom, position in breakpoints)
    return Path(re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("breakpoint1", type=parse_breakpoint, metavar="BP1",
                        help="Left breakpoint as CHR:POS, using a 0-based cut coordinate.")
    parser.add_argument("breakpoint2", type=parse_breakpoint, metavar="BP2",
                        help="Right breakpoint as CHR:POS, using a 0-based cut coordinate.")
    parser.add_argument("bam", type=Path, metavar="BAM",
                        help="Coordinate-sorted long-read BAM with a BAI or CSI index.")
    parser.add_argument("--window-bp", type=parse_window, required=True, metavar="BP",
                        help="Search radius in bases on either side of each breakpoint.")
    parser.add_argument("--min-mapq", type=parse_min_mapq, default=1, metavar="N",
                        help="Inclusive minimum MAPQ for local alignments (default: %(default)s).")
    parser.add_argument("-o", "--output", type=Path, metavar="SVG",
                        help="Output SVG path (default: CHR1_POS1_CHR2_POS2.svg).")
    args = parser.parse_args()

    breakpoints = args.breakpoint1, args.breakpoint2
    output = args.output if args.output is not None else default_output(breakpoints)
    if output.suffix.lower() != ".svg":
        parser.error("the output path must end in .svg")

    try:
        import pysam
    except ImportError as error:
        parser.error(f"{error}. Use a Python environment with pysam installed.")

    try:
        with pysam.AlignmentFile(str(args.bam), "rb", require_index=True) as bam:
            if not bam.is_bam:
                raise ValueError(f"Expected a BAM file at {args.bam}.")
            reads = find_supporting_reads(bam, breakpoints, args.window_bp, args.min_mapq)
        write_svg(render_svg(args.bam.name, breakpoints, reads), output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{output} ({len(reads)} BAM-pass reads)")


if __name__ == "__main__":
    main()
