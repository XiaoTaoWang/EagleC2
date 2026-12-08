"""Raw and balanced trans CSR loading for sorted symmetric-upper Coolers."""
import operator
import time

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix


@njit(cache=True, nogil=True)
def _select_rows(offsets, columns, values, r0, r1, row_lo, col_lo,
                 col_hi, indptr, out_col, out_data):
    origin = offsets[r0]
    used = 0
    base = indptr[r0]
    for row in range(r0, r1):
        previous = -1
        for p in range(offsets[row] - origin, offsets[row + 1] - origin):
            column = columns[p]
            if column < row_lo + row or column <= previous:
                raise ValueError('Expected unique sorted symmetric-upper pixels')
            previous = column
            if col_lo <= column < col_hi:
                out_col[used] = column - col_lo
                out_data[used] = values[p]
                used += 1
        indptr[row + 1] = base + used
    return used


def read_trans_csr(clr, chrom1, chrom2, balance=False, *,
                   divisive_weights=None, chunk_pixels=4_000_000,
                   metrics=None, progress=None):
    """Read a disjoint chromosome pair without COO or Python row iteration.

    Read the earlier chromosome's stored rows in bounded, whole-row chunks.
    Retain only the requested column range. Raw preserves count dtype;
    balancing uses NumPy's exact Cooler operation order and dtype promotion:
    (row_weight * column_weight) * count. Zeros and nonfinite values stay
    stored. Reverse queries transpose the completed CSR.
    Input must be a valid Cooler with sorted unique symmetric-upper pixels.
    A single row can exceed chunk_pixels. No on-disk matrix cache is used.
    """
    chunk_pixels = operator.index(chunk_pixels)
    if chunk_pixels <= 0:
        raise ValueError('chunk_pixels must be positive')
    a0, a1 = map(int, clr.extent(chrom1))
    b0, b1 = map(int, clr.extent(chrom2))
    reverse = a0 > b0
    row_lo, row_hi, col_lo, col_hi = (b0, b1, a0, a1) if reverse else (a0, a1, b0, b1)
    if row_hi > col_lo or chrom1 == chrom2:
        raise ValueError('read_trans_csr requires disjoint chromosome ranges')
    nr, nc = row_hi - row_lo, col_hi - col_lo
    metrics = {} if metrics is None else metrics
    phases = metrics['reader_phases_seconds'] = {}
    clock = time.perf_counter
    started = clock()
    index_dtype = np.int32 if max(nr, nc) <= np.iinfo(np.int32).max else np.int64
    pieces_col, pieces_data = [], []
    with clr.open('r') as h5:
        if h5.attrs.get('storage-mode', 'symmetric-upper') != 'symmetric-upper':
            raise ValueError('read_trans_csr requires symmetric-upper storage')
        columns, values = h5['pixels/bin2_id'], h5['pixels/count']
        if values.dtype.kind not in 'iuf':
            raise TypeError('Unsupported count dtype')
        count_dtype = values.dtype
        t = clock()
        if balance:
            name = balance if isinstance(balance, str) else 'weight'
            if name not in h5['bins']:
                raise ValueError(f"No column 'bins/{name}' found. Calculate balancing weights or set balance=False.")
            weights = h5['bins'][name]
            row_weights = weights[row_lo:row_hi]
            col_weights = weights[col_lo:col_hi]
            divisive = (name in {'KR', 'VC', 'VC_SQRT'}
                        if divisive_weights is None else divisive_weights)
            if divisive:
                row_weights = 1 / row_weights
                col_weights = 1 / col_weights
            output_dtype = np.result_type(row_weights.dtype, col_weights.dtype, count_dtype)
        else:
            output_dtype = count_dtype
        phases['weight_read_and_reciprocal'] = clock() - t
        phases['apply_weights'] = 0.0
        t = clock()
        offsets = h5['indexes/bin1_offset'][row_lo:row_hi + 1]
        if np.any(offsets[1:] < offsets[:-1]):
            raise ValueError('bin1_offset must be monotonic')
        indptr = np.zeros(nr + 1, dtype=np.int64)
        phases['local_index_and_pointer'] = clock() - t
        phases['pixel_column_read'] = 0.0
        phases['pixel_count_read'] = 0.0
        phases['select_and_copy_including_JIT'] = 0.0
        r0, chunks = 0, 0
        while r0 < nr:
            r1 = max(r0 + 1, min(nr, int(np.searchsorted(
                offsets, offsets[r0] + chunk_pixels, side='right')) - 1))
            p0, p1 = int(offsets[r0]), int(offsets[r1])
            t = clock()
            col = columns[p0:p1]
            phases['pixel_column_read'] += clock() - t
            t = clock()
            val = values[p0:p1]
            phases['pixel_count_read'] += clock() - t
            t = clock()
            out_col = np.empty(len(col), dtype=index_dtype)
            out_data = np.empty(len(val), dtype=count_dtype)
            used = _select_rows(offsets, col, val, r0, r1, row_lo,
                                col_lo, col_hi, indptr, out_col, out_data)
            phases['select_and_copy_including_JIT'] += clock() - t
            if used:
                # Copy the retained prefix so unrelated pixels do not keep
                # the full chunk allocation alive until concatenation.
                pieces_col.append(out_col[:used].copy())
                if balance:
                    t = clock()
                    # Only selected pixels are expanded; never a whole-genome
                    # bin1_id or dense matrix. Keep two separate NumPy multiplies
                    # (including float32 rounding before multiplication by count).
                    selected_row_weights = np.repeat(
                        row_weights[r0:r1], np.diff(indptr[r0:r1 + 1]))
                    weighted = (selected_row_weights * col_weights[out_col[:used]]) * out_data[:used]
                    pieces_data.append(weighted)
                    del selected_row_weights, weighted
                    phases['apply_weights'] += clock() - t
                else:
                    pieces_data.append(out_data[:used].copy())
            del col, val, out_col, out_data
            r0 = r1
            chunks += 1
            if progress is not None:
                progress({'rows_done': r0, 'rows_total': nr,
                          'pixels_read': p1 - int(offsets[0]),
                          'pixels_total': int(offsets[-1] - offsets[0]),
                          'trans_nnz': int(indptr[r0]),
                          'elapsed_seconds': clock() - started})
        metrics.update(chunks=chunks, stored_row_pixels=int(offsets[-1] - offsets[0]),
                       trans_nnz=int(indptr[-1]), reversed=reverse)
    del offsets
    t = clock()
    if max(nr, nc, int(indptr[-1])) <= np.iinfo(np.int32).max:
        indptr = indptr.astype(np.int32)
    indices = np.concatenate(pieces_col) if pieces_col else np.empty(0, dtype=index_dtype)
    data = np.concatenate(pieces_data) if pieces_data else np.empty(0, dtype=output_dtype)
    del pieces_col, pieces_data
    matrix = csr_matrix((data, indices, indptr), shape=(nr, nc), copy=False)
    matrix.has_sorted_indices = True
    matrix.has_canonical_format = True
    phases['assemble_CSR'] = clock() - t
    t = clock()
    if reverse:
        matrix = matrix.T.tocsr()
    phases['transpose_CSR'] = clock() - t
    return matrix


def read_raw_trans_csr(clr, chrom1, chrom2, **kwargs):
    """Backward-compatible Raw entry point."""
    return read_trans_csr(clr, chrom1, chrom2, balance=False, **kwargs)


def read_trans_matrix(clr, chrom1, chrom2, balance=False, *,
                      divisive_weights=None, **kwargs):
    """Fast whole-chromosome trans; cis, regions and square storage use Cooler.

    Use balance=False for Raw; True or 'weight' for ICE. Custom weight names
    and Cooler divisive-weight defaults/overrides are supported as well.
    """
    if (clr.storage_mode != 'symmetric-upper'
            or chrom1 == chrom2 or chrom1 not in clr.chromnames
            or chrom2 not in clr.chromnames):
        if kwargs.get('metrics') is not None:
            kwargs['metrics']['reader_path'] = 'cooler_fallback'
        return clr.matrix(balance=balance, sparse=True,
                          divisive_weights=divisive_weights).fetch(chrom1, chrom2).tocsr()
    if kwargs.get('metrics') is not None:
        kwargs['metrics']['reader_path'] = 'optimized_trans'
    return read_trans_csr(clr, chrom1, chrom2, balance=balance,
                          divisive_weights=divisive_weights, **kwargs)
