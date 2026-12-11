"""Raw and ICE cis loading for sorted symmetric-upper Cooler files.

Only storage-to-CSR loading and Cooler-compatible balancing live here.
Explicit zeros and nonfinite values survive; no patch or FCN filtering occurs.
Raw retains count dtype. ICE uses NumPy's weight-product-then-count arithmetic.
"""
import operator
import time

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix


@njit(cache=True, nogil=True)
def _append_rows(offsets, columns, values, r0, r1, chrom_lo, n,
                 upper_ptr, upper_col, upper_data, lower_counts):
    """Copy sorted cis entries and count reflected entries per destination row."""
    origin = offsets[r0]
    used = upper_ptr[r0]
    for row in range(r0, r1):
        previous = -1
        for p in range(offsets[row] - origin, offsets[row + 1] - origin):
            column = columns[p] - chrom_lo
            # A valid symmetric-upper Cooler has unique sorted columns per row.
            if column < row or column <= previous:
                raise ValueError('Expected unique sorted symmetric-upper pixels')
            previous = column
            if column < n:
                upper_col[used] = column
                upper_data[used] = values[p]
                used += 1
                if column != row:
                    lower_counts[column] += 1
        upper_ptr[row + 1] = used


@njit(cache=True, nogil=True)
def _fill_symmetric(upper_ptr, upper_col, upper_data, lower_counts,
                    indptr, indices, data, cursor):
    """Lower columns arrive in increasing source-row order; no sort is needed."""
    n = len(upper_ptr) - 1
    for row in range(n):
        target = indptr[row] + lower_counts[row]
        for p in range(upper_ptr[row], upper_ptr[row + 1]):
            column = upper_col[p]
            value = upper_data[p]
            indices[target] = column
            data[target] = value
            target += 1
            if column != row:
                q = cursor[column]
                indices[q] = row
                data[q] = value
                cursor[column] += 1


def read_cis_csr(clr, chrom, balance=False, *, divisive_weights=None,
                 chunk_pixels=4_000_000, metrics=None, progress=None):
    """Return sorted symmetric CSR with optional Cooler-compatible weights.

    Assumes a valid Cooler with unique, sorted symmetric-upper pixels and
    a real integer/float count field. Invalid ordering raises instead of
    silently returning an incorrect matrix. The only index read is the
    requested chromosome's bin1_offset slice. Whole rows are read together;
    a single exceptionally long row can exceed chunk_pixels.

    Memory is reserved for the chromosome's stored row span (including trans
    entries). For balanced reads, selected upper values are weighted in bounded
    whole-row chunks before the full CSR is allocated. Reflecting those values
    avoids applying weights to both triangles. No whole-genome index, COO,
    bin1_id array, or on-disk matrix cache is materialized.
    """
    chunk_pixels = operator.index(chunk_pixels)
    if chunk_pixels <= 0:
        raise ValueError('chunk_pixels must be positive')
    metrics = {} if metrics is None else metrics
    clock = time.perf_counter
    started = clock()
    lo, hi = map(int, clr.extent(chrom))
    n = hi - lo
    upper_index_dtype = np.int32 if n <= np.iinfo(np.int32).max else np.int64
    phases = {}
    metrics['reader_phases_seconds'] = phases

    with clr.open('r') as h5:
        if h5.attrs.get('storage-mode', 'symmetric-upper') != 'symmetric-upper':
            raise ValueError('read_cis_csr requires symmetric-upper storage')
        values = h5['pixels/count']
        if values.dtype.kind not in 'iuf':
            raise TypeError('Unsupported count dtype')
        columns = h5['pixels/bin2_id']
        t = clock()
        if balance:
            name = balance if isinstance(balance, str) else 'weight'
            if name not in h5['bins']:
                raise ValueError(f"No column 'bins/{name}' found. Calculate balancing weights or set balance=False.")
            weights = h5['bins'][name][lo:hi]
            divisive = (name in {'KR', 'VC', 'VC_SQRT'}
                        if divisive_weights is None else divisive_weights)
            if divisive:
                weights = 1 / weights
        phases['weight_read_and_reciprocal'] = clock() - t
        t = clock()
        offsets = h5['indexes/bin1_offset'][lo:hi+1]
        phases['local_index_read'] = clock() - t
        capacity = int(offsets[-1] - offsets[0])
        if np.any(offsets[1:] < offsets[:-1]):
            raise ValueError('bin1_offset must be monotonic')
        t = clock()
        upper_ptr = np.zeros(n + 1, dtype=np.int64)
        upper_col = np.empty(capacity, dtype=upper_index_dtype)
        upper_data = np.empty(capacity, dtype=values.dtype)
        lower_counts = np.zeros(n, dtype=np.int64)
        phases['upper_allocation'] = clock() - t
        phases['pixel_column_read'] = 0.0
        phases['pixel_count_read'] = 0.0
        phases['filter_and_build_upper_including_JIT'] = 0.0
        r0 = 0
        chunks = 0
        while r0 < n:
            r1 = max(r0 + 1, min(n, int(np.searchsorted(
                offsets, offsets[r0] + chunk_pixels, side='right')) - 1))
            p0, p1 = int(offsets[r0]), int(offsets[r1])
            t = clock()
            col = columns[p0:p1]
            phases['pixel_column_read'] += clock() - t
            t = clock()
            val = values[p0:p1]
            phases['pixel_count_read'] += clock() - t
            t = clock()
            _append_rows(offsets, col, val, r0, r1, lo, n,
                         upper_ptr, upper_col, upper_data, lower_counts)
            phases['filter_and_build_upper_including_JIT'] += clock() - t
            del col, val
            chunks += 1
            r0 = r1
            if progress is not None:
                progress({'phase': 'read_upper', 'rows_done': r0, 'rows_total': n,
                          'pixels_read': p1 - int(offsets[0]), 'pixels_total': capacity,
                          'cis_upper_nnz': int(upper_ptr[r0]), 'elapsed_seconds': clock()-started,
                          'phases_seconds': phases})
        metrics.update(stored_row_pixels=capacity, upper_cis_nnz=int(upper_ptr[-1]), chunks=chunks)
    del offsets

    t = clock()
    if balance:
        # Keep raw counts until the second multiply: converting count to an
        # arbitrary float dtype earlier could change NumPy promotion/rounding.
        # Weight products are evaluated in the weight dtype first, exactly as
        # Cooler does on COO data. No Numba arithmetic or fastmath is used here.
        weighted_upper = np.empty(int(upper_ptr[-1]),
                                  dtype=np.result_type(weights.dtype, upper_data.dtype))
        r0 = 0
        while r0 < n:
            r1 = max(r0 + 1, min(n, int(np.searchsorted(
                upper_ptr, upper_ptr[r0] + chunk_pixels, side='right')) - 1))
            start, stop = int(upper_ptr[r0]), int(upper_ptr[r1])
            if stop > start:
                row_weights = np.repeat(weights[r0:r1], np.diff(upper_ptr[r0:r1 + 1]))
                weighted_upper[start:stop] = (
                    row_weights * weights[upper_col[start:stop]]) * upper_data[start:stop]
                del row_weights
            r0 = r1
            if progress is not None:
                progress({'phase': 'apply_weights', 'rows_done': r0, 'rows_total': n,
                          'weighted_upper_nnz': stop, 'elapsed_seconds': clock()-started})
        upper_data = weighted_upper
        del weighted_upper, weights
    phases['apply_weights'] = clock() - t

    t = clock()
    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0
    np.subtract(upper_ptr[1:], upper_ptr[:-1], out=indptr[1:])
    indptr[1:] += lower_counts
    np.cumsum(indptr, out=indptr)
    nnz = int(indptr[-1])
    if max(n, nnz) <= np.iinfo(np.int32).max:
        indptr = indptr.astype(np.int32)
    indices = np.empty(nnz, dtype=indptr.dtype)
    data = np.empty(nnz, dtype=upper_data.dtype)
    cursor = indptr[:-1].copy()
    phases['full_CSR_allocation'] = clock() - t
    if progress is not None:
        progress({'phase': 'fill_symmetric_CSR', 'nnz': nnz, 'elapsed_seconds': clock()-started})
    t = clock()
    _fill_symmetric(upper_ptr, upper_col, upper_data, lower_counts,
                    indptr, indices, data, cursor)
    phases['fill_symmetric_CSR_including_JIT'] = clock() - t
    del upper_ptr, upper_col, upper_data, lower_counts, cursor
    t = clock()
    matrix = csr_matrix((data, indices, indptr), shape=(n, n), copy=False)
    # Proven by the strict input-order checks and the fill order above.
    matrix.has_sorted_indices = True
    matrix.has_canonical_format = True
    phases['wrap_CSR'] = clock() - t
    return matrix


def read_raw_cis_csr(clr, chrom, **kwargs):
    """Backward-compatible Raw entry point."""
    return read_cis_csr(clr, chrom, balance=False, **kwargs)


def read_cis_matrix(clr, chrom, balance=False, *, divisive_weights=None, **kwargs):
    """Fast Raw/ICE cis loading; non-symmetric storage uses Cooler.

    True/'weight' means ICE. Custom column names and Cooler divisive-weight
    defaults/overrides are supported. A single cis region is also supported.
    """
    if clr.storage_mode != 'symmetric-upper':
        if kwargs.get('metrics') is not None:
            kwargs['metrics']['reader_path'] = 'cooler_fallback'
        return clr.matrix(balance=balance, sparse=True,
                          divisive_weights=divisive_weights).fetch(chrom).tocsr()
    if kwargs.get('metrics') is not None:
        kwargs['metrics']['reader_path'] = 'optimized_cis'
    return read_cis_csr(clr, chrom, balance=balance,
                        divisive_weights=divisive_weights, **kwargs)
