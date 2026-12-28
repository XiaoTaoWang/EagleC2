"""CPU tile preparation with identical float32 arithmetic, no fastmath."""
import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _csr_dense(indptr, indices, data, R0, R1, C0, C1, sanitize):
    out = np.zeros((R1-R0, C1-C0), dtype=np.float32)
    nnz = 0
    for row in range(R0, R1):
        low, high = indptr[row], indptr[row+1]
        end = high
        while low < high:
            mid = (low+high)//2
            if indices[mid] < C0:
                low = mid+1
            else:
                high = mid
        while low < end and indices[low] < C1:
            value = np.float32(data[low])
            if sanitize and not np.isfinite(value):
                value = np.float32(0)
            out[row-R0, indices[low]-C0] = value
            nnz += 1
            low += 1
    return out, nnz


def csr_dense_block(M, R0, R1, C0, C1, sanitize=False):
    """Preserve the original sum-before-cast behavior for duplicate CSR entries."""
    if M.has_canonical_format and M.data.dtype.kind in 'iuf':
        return _csr_dense(M.indptr, M.indices, M.data, R0, R1, C0, C1, sanitize)
    block = M[R0:R1, C0:C1]
    dense = block.toarray().astype(np.float32, copy=False)
    if sanitize:
        np.nan_to_num(dense, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return dense, block.nnz


@njit(cache=True, nogil=True, error_model='numpy')
def _distance_normalize(block_dense, exp, R0, C0):
    h, w = block_dense.shape
    out = np.empty_like(block_dense)
    max_distance = exp.size-1
    for row in range(h):
        for col in range(w):
            # Match the original int32 distance conversion, including its limits.
            distance = np.int32(abs((R0+row)-(C0+col)))
            denominator = exp[min(distance, max_distance)]
            value = block_dense[row, col]
            out[row, col] = value if denominator == 0 else value / denominator
    return out


def distance_normalize_dense(block_dense, exp, R0, C0):
    """Avoid full distance/denominator arrays; do the same float32 division."""
    h, w = block_dense.shape
    # Other callers (including patch extraction) can supply float64 expected.
    # Keep the original NumPy promotion/cast rules outside the float32 fast path.
    max_distance = max(abs(R0-(C0+w-1)), abs(C0-(R0+h-1)))
    if block_dense.dtype != np.float32 or exp.dtype != np.float32 or max_distance > np.iinfo(np.int32).max:
        rows = (R0 + np.arange(h, dtype=np.int64))[:, None]
        cols = (C0 + np.arange(w, dtype=np.int64))[None, :]
        D = np.minimum(np.abs(rows - cols), exp.size - 1)
        denominator = exp[D]
        return np.divide(block_dense, denominator, out=block_dense.copy(),
                         where=denominator != 0).astype(np.float32, copy=False)
    minimum_distance = max(0, R0-(C0+w-1), C0-(R0+h-1))
    if minimum_distance >= exp.size-1:
        denominator = exp[-1]
        return np.divide(block_dense, denominator, out=block_dense.copy(),
                         where=denominator != 0)
    return _distance_normalize(block_dense, exp, R0, C0)
