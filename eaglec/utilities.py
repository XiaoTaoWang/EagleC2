import cooler, logging, joblib, os, eaglec, glob
import numpy as np
from joblib import Parallel, delayed
from sklearn.isotonic import IsotonicRegression
from numba import njit

log = logging.getLogger(__name__)

def merge_support_probabilities(*supports):
    """Copy recorded positive evidence, keeping the maximum at each resolution."""
    merged = {}
    for support in supports:
        for resolution, probability in support.items():
            merged[resolution] = max(merged.get(resolution, probability), probability)
    return merged

def find_matched_resolution(expected_values, res):

    res_list = list(expected_values.keys())
    diff = np.abs(res - np.r_[res_list])
    idx = np.argmin(diff)

    return res_list[idx]

def dict2list(D, res):

    L = []
    for sv in D:
        for c1, c2 in D[sv]:
            for p1, p2 in D[sv][(c1, c2)]:
                value = D[sv][(c1, c2)][(p1, p2)]
                prob = value[0]
                extras = list(value[1:])
                if extras and isinstance(extras[-1], dict):
                    extras[-1] = extras[-1].copy()
                else:
                    # Also accept previously saved predictions without support metadata.
                    extras.append({res: float(np.max(prob))})
                line = (c1, p1*res, c2, p2*res) + tuple(prob) + (res, res) + tuple(extras)
                L.append(line)
    
    return L

def list2dict(L, res):

    D = {}
    SV_labels = ['++', '+-', '-+', '--', '++/--', '+-/-+']

    for line in L:
        c1, p1, c2, p2, prob1, prob2, prob3, prob4, prob5, prob6 = line[:10]
        p1 = p1 // res
        p2 = p2 // res
        prob = np.array([prob1, prob2, prob3, prob4, prob5, prob6])
        rest = list(line[12:])
        if rest and isinstance(rest[-1], dict):
            rest[-1] = rest[-1].copy()

        maxi = prob.argmax()
        sv = SV_labels[maxi]
        if not sv in D:
            D[sv] = {}
        
        if not (c1, c2) in D[sv]:
            D[sv][(c1, c2)] = {}
        
        D[sv][(c1, c2)][(p1, p2)] = [prob] + list(rest)
    
    return D

def get_queue(cache_folder, maxn=100000, pattern='collect*.pkl'):

    if type(pattern) == list:
        files = pattern
    else:
        files = sorted(glob.glob(os.path.join(cache_folder, pattern)))
        
    data_collect = []
    for f in files:
        extract = joblib.load(f)
        for item in extract:
            data_collect.append(item)
            if len(data_collect) == maxn:
                yield data_collect
                data_collect = []
    
    if len(data_collect):
        yield data_collect


def get_valid_cols(clr, c, balance):

    lo, hi = clr.extent(c)
    if balance:
        # 只读取当前染色体的权重列，不读取整张 bins 表。
        name = balance if isinstance(balance, str) else 'weight'
        with clr.open('r') as f:
            weights = f['bins'][name][lo:hi]
        valid_cols = np.isfinite(weights) & (weights > 0)
    else:
        # 原来的 marg = M.sum(axis=0)，改为分块累加；筛选公式保持原样。
        with clr.open('r') as f:
            dtype = np.zeros(0, dtype=f['pixels/count'].dtype).sum().dtype
            symmetric = f.attrs.get('storage-mode', 'symmetric-upper') == 'symmetric-upper'
        marg = np.zeros(hi-lo, dtype=dtype)
        for bin1, bin2, count in _iter_chrom_pixels(clr, c):
            _accumulate_marginals(bin1, bin2, count, marg, symmetric)
        logNzMarg = np.log(marg[marg>0])
        med_logNzMarg = np.median(logNzMarg)
        dev_logNzMarg = cooler.util.mad(logNzMarg)
        cutoff = np.exp(med_logNzMarg - 30 * dev_logNzMarg)
        marg[marg<cutoff] = 0
        valid_cols = marg > 0
    
    return valid_cols

def calculate_expected_core(clr, c, balance, max_dis):

    valid_cols = get_valid_cols(clr, c, balance)
    lo, hi = clr.extent(c)
    n = hi - lo
    maxdis = min(n-1, max_dis)
    if maxdis < 0:
        return c, {}

    # 分子：每条对角线的 count 总和。只保留当前 pixel 块和累计值。
    weights = np.empty(0)
    if balance:
        name = balance if isinstance(balance, str) else 'weight'
        with clr.open('r') as f:
            weights = f['bins'][name][lo:hi]
        # 与 Cooler.matrix 对这些权重列的解释一致。
        if name in ['KR', 'VC', 'VC_SQRT']:
            with np.errstate(divide='ignore', invalid='ignore'):
                weights = 1 / weights
    diag_sums = np.zeros(maxdis+1)
    if np.any(valid_cols):
        for bin1, bin2, count in _iter_chrom_pixels(clr, c):
            _accumulate_diagonals(bin1, bin2, count, valid_cols, weights, diag_sums)

    # 分母：保留原来的逐对角线 valid 逻辑，包括 count 为零的有效位置。
    expected = {}
    for i in range(maxdis+1):
        if i == 0:
            valid = valid_cols
        else:
            valid = valid_cols[:-i] * valid_cols[i:]

        n_pixel = np.count_nonzero(valid)  # 等于原来的 diag.size
        if n_pixel > 0:
            expected[i] = [diag_sums[i], n_pixel]
    
    return c, expected

def calculate_expected(clr, chroms, balance, max_dis, nproc=4,
                       N=50, dynamic_window_size=2):

    res = clr.binsize
    queue = []
    diag_sums = {}
    pixel_nums = {}
    for c in chroms:
        queue.append((clr, c, balance, max_dis))
        diag_sums[c] = np.zeros(max_dis+1)
        pixel_nums[c] = np.zeros(max_dis+1)
    diag_sums['genome'] = np.zeros(max_dis+1)
    pixel_nums['genome'] = np.zeros(max_dis+1)

    results = Parallel(n_jobs=nproc)(delayed(calculate_expected_core)(*i) for i in queue)
    for i in range(max_dis+1):
        nume = 0 # genome-wide aggregation
        denom = 0
        for c, extract in results:
            if i in extract:
                nume += extract[i][0]
                denom += extract[i][1]
                diag_sums[c][i] = extract[i][0]
                pixel_nums[c][i] = extract[i][1]
        diag_sums['genome'][i] = nume
        pixel_nums['genome'][i] = denom
    
    Ed = {}
    for c in diag_sums:
        tmp = {}
        for i in range(max_dis+1):
            for w in range(dynamic_window_size+1):
                tmp_sums = diag_sums[c][max(i-w,0):i+w+1]
                tmp_nums = pixel_nums[c][max(i-w,0):i+w+1]
                n_count = sum(tmp_sums)
                n_pixel = sum(tmp_nums)
                if n_pixel > N:
                    tmp[i] = n_count / n_pixel
                    break
        Ed[c] = tmp
    
    exp_bychrom = {}
    for c in Ed:
        if len(Ed[c]) < len(Ed['genome'])*0.9:
            Ed[c] = Ed['genome'] 
    
        IR = IsotonicRegression(increasing=False, out_of_bounds='clip')
        IR.fit(sorted(Ed[c]), [Ed[c][i] for i in sorted(Ed[c])])
        d = np.arange(max_dis+1)
        exp_bychrom[c] = IR.predict(list(d))
        
    return exp_bychrom


def _iter_chrom_pixels(clr, c, chunksize=1000000):
    """分块读取当前染色体的 cis pixels，bin 下标转为染色体内的下标。"""
    lo, hi = clr.extent(c)
    with clr.open('r') as f:
        # 只读取两个起止偏移，避免加载全基因组 bin1_offset 数组。
        first = int(f['indexes/bin1_offset'][lo])
        last = int(f['indexes/bin1_offset'][hi])
        for start in range(first, last, chunksize):
            stop = min(start + chunksize, last)
            bin1 = f['pixels/bin1_id'][start:stop] - lo
            bin2 = f['pixels/bin2_id'][start:stop] - lo
            count = f['pixels/count'][start:stop]
            cis = (bin2 >= 0) & (bin2 < hi-lo)
            yield bin1[cis], bin2[cis], count[cis]


@njit(cache=True)
def _accumulate_marginals(bin1, bin2, count, marg, symmetric):
    """逐条累加，得到与完整矩阵 M.sum(axis=0) 相同的 marg。"""
    for k in range(len(count)):
        i, j = bin1[k], bin2[k]
        marg[j] += count[k]
        # symmetric-upper 只存上三角；非对角元素还要贡献给另一端。
        if symmetric and i != j:
            marg[i] += count[k]


@njit(cache=True)
def _accumulate_diagonals(bin1, bin2, count, valid_cols, weights, diag_sums):
    """逐条累加到 j-i 对应的对角线；weights 为空表示 Raw。"""
    for k in range(len(count)):
        i, j = bin1[k], bin2[k]
        d = j - i
        if 0 <= d < len(diag_sums) and valid_cols[i] and valid_cols[j]:
            if weights.size:
                diag_sums[d] += weights[i] * weights[j] * count[k]
            else:
                diag_sums[d] += count[k]


def load_gap(clr, chroms, ref_genome='hg38', balance='weight'):

    gaps = {}
    if ref_genome in ['hg19', 'hg38', 'chm13']:
        folder = os.path.join(os.path.split(eaglec.__file__)[0], 'data')
        if clr.binsize <= 10000:
            ref_gaps = joblib.load(os.path.join(folder, '{0}.gap-mask.10k.pkl'.format(ref_genome)))
        elif 10000 < clr.binsize <= 50000:
            ref_gaps = joblib.load(os.path.join(folder, '{0}.gap-mask.50k.pkl'.format(ref_genome)))
        else:
            ref_gaps = joblib.load(os.path.join(folder, '{0}.gap-mask.500k.pkl'.format(ref_genome)))

        for c in chroms:
            valid_bins = get_valid_cols(clr, c, balance)
            valid_idx = np.where(valid_bins)[0]
            chromlabel = c if c.startswith('chr') else 'chr' + c
            gaps[c] = np.zeros(len(clr.bins().fetch(c)), dtype=bool)
            if chromlabel in ref_gaps:
                ref_arr = ref_gaps[chromlabel]
                ref_len = len(ref_arr)
                for i in range(len(gaps[c])):
                    if clr.binsize <= 500000:
                        if clr.binsize <= 10000:
                            ref_i = i * clr.binsize // 10000
                        elif 10000 < clr.binsize <= 50000:
                            ref_i = i * clr.binsize // 50000
                        else:
                            ref_i = i * clr.binsize // 500000
                        if ref_i < ref_len and ref_arr[ref_i]:
                            gaps[c][i] = True

                gaps[c][valid_idx] = False
    else:
        for c in chroms:
            gaps[c] = np.zeros(len(clr.bins().fetch(c)), dtype=bool)

    return gaps

@njit
def distance_normaize_core(sub, exp, x, y, w):
    x_arr = np.arange(x-w, x+w+1).reshape((2*w+1, 1))
    y_arr = np.arange(y-w, y+w+1)
    
    D = np.abs(y_arr - x_arr)
    D = np.minimum(D, exp.size - 1)
    
    min_dis = D.min()
    max_dis = D.max()
    
    out = np.empty(sub.shape, dtype=np.float64)
    for d in range(min_dis, max_dis+1):
      denom = exp[d]
      xi, yi = np.where(D == d)
      for i, j in zip(xi, yi):
          out[i, j] = sub[i, j] if denom == 0 else sub[i, j] / denom
    
    return out
    
@njit
def image_normalize(arr_2d):

    min_val = arr_2d.min()
    max_val = arr_2d.max()
    denom = max_val - min_val

    if denom < 1e-6:
        return np.zeros_like(arr_2d)

    return (arr_2d - min_val) / denom
