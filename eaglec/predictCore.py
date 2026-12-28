import joblib, glob, os, cooler, eaglec, logging, time
import numpy as np
import tensorflow as tf
from collections import defaultdict
from sklearn.cluster import dbscan
from eaglec.utilities import distance_normaize_core, image_normalize, \
    get_queue, dict2list, list2dict, merge_support_probabilities

logger = logging.getLogger(__name__)

def load_fcn_model():

    folder = os.path.join(os.path.split(eaglec.__file__)[0], 'data')
    model_path = os.path.join(folder, 'FCN.best_model.keras')
    wrapper = tf.keras.models.load_model(model_path)
    base_fcn = wrapper.get_layer("fcn21_base_7class")

    return base_fcn

def create_logit_model(model_path):

    model = tf.keras.models.load_model(model_path)

    # identify the softmax layer and the layer before it
    softmax_layer = model.layers[-1]
    prev_layer = model.layers[-2]

    # base model
    base = tf.keras.Model(
        inputs=model.input, outputs=prev_layer.output
    )

    # create a new Dense layer with the same weights but no activation
    logits_layer = tf.keras.layers.Dense(
        units=softmax_layer.units,
        activation=None
    )

    # apply it to the base model
    logits = logits_layer(base.output)
    logit_model = tf.keras.Model(
        inputs=base.input, outputs=logits
    )

    # copy weights from the softmax layer
    W, b = softmax_layer.get_weights()
    logits_layer.set_weights([W, b])

    return logit_model

def load_ensemble_models(root_folder):

    model_paths = sorted(glob.glob(os.path.join(root_folder, '*.keras')))
    models = []
    for f in model_paths:
        models.append(create_logit_model(f))
    
    return models

def transform_dataset(image):

    return (image[:,5:-5,5:-5], image), None

def convert2TF(images, batch_size=256):

    images = images.astype(np.float32)
    images = tf.data.Dataset.from_tensor_slices(images)
    images = images.batch(batch_size)
    images = images.map(transform_dataset)
    images = images.cache()

    return images

def predict_with_ensemble_models(images, ensemble_models, batch_size=256):

    images = convert2TF(images, batch_size)
    logits_pool = []
    for model in ensemble_models:
        logits_pool.append(model.predict(images))
    
    logits_stack = np.stack(logits_pool, axis=0)
    logits_ens = np.mean(logits_stack, axis=0)
    prob_ens = np.array(tf.nn.softmax(logits_ens), dtype=np.float32)
    sv_prob = prob_ens[:,:6]

    return sv_prob

def predict(cache_folder, models, ref_gaps, prob_cutoff=0.2, batch_size=256):

    queue = get_queue(cache_folder, maxn=100000, pattern='collect*.pkl')
    original_predictions = {}
    SV_labels = ['++', '+-', '-+', '--', '++/--', '+-/-+']
    inference_started = time.perf_counter()
    input_count = 0
    passed_count = 0
    for batch_index, data in enumerate(queue, start=1):
        batch_started = time.perf_counter()
        images = np.r_[[d[0] for d in data]]
        info = [d[1] for d in data]
        prob_mean = predict_with_ensemble_models(images, models, batch_size)
        batch_passed = 0
        for i in range(prob_mean.shape[0]):
            res, c1, p1, c2, p2, fcn_score = info[i]
            prob = prob_mean[i]
            maxi = prob.argmax()
            if prob[maxi] > prob_cutoff:
                batch_passed += 1
                sv = SV_labels[maxi]
                if not res in original_predictions:
                    original_predictions[res] = {}
                    
                if not sv in original_predictions[res]:
                    original_predictions[res][sv] = {}
                    
                if not (c1, c2) in original_predictions[res][sv]:
                    original_predictions[res][sv][(c1, c2)] = {}
                    
                support = {res: float(prob[maxi])}
                previous = original_predictions[res][sv][(c1, c2)].get((p1, p2))
                if previous is not None:
                    support = merge_support_probabilities(previous[-1], support)
                original_predictions[res][sv][(c1, c2)][(p1, p2)] = [
                    prob, '{0:.4g},'.format(fcn_score), support]

        input_count += len(data)
        passed_count += batch_passed
        logger.info(
            'Stage-2 batch %d: input=%d, passed=%d, total_input=%d, '
            'total_passed=%d, elapsed=%.3fs',
            batch_index, len(data), batch_passed, input_count,
            passed_count, time.perf_counter()-batch_started
        )

    pre_dedup_count = sum(
        len(coordinates)
        for by_sv in original_predictions.values()
        for by_pair in by_sv.values()
        for coordinates in by_pair.values()
    )
    logger.info(
        'Stage-2 inference completed: input=%d, passed=%d, unique=%d, '
        'elapsed=%.3fs',
        input_count, passed_count, pre_dedup_count,
        time.perf_counter()-inference_started
    )

    dedup_started = time.perf_counter()
    original_predictions = remove_redundant_predictions(original_predictions)
    post_dedup_count = sum(
        len(coordinates)
        for by_sv in original_predictions.values()
        for by_pair in by_sv.values()
        for coordinates in by_pair.values()
    )
    logger.info(
        'Cross-resolution dedup completed: before=%d, after=%d, '
        'removed=%d, elapsed=%.3fs',
        pre_dedup_count, post_dedup_count,
        pre_dedup_count-post_dedup_count,
        time.perf_counter()-dedup_started
    )

    annotation_started = time.perf_counter()
    gap_annotated = {}
    for res in original_predictions:
        resolution_started = time.perf_counter()
        sv_list = dict2list(original_predictions[res], res)
        clustered = cluster_SVs(sv_list, r=2*res)
        gap_annotated[res] = list2dict(check_gaps_and_bounds(clustered, ref_gaps), res)
        logger.info(
            'Cluster/gap resolution %d: input=%d, output=%d, elapsed=%.3fs',
            res, len(sv_list), len(clustered),
            time.perf_counter()-resolution_started
        )

    logger.info(
        'Clustering and gap annotation completed: elapsed=%.3fs',
        time.perf_counter()-annotation_started
    )

    return gap_annotated

def cross_resolution_mapping(by_res):

    mappable = {}
    resolutions = sorted(by_res, reverse=True)
    for i in range(len(resolutions)-1):
        for j in range(i+1, len(resolutions)):
            tr = resolutions[i]
            qr = resolutions[j]
            mappable[(tr, qr)] = {}
            mappable[(qr, tr)] = {}
            for sv in by_res[tr]:
                if sv in by_res[qr]:
                    mappable[(tr, qr)][sv] = defaultdict(dict)
                    mappable[(qr, tr)][sv] = defaultdict(dict)
                    for k in by_res[tr][sv]:
                        if k in by_res[qr][sv]:
                            for tx, ty in by_res[tr][sv][k]:
                                s_l = range(tx*tr//qr, int(np.ceil((tx+1)*tr/qr)))
                                e_l = range(ty*tr//qr, int(np.ceil((ty+1)*tr/qr)))
                                for x in s_l:
                                    for y in e_l:
                                        if (x, y) in by_res[qr][sv][k]:
                                            # the value records probability at finer resolutions
                                            mappable[(tr, qr)][sv][k][(tx, ty)] = by_res[qr][sv][k][(x, y)]
                                            # the value records probability at coarser resolutions
                                            mappable[(qr, tr)][sv][k][(x, y)] = by_res[tr][sv][k][(tx, ty)]
    
    return mappable

def _inverse_target_bin_range(query_bin, target_resolution, query_resolution):

    lower = query_bin * query_resolution // target_resolution
    upper = ((query_bin + 1) * query_resolution - 1) // target_resolution

    return lower, upper

def cross_resolution_support(by_res, propagate_support=False):
    """Find supported coarse calls by visiting only observed fine calls.

    This is the sparse equivalent of the forward-key membership produced by
    cross_resolution_mapping().  Each fine coordinate maps to at most two
    coarse bins per axis, including non-integer resolution ratios.

    With propagate_support, copy coarse evidence into every matched fine call.
    Coarse-to-fine iteration also carries evidence through successive matches.
    This only mutates the private candidate copies made by the dedup caller.
    """

    supported = {}
    resolutions = sorted(by_res, reverse=True)
    for i in range(len(resolutions)-1):
        tr = resolutions[i]
        for j in range(i+1, len(resolutions)):
            qr = resolutions[j]
            for sv, target_by_pair in by_res[tr].items():
                if sv not in by_res[qr]:
                    continue
                query_by_pair = by_res[qr][sv]
                for k, target_coordinates in target_by_pair.items():
                    if k not in query_by_pair:
                        continue
                    pair_supported = set()
                    for query_x, query_y in query_by_pair[k]:
                        x_lower, x_upper = _inverse_target_bin_range(
                            query_x, tr, qr
                        )
                        y_lower, y_upper = _inverse_target_bin_range(
                            query_y, tr, qr
                        )
                        for target_x in range(x_lower, x_upper+1):
                            for target_y in range(y_lower, y_upper+1):
                                coordinate = (target_x, target_y)
                                if coordinate in target_coordinates:
                                    pair_supported.add(coordinate)
                                    if propagate_support:
                                        query = query_by_pair[k][(query_x, query_y)]
                                        query[-1] = merge_support_probabilities(
                                            query[-1], target_coordinates[coordinate][-1])
                    if pair_supported:
                        supported.setdefault(tr, {}).setdefault(
                            sv, {}
                        ).setdefault(k, set()).update(pair_supported)

    return supported

def remove_redundant_predictions(by_res):

    if not by_res:
        return {}
    # Keep evidence dictionaries independent, including for branching matches.
    copied = {}
    for res, by_sv in by_res.items():
        copied[res] = {}
        for sv, by_pair in by_sv.items():
            copied[res][sv] = {}
            for pair, coordinates in by_pair.items():
                copied[res][sv][pair] = {}
                for coordinate, value in coordinates.items():
                    record = list(value)
                    if isinstance(record[-1], dict):
                        record[-1] = record[-1].copy()
                    else:
                        record.append({res: float(np.max(record[0]))})
                    copied[res][sv][pair][coordinate] = record
    by_res = copied
    # remove redundant predictions at coarser resolutions
    supported = cross_resolution_support(by_res, propagate_support=True)
    resolutions = sorted(by_res, reverse=True)
    new = {}
    for i in range(len(resolutions)-1):
        tr = resolutions[i]
        supported_by_sv = supported.get(tr, {})
        for sv, by_pair in by_res[tr].items():
            supported_by_pair = supported_by_sv.get(sv, {})
            for k, coordinates in by_pair.items():
                supported_coordinates = supported_by_pair.get(k, set())
                for coordinate, value in coordinates.items():
                    if coordinate in supported_coordinates:
                        continue
                    new.setdefault(tr, {}).setdefault(
                        sv, {}
                    ).setdefault(k, {})[coordinate] = value
    
    new[resolutions[-1]] = by_res[resolutions[-1]]
    
    return new

def cluster_SVs(sv_list, r=15000):

    def supported_record(value, supports):
        line = value['record']
        strand_index = int(np.argmax(line[4:10]))
        row = list(line[:-1] if isinstance(line[-1], dict) else line)
        row.append(supports[strand_index].copy())
        return type(line)(row)

    preSVs = defaultdict(dict)
    for line in sv_list:
        c1, p1, c2, p2 = line[:4]
        prob_ = line[4:10]
        key = (c1, c2)
        # Preserve evidence even when the original last-row-wins rule replaces
        # a candidate at identical coordinates. Keep different strands separate.
        supports = preSVs[key].get((p1, p2), {}).get('supports', {})
        strand_index = int(np.argmax(prob_))
        support = line[-1] if isinstance(line[-1], dict) else {line[10]: float(max(prob_))}
        supports[strand_index] = merge_support_probabilities(
            supports.get(strand_index, {}), support)
        preSVs[key][(p1, p2)] = {
            'prob': (max(prob_), sum(prob_)), 'record': line, 'supports': supports}

    SVs = []
    for chrom in preSVs:
        by_sv = preSVs[chrom]
        sort_list = [(by_sv[key]['prob'], key) for key in by_sv]
        sort_list.sort(reverse=True)
        pos = np.r_[[i[1] for i in sort_list]]
        if len(pos) >= 2:
            pool = set()
            _, labels = dbscan(pos, eps=r, min_samples=2)
            cluster_supports = {}
            for p, label in zip(sort_list, labels):
                if label == -1:
                    continue
                supports = cluster_supports.setdefault(label, {})
                for strand_index, support in by_sv[p[1]]['supports'].items():
                    supports[strand_index] = merge_support_probabilities(
                        supports.get(strand_index, {}), support)
            for i, p in enumerate(sort_list):
                if p[1] in pool:
                    continue
                c = labels[i]
                if c==-1:
                    pool.add(p[1])
                    SVs.append(supported_record(by_sv[p[1]], by_sv[p[1]]['supports']))
                else:
                    SVs.append(supported_record(by_sv[p[1]], cluster_supports[c]))
                    sub = pos[labels==c]
                    for q in sub:
                        pool.add(tuple(q))
        else:
            for key in by_sv:
                SVs.append(supported_record(by_sv[key], by_sv[key]['supports']))
    
    return SVs

def check_gaps_and_bounds(sv_list, ref_gaps):

    out = []
    strands = ['++', '+-', '-+', '--', '++/--', '+-/-+']

    for line in sv_list:
        c1, p1, c2, p2 = line[:4]
        prob1, prob2, prob3, prob4, prob5, prob6 = line[4:10]
        res1, res2 = line[10:12]
        extras = line[12:]

        gaps = ref_gaps[res2]
        b1 = p1 // res2
        b2 = p2 // res2
        probs = np.r_[[prob1, prob2, prob3, prob4, prob5, prob6]]
        strand = strands[np.argmax(probs)]

        gap_x = 0
        gap_y = 0

        def safe_sum(arr, start, end):
            start = max(0, start)
            end = min(len(arr), end)
            if end <= start:
                return 0
            return arr[start:end].sum()
        
        def near_boundary(arr, b):
            n = len(arr)
            return int((b < 5) or (b >= n - 5))

        if strand == '+-':
            gap_x = safe_sum(gaps[c1], b1 + 1, b1 + 6)
            gap_y = safe_sum(gaps[c2], b2 - 5, b2)
        elif strand == '++':
            gap_x = safe_sum(gaps[c1], b1 + 1, b1 + 6)
            gap_y = safe_sum(gaps[c2], b2 + 1, b2 + 6)
        elif strand == '-+':
            gap_x = safe_sum(gaps[c1], b1 - 5, b1)
            gap_y = safe_sum(gaps[c2], b2 + 1, b2 + 6)
        elif strand == '--':
            gap_x = safe_sum(gaps[c1], b1 - 5, b1)
            gap_y = safe_sum(gaps[c2], b2 - 5, b2)
        
        bx = near_boundary(gaps[c1], b1)
        by = near_boundary(gaps[c2], b2)
        
        gap_info = f'{gap_x},{gap_y},{bx},{by}'
        row = [c1, p1, c2, p2, prob1, prob2, prob3, prob4, prob5, prob6, res1, res2, gap_info] + list(extras)
        out.append(row)
    
    return out

def refine_predictions(by_res, resolutions, models, mcool, balance, exp, ref_gaps,
                       cache_folder, w=15, baseline_prob=0.2, batch_size=256):

    if not by_res:
      return []
    res_ref = sorted(resolutions, reverse=True)
    res_queue = sorted(by_res, reverse=True)
    if res_queue[-1] == res_ref[-1]:
        sv_list = dict2list(by_res[res_ref[-1]], res_ref[-1])
    else:
        sv_list = []

    chunk_size = 10000
    for i in range(len(res_queue)):
        tr = res_queue[i]
        if tr == res_ref[-1]:
            continue

        L = dict2list(by_res[tr], tr)
        for j in range(len(res_ref)):
            qr = res_ref[j]
            if qr >= tr:
                continue
            
            uri = os.path.join('{0}::resolutions/{1}'.format(mcool, qr))
            clr = cooler.Cooler(uri)
            matrix_selector = clr.matrix(balance=balance, sparse=False)

            data = []
            cache_files = []
            info_map = {}
            line_map = {}
            count = 0
            for k, line in enumerate(L):
                line_map[k] = line
                info_map[k] = list(line[4:])
                c1, p1, c2, p2 = line[:4]
                s_l = range((p1-tr)//qr, int(np.ceil((p1+tr*2)/qr)))
                e_l = range((p2-tr)//qr, int(np.ceil((p2+tr*2)/qr)))
                valid_centers = []
                for x in s_l:
                    for y in e_l:
                        if c1 == c2:
                            if y - x < 6:
                                continue

                        interval1 = (c1, x*qr-qr*w, x*qr+qr*w+qr)
                        if (interval1[1] < 0) or (interval1[2] > clr.chromsizes[c1]):
                            continue # boundary check
                        interval2 = (c2, y*qr-qr*w, y*qr+qr*w+qr)
                        if (interval2[1] < 0) or (interval2[2] > clr.chromsizes[c2]):
                            continue
                        valid_centers.append((x, y))

                if not valid_centers:
                    continue

                x_min = min(x for x, _ in valid_centers)
                x_max = max(x for x, _ in valid_centers)
                y_min = min(y for _, y in valid_centers)
                y_max = max(y for _, y in valid_centers)

                # Fetch the overlapping windows once while keeping their order.
                block = matrix_selector.fetch(
                    (c1, (x_min-w)*qr, (x_max+w+1)*qr),
                    (c2, (y_min-w)*qr, (y_max+w+1)*qr),
                )
                for x, y in valid_centers:
                    M = block[
                        x-x_min:x-x_min+2*w+1,
                        y-y_min:y-y_min+2*w+1,
                    ].copy()
                    M[np.isnan(M)] = 0
                    M = M.astype(exp[qr][c1].dtype)

                    if M.max() == M.min():
                        continue

                    if c1 == c2:
                        M = distance_normaize_core(M, exp[qr][c1], x, y, w)

                    M = image_normalize(M)
                    data.append((M, (c1, x*qr, c2, y*qr), k))
                    count += 1
                    if len(data) > chunk_size:
                        outfil = os.path.join(cache_folder, 'refine.{0}_{1}_{2}.pkl'.format(tr, qr, count))
                        joblib.dump(data, outfil, compress=('xz', 3))
                        cache_files.append(outfil)
                        data = []

            if len(data):
                outfil = os.path.join(cache_folder, 'refine.{0}_{1}_{2}.pkl'.format(tr, qr, count))
                joblib.dump(data, outfil, compress=('xz', 3))
                cache_files.append(outfil)
                data = []

            nL = []
            if count:
                coords = []
                keys = []
                probs = []
                queue = get_queue(cache_folder, maxn=100000, pattern=cache_files)
                for data in queue:
                    coords.extend([d[1] for d in data])
                    keys.extend([d[2] for d in data])
                    images = np.r_[[d[0] for d in data]]
                    prob_mean = predict_with_ensemble_models(images, models, batch_size).tolist()
                    probs.extend(prob_mean)

                probs = np.r_[probs]
                keys = np.r_[keys]
                seen_keys = set(keys.tolist())
                for k in seen_keys:
                    indices = np.where(keys==k)[0]
                    coords_tmp = [coords[i_] for i_ in indices]
                    info = info_map[k]
                    idx = np.argmax(info[0:6])
                    prob_tmp = probs[indices]
                    best_i = prob_tmp[:,idx].argmax()
                    if prob_tmp[best_i][idx] > baseline_prob:
                        # Keep the original 6-class probability vector unchanged.
                        # We use refinement only to update the coordinate and record
                        # the refined-resolution support score in the trailing string.
                        # This avoids replacing a stable coarse-resolution confidence
                        # with a noisier fine-resolution probability.
                        info[7] = qr
                        # info ends with the existing score string, then support metadata.
                        info[-2] = '{0},{1:.4g}'.format(info[-2].split(',')[0], prob_tmp[best_i][idx])
                        info[-1] = merge_support_probabilities(
                            info[-1], {qr: float(prob_tmp[best_i][idx])})
                        nL.append(coords_tmp[best_i] + tuple(info))
                    else:
                        sv_list.append(line_map[k])
                
                for k in line_map:
                    if k not in seen_keys:
                        sv_list.append(line_map[k])

            else:
                for k in line_map:
                    sv_list.append(line_map[k])
            
            tr = qr
            L = nL
        
        sv_list.extend(L)
    
    SVs = cluster_SVs(sv_list, r=2*res_ref[-1])
    #SVs = check_gaps_and_bounds(SVs, ref_gaps)

    return SVs
