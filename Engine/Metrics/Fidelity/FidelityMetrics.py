#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# MIT License
#
# Copyright (c) 2025 Synthetic Ocean AI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Fidelity and memorisation measures for binary tabular data, as used in the benchmark paper
(the offline scripts recompute_fidelity.py and analises_artefatos.py, moved into the framework).

Protocol (differs from the legacy DistanceMetrics/Supermetric code):
  * the real data are the HELD-OUT test fold (never seen by the generator), not the
    truncated training fold;
  * distances are computed over ALL real x synthetic pairs of the SAME class, then weighted by
    the number of real samples of each class, not row i of one set against row i of the other;
  * RR (real vs. real) and SS (synthetic vs. synthetic) expectations are reported as well, so the
    real-data level ("Real-Real") is available as a reference and the energy distance
    2 RS - RR - SS can be derived;
  * sample-level measures (prevalence error, co-occurrence error, MMD^2, C2ST, precision, recall,
    density, coverage, rare-feature coverage) are computed per class against the test fold and
    averaged over the two classes;
  * memorisation (copies, DCR, distinct vectors) compares the synthetic set with the real
    TRAINING fold, which is what the generator saw.

All functions expect binary {0, 1} features. Every function is deterministic given its rng/seed.
"""

try:
    import sys
    import logging

    import numpy

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

except ImportError as error:
    print(error)
    sys.exit(-1)


DISTANCE_NAMES = ["Euclidean", "Manhattan", "Hamming", "Jaccard"]
NUMBER_SUBSAMPLE_PER_CLASS = 2000      # samples per class for the kNN-based measures and MMD
RARE_PREVALENCE = 0.05                 # rare feature: prevalence in (0, 5%) in the real training fold
C2ST_MAX_SAMPLES = 5000                # samples per side in the classifier two-sample test
PRDC_K = 5                             # k of the k-NN balls (precision/recall/density/coverage)
BLOCK = 2048

SAMPLE_LEVEL_NAMES = ["prev_err", "prev_err_rare", "cooc_err", "mmd", "precision", "recall", "density",
                      "coverage", "rare_cov", "rare_cov_ref", "rare_ratio", "c2st_auc",
                      "copy_rate", "copy_rate_sameclass", "dcr_median", "dcr_mean", "dcr_percent",
                      "distinct_frac"]


# ----------------------------------------------------------------------------- distances (all pairs, per class)

def _pair_sums(first, second, number_features, same):
    """Sum of each distance over all pairs (a in first, b in second). With binary vectors and
    h = |a xor b|, u = |a or b|: Manhattan = h, Euclidean = sqrt(h), Hamming = h / d, Jaccard = h / u."""
    count_first = first.sum(1)
    count_second = second.sum(1)
    total = numpy.zeros(4)

    for i in range(0, len(first), BLOCK):
        block = first[i:i + BLOCK]
        intersection = block @ second.T
        hamming_count = count_first[i:i + BLOCK, None] + count_second[None, :] - 2 * intersection
        union = count_first[i:i + BLOCK, None] + count_second[None, :] - intersection
        hamming_count = numpy.maximum(hamming_count, 0)
        jaccard = numpy.divide(hamming_count, union, out=numpy.zeros_like(hamming_count), where=union > 0)
        total += [numpy.sqrt(hamming_count).sum(), hamming_count.sum(), hamming_count.sum() / number_features,
                  jaccard.sum()]

    # the a == a terms are zero for every distance, so only the pair count changes
    number_pairs = len(first) * len(second) - (len(first) if same else 0)
    return total, number_pairs


def pairwise_distances_per_class(x_real, y_real, x_synthetic, y_synthetic):
    """
    Expected distances RS = E d(r, s), RR = E d(r, r') and SS = E d(s, s') (r != r', s != s'),
    computed within each class and weighted by the share of real samples of the class.

    Returns:
        dict: {"RS": {...}, "RR": {...}, "SS": {...}, "Energy": {...}} with one value per name in
        DISTANCE_NAMES. Energy = 2 RS - RR - SS.
    """
    x_real = numpy.asarray(x_real, dtype=numpy.float32)
    x_synthetic = numpy.asarray(x_synthetic, dtype=numpy.float32)
    number_features = x_real.shape[1]
    result = {key: numpy.zeros(4) for key in ("RS", "RR", "SS")}

    for label in numpy.unique(y_real):
        real_class = x_real[y_real == label]
        synthetic_class = x_synthetic[y_synthetic == label]
        weight = len(real_class) / len(x_real)

        for key, (first, second, same) in {"RS": (real_class, synthetic_class, False),
                                           "RR": (real_class, real_class, True),
                                           "SS": (synthetic_class, synthetic_class, True)}.items():
            if len(first) == 0 or len(second) == 0 or (same and len(first) < 2):
                continue
            total, number_pairs = _pair_sums(first, second, number_features, same)
            result[key] += weight * total / number_pairs

    output = {key: dict(zip(DISTANCE_NAMES, map(float, values))) for key, values in result.items()}
    output["Energy"] = {name: 2 * output["RS"][name] - output["RR"][name] - output["SS"][name]
                        for name in DISTANCE_NAMES}
    return output


# ----------------------------------------------------------------------------- sample-level helpers

def _squared_distances(first, second):
    """Squared Euclidean distance (= Hamming count for binary vectors)."""
    return numpy.maximum((first * first).sum(1)[:, None] + (second * second).sum(1)[None, :]
                         - 2.0 * first @ second.T, 0)


def _nearest_distances(first, second, chunk=1024, k=1):
    output = numpy.empty((len(first), k), numpy.float32)
    for i in range(0, len(first), chunk):
        distances = _squared_distances(first[i:i + chunk], second)
        if k > 1:
            output[i:i + chunk] = numpy.sort(numpy.partition(distances, k - 1, axis=1)[:, :k], axis=1)
        else:
            output[i:i + chunk] = distances.min(1, keepdims=True)
    return output


def _correlation(data):
    centred = data - data.mean(0)
    deviation = numpy.sqrt((centred * centred).mean(0))
    deviation[deviation == 0] = numpy.inf
    standardised = centred / deviation
    return (standardised.T @ standardised) / len(data)


def maximum_mean_discrepancy(first, second):
    """Unbiased MMD^2 with a Gaussian kernel on the squared Euclidean (= Hamming) distance;
    bandwidth = median cross distance."""
    distances_xx = _squared_distances(first, first)
    distances_yy = _squared_distances(second, second)
    distances_xy = _squared_distances(first, second)
    bandwidth = numpy.median(distances_xy) or 1.0
    kernel_xx = numpy.exp(-distances_xx / bandwidth)
    kernel_yy = numpy.exp(-distances_yy / bandwidth)
    kernel_xy = numpy.exp(-distances_xy / bandwidth)
    n, m = len(first), len(second)
    return float((kernel_xx.sum() - numpy.trace(kernel_xx)) / (n * (n - 1))
                 + (kernel_yy.sum() - numpy.trace(kernel_yy)) / (m * (m - 1))
                 - 2 * kernel_xy.mean())


def precision_recall_density_coverage(real, fake, k=PRDC_K):
    """Precision/recall (Kynkaanniemi et al. 2019) and density/coverage (Naeem et al. 2020)."""
    radius_real = numpy.sqrt(_nearest_distances(real, real, k=k + 1)[:, -1])   # k-th neighbour, self excluded
    distances = numpy.sqrt(_squared_distances(real, fake))
    inside = distances <= radius_real[:, None]
    precision = inside.any(0).mean()
    density = inside.sum(0).mean() / k
    radius_fake = numpy.sqrt(_nearest_distances(fake, fake, k=k + 1)[:, -1])
    recall = (distances <= radius_fake[None, :]).any(1).mean()
    coverage = (distances.min(1) <= radius_real).mean()
    return float(precision), float(recall), float(density), float(coverage)


def classifier_two_sample_test(real, synthetic, seed=0):
    """Cross-validated AUC of a Random Forest that separates real from synthetic (0.5 = indistinguishable)."""
    number = min(len(real), len(synthetic), C2ST_MAX_SAMPLES)
    rng = numpy.random.default_rng(seed)
    data = numpy.vstack([real[rng.choice(len(real), number, replace=False)],
                         synthetic[rng.choice(len(synthetic), number, replace=False)]])
    labels = numpy.r_[numpy.zeros(number), numpy.ones(number)]
    probabilities = cross_val_predict(RandomForestClassifier(100, n_jobs=-1, random_state=seed), data, labels,
                                      cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                                      method="predict_proba")[:, 1]
    return float(roc_auc_score(labels, probabilities))


def sample_level_measures(x_synthetic, y_synthetic, x_training, y_training, x_test, y_test, rng):
    """
    Distribution- and sample-level fidelity of a synthetic set against the real test fold, and
    memorisation against the real training fold (paper: tab:fidelidade_amostra and
    tab:fidelidade_amostra_medias).
    """
    accumulated = {name: [] for name in ("prev_err", "prev_err_rare", "cooc_err", "mmd", "precision", "recall",
                                         "density", "coverage", "rare_cov", "rare_cov_ref", "rare_ratio")}

    for label in (0, 1):
        synthetic = x_synthetic[y_synthetic == label]
        training = x_training[y_training == label]
        real = x_test[y_test == label]
        if len(synthetic) < 2 or len(real) < 2 or len(training) == 0:
            continue

        prevalence_real, prevalence_synthetic = real.mean(0), synthetic.mean(0)
        prevalence_training = training.mean(0)
        accumulated["prev_err"].append(numpy.abs(prevalence_synthetic - prevalence_real).mean())

        rare = (prevalence_training > 0) & (prevalence_training < RARE_PREVALENCE)
        if rare.any():
            accumulated["prev_err_rare"].append(numpy.abs(prevalence_synthetic - prevalence_real)[rare].mean())
            accumulated["rare_cov"].append((synthetic[:, rare].sum(0) > 0).mean())
            accumulated["rare_cov_ref"].append((real[:, rare].sum(0) > 0).mean())
        else:
            # no rare feature in this class: NaN, as in the paper (the dataset is left out of the rare measures)
            for name in ("prev_err_rare", "rare_cov", "rare_cov_ref"):
                accumulated[name].append(float("nan"))
        accumulated["rare_ratio"].append(prevalence_synthetic[rare].sum() / max(prevalence_real[rare].sum(), 1e-9))

        active = (prevalence_real > 0) | (prevalence_synthetic > 0)
        if active.sum() >= 2:
            correlation_real = _correlation(real[:, active])
            correlation_synthetic = _correlation(synthetic[:, active])
            upper = numpy.triu_indices(active.sum(), 1)
            accumulated["cooc_err"].append(numpy.abs(correlation_real[upper] - correlation_synthetic[upper]).mean())

        real_subsample = real[rng.choice(len(real), min(NUMBER_SUBSAMPLE_PER_CLASS, len(real)), replace=False)]
        synthetic_subsample = synthetic[rng.choice(len(synthetic), min(NUMBER_SUBSAMPLE_PER_CLASS, len(synthetic)),
                                                   replace=False)]
        accumulated["mmd"].append(maximum_mean_discrepancy(real_subsample, synthetic_subsample))
        if len(real_subsample) > PRDC_K and len(synthetic_subsample) > PRDC_K:
            for name, value in zip(("precision", "recall", "density", "coverage"),
                                   precision_recall_density_coverage(real_subsample, synthetic_subsample)):
                accumulated[name].append(value)

    result = {name: (float(numpy.mean(values)) if values else float("nan")) for name, values in accumulated.items()}
    result["c2st_auc"] = classifier_two_sample_test(x_test, x_synthetic)
    result.update(memorisation_measures(x_synthetic, y_synthetic, x_training, y_training))
    return result


def memorisation_measures(x_query, y_query, x_training, y_training):
    """Exact copies and distance to the closest record (DCR, Hamming count) in the real training fold."""
    closest = _nearest_distances(x_query, x_training)[:, 0]
    same_class = numpy.concatenate([_nearest_distances(x_query[y_query == label],
                                                       x_training[y_training == label])[:, 0] == 0
                                    for label in (0, 1)
                                    if (y_query == label).any() and (y_training == label).any()])
    return {"copy_rate": float((closest == 0).mean()),
            "copy_rate_sameclass": float(same_class.mean()),
            "dcr_median": float(numpy.median(closest)),
            "dcr_mean": float(closest.mean()),
            "dcr_percent": float(100.0 * closest.mean() / x_query.shape[1]),
            "distinct_frac": float(len(numpy.unique(x_query, axis=0)) / len(x_query))}


def real_reference_measures(x_training, y_training, x_test, y_test, class_counts, fold_index):
    """
    "Real reference" of the paper: a stratified sample of the real training fold with the synthetic
    class counts, scored with exactly the same code against the test fold. The memorisation entries
    refer to the real TEST fold against the whole training fold (what the paper reports).
    """
    rng = numpy.random.default_rng(100 + fold_index)
    # min(): with k = 2 folds a class of the test fold can be one sample larger than in the training fold
    index = numpy.concatenate([rng.choice(numpy.flatnonzero(y_training == label),
                                          min(int(number), int((y_training == label).sum())), replace=False)
                               for label, number in class_counts.items()])
    rest = numpy.setdiff1d(numpy.arange(len(y_training)), index)
    result = sample_level_measures(x_training[index], y_training[index], x_training[rest], y_training[rest],
                                   x_test, y_test, numpy.random.default_rng(fold_index))
    result.update(memorisation_measures(x_test, y_test, x_training, y_training))
    return result


def to_binary(data, name):
    """Float32 copy of the data; cells outside {0, 1} are clipped (as the paper did) with a warning."""
    data = numpy.asarray(data, dtype=numpy.float32)
    non_binary = int((~numpy.isin(data, [0, 1])).sum())
    if non_binary:
        logging.warning(f"\t\tFidelity: {non_binary} non-binary cells in the {name} data were rounded and "
                        f"clipped to [0, 1]; the fidelity measures assume binary features.")
        data = numpy.clip(numpy.rint(data), 0, 1)
    return data
