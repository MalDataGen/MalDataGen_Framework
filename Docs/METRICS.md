# How MalDataGen computes its metrics

This page describes the evaluation that `main.py` runs on each fold, and how it changed on
2026-12-11 to match the protocol of the benchmark paper. Before that, the paper's fidelity
measures, TR–TR, balanced accuracy, MCC and the n−1 standard deviation came from offline scripts run on the saved
`DataGenerated/` files. They are now computed by the framework itself.

## Per-fold pipeline

For each of the k stratified folds (`StratifiedKFold(k, shuffle=True, random_state=42)`, unchanged):

1. The generator is trained on the k−1 training partitions.
2. It generates one synthetic set with **the same number of samples per class as the held-out fold**.
3. That set is evaluated with:

| Results.json key | Train on | Test on | Notes |
|---|---|---|---|
| `TS-TR` | synthetic set | held-out real fold | utility |
| `TR-TS` | held-out real fold | synthetic set | plausibility (the generator never saw this real data) |
| `TR-TR` | stratified subsample of the real **training** fold with the synthetic class counts | held-out real fold | size-matched real reference; mean over `--trtr_repeats` subsamples (seeds 0…n−1, default 5) |
| `TR-TR-Full` | whole real training fold | held-out real fold | about 4× more training data than TR-TR |
| `FidelityMetrics/Synthetic` | — | — | fidelity of the synthetic set vs. the held-out fold; memorisation vs. the training fold |
| `FidelityMetrics/RealReference` | — | — | the same measures for a size-matched stratified sample of the real training fold |
| `DistanceMetrics` | — | — | legacy, only with `--legacy_distance_metrics True` |

Every classifier block stores, per fold, Accuracy, Precision, Recall, F1Score (malware = label 1 is the
positive class), Specificity, FPR, TNR, MSE, MAE, TP/FP/TN/FN, **BalancedAccuracy** = (TPR+TNR)/2 and
**MatthewsCorrelationCoefficient**, both from the class predictions. `Summary` stores the mean and the
**sample** standard deviation (n−1) over the folds.

## Fidelity and memorisation (`Engine/Metrics/Fidelity/FidelityMetrics.py`)

Every measure assumes binary features. Non-binary cells are rounded and clipped to [0, 1], and a warning is logged.

**Class-conditional all-pairs distances.** For each class, the expectation over *all* pairs is computed. It is then
weighted by the share of real samples in that class:

- `RS_*` = E d(real, synthetic) — the "real–synthetic distance" of the paper;
- `RR_*` = E d(real, real′) — the **Real–Real** reference (what a perfect generator would get for RS);
- `SS_*` = E d(synthetic, synthetic′) — diversity of the synthetic set;
- `Energy_*` = 2·RS − RR − SS.

The distances are Euclidean, Manhattan, Hamming (÷ number of features) and Jaccard. On binary data, Manhattan equals Hamming
× number of features. For Manhattan and Hamming, the energy only compares the per-class feature prevalences;
the Euclidean energy is a proper distance between distributions (it equals the MMD with a distance kernel).

**Sample-level measures**, per class against the held-out fold, then averaged over the two classes:

| key | measure |
|---|---|
| `prev_err` | mean \|q_j − p_j\| of the feature prevalences |
| `prev_err_rare` | the same over rare features (prevalence in (0, 5%) in the real training fold); NaN if a class has none |
| `cooc_err` | mean \|difference\| between the Pearson correlation matrices (features active in either set) |
| `mmd` | unbiased MMD², Gaussian kernel on the Hamming distance, bandwidth = median cross distance, ≤ 2000 samples/class |
| `precision`, `recall` | Kynkäänniemi et al. (2019), k = 5 |
| `density`, `coverage` | Naeem et al. (2020), k = 5 |
| `rare_cov`, `rare_cov_ref` | fraction of rare features seen at least once in the synthetic set / in the real fold |
| `rare_ratio` | mass of the rare features, synthetic / real |
| `c2st_auc` | 5-fold cross-validated AUC of a Random Forest that separates real (test fold) from synthetic, ≤ 5000 per side (0.5 = indistinguishable) |

**Memorisation**, against the real *training* fold. For `RealReference`, the real *test* fold is compared with the training fold.

| key | measure |
|---|---|
| `copy_rate`, `copy_rate_sameclass` | fraction of samples identical to a training sample (any class / same class) |
| `dcr_mean`, `dcr_median`, `dcr_percent` | distance to the closest training record (Hamming count; `dcr_percent` = mean / number of features × 100) |
| `distinct_frac` | distinct vectors / samples |

`--fidelity_exclude_features i j …` drops features from the fidelity measures only. The paper dropped index 277
(`FilesInsideAPK`) on the full KronoDroid Real Device, because it is 0 in every real sample and 1 in every synthetic sample.
The framework logs a warning when it finds such a feature. `--fidelity_metrics False` turns the whole block off.

Subsamples (MMD, PRDC, C2ST, real reference, TR–TR) are drawn with fixed seeds: `default_rng(k)`, `default_rng(100+k)` and seeds 0…n−1.
They are drawn from the fold **in the row order of the saved `data_*_fold_k.csv` files**, so a run gives the same values as
recomputing the measures from its saved files.

## What changed with respect to the earlier framework

| Before (runs used in the paper) | Now |
|---|---|
| `DistanceMetrics/R-S`: row *i* of the **training** fold (truncated) vs. row *i* of the class-ordered synthetic set. The result depends on the row order, and the generator is compared with its own training data | all-pairs, per class, vs. the **held-out** fold, plus the RR/SS references (`FidelityMetrics`) |
| `HammingDistance` divided the summed per-row distances by the number of **features** instead of the number of rows (old value = correct value × n_rows / n_features) | fixed (legacy block only) |
| `ManhattanDistance` sums over the rows and then averages over the features, so it equals n_rows × the row-mean Hamming distance and grows with the fold size | unchanged, legacy block only; do not compare it across datasets |
| `Supermetric` (RMSE, cosine, FCO, FDS, Wasserstein, Hellinger, Jaccard, mean of 4 groups); FCO/FDS used an unseeded `numpy.random` | legacy only (`--legacy_distance_metrics True`) |
| `TR-TR` never ran (commented out in `main.py`; all zeros) and, if enabled, trained on the whole fold with column-vector labels | size-matched `TR-TR` + `TR-TR-Full` |
| no balanced accuracy; the `MatthewsCorrelationCoefficient` class existed but was not registered | both stored for every scenario and classifier |
| `Summary.std` = population SD (`numpy.std`, n in the denominator) | sample SD (n−1) |
| no sample-level fidelity, memorisation or real reference | `FidelityMetrics` |

Not changed: the folds, the synthetic set size (= held-out fold class counts), the TS–TR and TR–TS protocols, and the
classifiers. The classifiers have no `random_state`: with `--seed` they are reproducible through the global NumPy seed. The
paper's offline TR–TR fixed `random_state` of the Random Forest, so TR–TR from the framework agrees with it up to
classifier randomness (≈ ±0.3 F1 points per fold on Adroit). The `AreaUnderCurve` class is still not used: the framework
stores no ROC-AUC.

Comparisons *across* datasets (Friedman/Nemenyi, Wilcoxon–Holm, dataset families, Spearman correlation between fidelity
and utility, "hits") need several runs and are not part of a single run. The paper computed them with separate analysis
scripts from the `Results.json` files and from the `FidelityMetrics` values above.

## Cost

The fidelity block adds a few seconds per fold on the reduced datasets. On the full datasets with thousands of features it
takes longer (mainly C2ST and the co-occurrence matrix). TR–TR trains every selected classifier `--trtr_repeats` + 1
extra times per fold. Use `--trtr_repeats 0` or `--fidelity_metrics False` to skip them.
