#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from Tools.ClusteringVisualizer import ClusteringVisualizer

# MIT License
#
# Copyright (c) 2025 2025 MalDataGen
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

try:
    import sys
    import os
    import argparse
    import logging
    from dataclasses import dataclass
    from typing import Optional

    import numpy as np
    import pandas as pd

    from Engine.DataIO.CSVLoader import CSVDataProcessor
    from Tools.PlotHeatMap import HeatmapComparator

    from Tools.PlotTrainingCurve import PlotTrainingCurve

    from Tools.PlotDistanceMetrics import PlotDistanceMetrics
    from Tools.PlotConfusionMatrix import PlotConfusionMatrix
    import Tools.config as config
    from Tools.PlotClasssificationMetrics import PlotClassificationMetrics
    from plots_svm import plot_heatmap_svm
except ImportError as error:
    print(error)
    sys.exit(-1)


# Maximum number of feature columns rendered in a heatmap.
MAX_HEATMAP_COLS = 150

# Maximum number of sample rows rendered in a heatmap.
# Keeps the PDF small and the visual structure readable.
MAX_HEATMAP_ROWS = 1000

# Must match the seed used by @StratifiedData in main.py so the
# fallback reconstruction of the evaluation split is deterministic.
CV_RANDOM_STATE = 42

# Must match the label column used by the pipeline.
LABEL_COLUMN = "class"


def list_of_strs(arg):
    return list(map(str, arg.split(',')))


@dataclass
class Arguments:
    data_load_label_column: str = LABEL_COLUMN
    data_load_max_samples: int = -1
    data_load_max_columns: int = -1
    data_load_start_column: int = 0
    data_load_end_column: int = 50
    data_load_path_file_input: str = ''
    data_load_path_file_output: str = ''
    data_load_exclude_columns: list = None
    number_samples_per_class: dict = None


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def _cap_rows(arr, max_rows):
    """Subsample rows (samples) to at most max_rows, deterministically."""
    if arr is None or max_rows is None or arr.shape[0] <= max_rows:
        return arr
    rng = np.random.default_rng(42)
    idx = rng.choice(arr.shape[0], max_rows, replace=False)
    return arr[idx]


def _normalise_label_column(path: str, target: str = LABEL_COLUMN) -> str:
    """
    Ensure the CSV at `path` has its last column named `target`.
    Returns the path to a normalised copy if a rename was needed,
    otherwise returns the original path.
    """
    import tempfile
    with open(path, "r") as f:
        header = f.readline().rstrip("\n").split(",")
    if header[-1] == target:
        return path

    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[-1]: target})
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, dir=os.path.dirname(path)
    )
    df.to_csv(tmp.name, index=False)
    return tmp.name


def _load_label_slices(path: str, max_cols=None, max_rows=None,
                       label_column=LABEL_COLUMN):
    normalised = _normalise_label_column(path, target=label_column)
    processor = CSVDataProcessor(Arguments(data_load_path_file_input=normalised,
                                           data_load_path_file_output='',
                                           data_load_label_column=label_column))
    processor.load_csv()
    number_columns = processor.get_number_columns()
    if max_cols is not None:
        number_columns = min(number_columns, max_cols)

    def _safe_get(label):
        try:
            arr = processor.get_features_by_label(label)
        except Exception as exc:
            logging.warning("get_features_by_label(%s) failed for %s: %s", label, path, exc)
            return None
        if arr is None or arr.size == 0:
            return None
        arr = arr[:, :number_columns]
        arr = _cap_rows(arr, max_rows)
        return arr

    return _safe_get(1), _safe_get(0), number_columns


def _load_full_dataset(path: str):
    """Load the full CSV with pandas, returning (X, y)."""
    df = pd.read_csv(path)
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Label column '{LABEL_COLUMN}' not found in {path}")
    y = df[LABEL_COLUMN].to_numpy().astype(int)
    X = df.drop(columns=[LABEL_COLUMN]).to_numpy()
    return X, y


def _reconstruct_eval_split(dataset_path: str, fold_idx: int, n_splits: int):
    """
    Fallback: reconstruct the evaluation split for fold_idx using the same
    StratifiedKFold configuration assumed by main.py.
    """
    try:
        from sklearn.model_selection import StratifiedKFold
        X, y = _load_full_dataset(dataset_path)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                              random_state=CV_RANDOM_STATE)
        for k, (_, eval_idx) in enumerate(skf.split(X, y)):
            if k == fold_idx:
                return X[eval_idx], y[eval_idx]
    except Exception as exc:
        logging.error("Failed to reconstruct eval split for fold %d: %s", fold_idx, exc)
    return None, None


def _slices_from_arrays(X, y, max_cols=None, max_rows=None):
    """Split an (X, y) pair into positive / negative feature slices."""
    def _slice(label):
        mask = (y == label)
        if not np.any(mask):
            return None
        arr = X[mask]
        if max_cols is not None:
            arr = arr[:, :max_cols]
        arr = _cap_rows(arr, max_rows)
        return arr
    n_cols = X.shape[1] if max_cols is None else min(X.shape[1], max_cols)
    return _slice(1), _slice(0), n_cols


def _load_eval_slices(dataset_path: str, fold_idx: int, n_folds: int,
                      max_cols: Optional[int] = None,
                      max_rows: Optional[int] = None,
                      eval_path: Optional[str] = None):
    """
    Prefer the persisted per-fold eval file if it exists; otherwise reconstruct
    the eval split from the full dataset using StratifiedKFold.
    """
    if eval_path is not None and os.path.isfile(eval_path):
        logging.info("[fold %d] using persisted eval split: %s", fold_idx, eval_path)
        return _load_label_slices(eval_path, max_cols=max_cols, max_rows=max_rows)

    logging.info("[fold %d] reconstructing eval split from %s", fold_idx, dataset_path)
    X_eval, y_eval = _reconstruct_eval_split(dataset_path, fold_idx, n_folds)
    if X_eval is None:
        return None, None, 0
    return _slices_from_arrays(X_eval, y_eval, max_cols=max_cols, max_rows=max_rows)


# ---------------------------------------------------------------------------
# Safe plotting
# ---------------------------------------------------------------------------

def _safe_heatmap_plot(comparator, *matrices, label: str = ""):
    try:
        comparator.plot(*matrices)
        return True
    except ValueError as exc:
        logging.error("Heatmap save failed%s: %s", f" ({label})" if label else "", exc)
        try:
            comparator.show_difference_matrix = False
            comparator.plot(*matrices)
            logging.info("Recovered by disabling difference matrix%s",
                         f" ({label})" if label else "")
            return True
        except Exception as exc2:
            logging.error("Heatmap retry also failed%s: %s",
                          f" ({label})" if label else "", exc2)
            return False
    except Exception as exc:
        logging.error("Unexpected heatmap error%s: %s",
                      f" ({label})" if label else "", exc)
        return False


def _plot_one_class_comparison(real, synth, class_label: int, class_name: str,
                               output_file: str):
    if real is None or synth is None:
        logging.warning("Skipping %s: real=%s synth=%s", class_name,
                        None if real is None else real.shape,
                        None if synth is None else synth.shape)
        return

    # Cap rows on both sides to the same maximum so shapes match exactly.
    real = _cap_rows(real, MAX_HEATMAP_ROWS)
    synth = _cap_rows(synth, MAX_HEATMAP_ROWS)

    shapes_match = (real.shape == synth.shape)
    if not shapes_match:
        logging.warning("Shape mismatch for %s after row cap: real=%s synth=%s "
                        "— using min rows",
                        class_name, real.shape, synth.shape)
        n = min(real.shape[0], synth.shape[0])
        rng = np.random.default_rng(42)
        real = real[rng.choice(real.shape[0], n, replace=False)]
        synth = synth[rng.choice(synth.shape[0], n, replace=False)]
        shapes_match = True

    comparator = HeatmapComparator(
        figure_size=(16, 8),
        color_map='coolwarm',
        titles=(f'Real Eval Split ({class_name}, label={class_label})',
                f'Synthetic ({class_name}, label={class_label})'),
        linewidths=0,
        linecolor='black',
        x_tick_labels=False,
        y_tick_labels=False,
        annotations=False,
        font_scale=1.2,
        color_bar=True,
        color_bar_label="Value Intensity",
        normalize=True,
        grid_shape=(1, 3),
        export_path=f'{output_file}_{class_name}_class.pdf',
        tight_layout=True,
        style="whitegrid",
        show_difference_matrix=shapes_match,
    )
    _safe_heatmap_plot(comparator, real, synth,
                       label=f"comparison class={class_name}")


def plot_heatmaps_from_dataset_comparison(dataset_path: str,
                                          synthetic_path: str,
                                          output_file: str,
                                          fold_idx: int,
                                          n_folds: int,
                                          eval_path: Optional[str] = None):
    """
    Produce TWO comparison figures per fold:
        <output_file>_Positive_class.pdf
        <output_file>_Negative_class.pdf

    Real side = the fold's evaluation split.
    Synthetic side = the synthetic data generated for that fold.
    Both sides are capped to MAX_HEATMAP_ROWS on the sample axis.
    """
    real_pos, real_neg, _ = _load_eval_slices(
        dataset_path, fold_idx, n_folds,
        max_cols=MAX_HEATMAP_COLS, max_rows=MAX_HEATMAP_ROWS,
        eval_path=eval_path,
    )
    synth_pos, synth_neg, _ = _load_label_slices(
        synthetic_path, max_cols=MAX_HEATMAP_COLS, max_rows=MAX_HEATMAP_ROWS,
    )

    logging.info(
        "Comparison (fold %d) — real eval pos=%s neg=%s | synth pos=%s neg=%s",
        fold_idx,
        None if real_pos is None else real_pos.shape,
        None if real_neg is None else real_neg.shape,
        None if synth_pos is None else synth_pos.shape,
        None if synth_neg is None else synth_neg.shape,
    )

    _plot_one_class_comparison(real_pos, synth_pos,
                               class_label=1, class_name="Positive",
                               output_file=output_file)
    _plot_one_class_comparison(real_neg, synth_neg,
                               class_label=0, class_name="Negative",
                               output_file=output_file)


def plot_heatmaps_from_dataset(dataset_path: str, output_file: str):
    """
    Disabled: the positive and negative slices of a single dataset have
    different row counts, which HeatmapComparator rejects. Skipping
    until the comparator supports unequal shapes.
    """
    logging.info("plot_heatmaps_from_dataset skipped for %s", dataset_path)
    return


def plot_clusters_from_dataset(dataset_path: str, output_file: str,
                               cluster_algo: str = 'agglo',
                               reduction_algo: str = 'pca',
                               n_clusters: int = 8,
                               n_components: int = 2):
    processor = CSVDataProcessor(Arguments(data_load_path_file_input=dataset_path,
                                           data_load_path_file_output=''))
    processor.load_csv()
    X = processor.get_features_by_label(1)
    if X is None or X.size == 0:
        logging.warning("No positive samples in %s — skipping cluster plot", dataset_path)
        return
    number_cols = min(processor.get_number_columns(), MAX_HEATMAP_COLS)
    X = X[:, :number_cols]
    X = _cap_rows(X, MAX_HEATMAP_ROWS)

    visualizer = ClusteringVisualizer(
        cluster_algo=cluster_algo,
        reduction_algo=reduction_algo,
        number_clusters=n_clusters,
        number_components=n_components,
        random_state=42,
        point_size=50,
        color_map='viridis',
        title_font_size=14,
        show_legend=True,
        export_path=output_file
    )
    X_scaled = visualizer.preprocess(X)
    visualizer.cluster(X_scaled)
    visualizer.plot_clusters()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Plots SynDataGen')

    parser.add_argument("--results", "-r", nargs="+", type=list_of_strs, required=True)
    parser.add_argument("--training", "-t", nargs='+', type=str, required=False)
    parser.add_argument("--title", "-i", nargs='+', type=str, default=[""])
    parser.add_argument("--folds", "-k", nargs='+', type=int, default=5)
    parser.add_argument("--dataset", "-d", nargs='+', type=str, required=True)
    parser.add_argument("--output_dir", "-o", nargs='+', type=str, required=True)
    parser.add_argument("--model", "-m", nargs='+', type=str, default="none")
    parser.add_argument("--f_plot", "-f_pl", action='store_true')
    args = parser.parse_args()
    args.results = args.results[0]

    if args.f_plot:
        PlotClassificationMetrics(input_files=[args.results[-1]], title=" - ".join(args.title))
        PlotDistanceMetrics(input_files=[args.results[-1]], title=" - ".join(args.title))
        PlotConfusionMatrix(input_file=args.results[-1], title=" - ".join(args.title))
        output = args.output_dir
        plot_heatmap_svm(input_files=args.results, title="/".join(output[0].split("/")[:2]))
    else:
        PlotClassificationMetrics(input_files=args.results, title=" - ".join(args.title))
        PlotDistanceMetrics(input_files=args.results, title=" - ".join(args.title))
        PlotConfusionMatrix(input_file=args.results[0], title=" - ".join(args.title))

    if args.training:
        PlotTrainingCurve(input_file=args.training, title=" - ".join(args.title))

    dataset_path = args.dataset[0]
    if os.path.isdir(dataset_path):
        logging.error("--dataset points to a directory: %s", dataset_path)
        return 1
    if not os.path.isfile(dataset_path):
        logging.error("--dataset file not found: %s", dataset_path)
        return 1

    output_dir = args.output_dir[0]
    eval_dir = os.path.join(output_dir, "EvaluationResults")
    os.makedirs(eval_dir, exist_ok=True)

    # Full-dataset heatmap is disabled for now.
    plot_heatmaps_from_dataset(
        dataset_path,
        os.path.join(eval_dir, "heat_map_original_data.pdf"),
    )

    n_folds = args.folds[0]

    for k in range(n_folds):
        synth_path = os.path.join(
            output_dir, "DataGenerated",
            f"DataOutput_K_fold_{k}_{args.model[0]}.txt",
        )
        if not os.path.isfile(synth_path):
            logging.warning("[fold %d] generated file not found: %s — skipping", k, synth_path)
            continue

        eval_path = os.path.join(
            output_dir, "DataGenerated",
            f"data_evaluation_fold_{k+1}.csv",
        )

        logging.info("[fold %d] processing %s", k, synth_path)

        # Per-fold synthetic heatmap (disabled, same reason as original).
        plot_heatmaps_from_dataset(
            synth_path,
            os.path.join(eval_dir, f"heat_map_k_{k}.pdf"),
        )

        # Per-fold comparison: real EVAL split vs synthetic.
        plot_heatmaps_from_dataset_comparison(
            dataset_path=dataset_path,
            synthetic_path=synth_path,
            output_file=os.path.join(eval_dir, f"Comparison_heat_map_k_{k}"),
            fold_idx=k,
            n_folds=n_folds,
            eval_path=eval_path if os.path.isfile(eval_path) else None,
        )

    plot_clusters_from_dataset(
        dataset_path=dataset_path,
        output_file=os.path.join(eval_dir, "ClusterMapOriginalDataPositiveMalware.pdf"),
        cluster_algo='agglo',
        reduction_algo='pca',
        n_clusters=5,
        n_components=2,
    )

    return 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    sys.exit(main())
