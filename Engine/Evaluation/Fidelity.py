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

try:
    import sys
    import time
    import numpy
    import logging

    from Engine.Metrics.Fidelity.FidelityMetrics import to_binary
    from Engine.Metrics.Fidelity.FidelityMetrics import sample_level_measures
    from Engine.Metrics.Fidelity.FidelityMetrics import real_reference_measures
    from Engine.Metrics.Fidelity.FidelityMetrics import pairwise_distances_per_class

except ImportError as error:
    print(error)
    sys.exit(-1)


class Fidelity:

    def evaluation_fidelity(self, dictionary_data, synthetic_data):
        """
        Fidelity and memorisation of the synthetic set of this fold, with the protocol of the paper
        (see Engine/Metrics/Fidelity/FidelityMetrics.py and Docs/METRICS.md). Results go to
        Results.json -> "FidelityMetrics" -> "Synthetic" / "RealReference" -> "<k>-Fold".
        """
        if not getattr(self.arguments, "fidelity_metrics", True):
            return

        start = time.time()
        logging.info("")
        logging.info("#################################################################################")
        logging.info("\tFidelity: synthetic vs. held-out real fold (memorisation vs. real training fold)")

        fold = self.fold_number + 1
        # row order of the saved fold files (see CrossValidation.py), falling back to the shuffled folds
        suffix = "_file_order" if "x_training_real_file_order" in dictionary_data else ""
        x_training = to_binary(dictionary_data['x_training_real' + suffix], "real training")
        y_training = numpy.asarray(dictionary_data['y_training_real' + suffix]).reshape(-1).astype(int)
        x_test = to_binary(dictionary_data['x_evaluation_real' + suffix], "real test")
        y_test = numpy.asarray(dictionary_data['y_evaluation_real' + suffix]).reshape(-1).astype(int)

        labels, samples = [], []
        for label, generated in synthetic_data.items():
            generated = numpy.asarray(generated)
            labels.append(numpy.full(len(generated), int(label)))
            samples.append(generated)
        x_synthetic = to_binary(numpy.vstack(samples), "synthetic")
        y_synthetic = numpy.concatenate(labels)

        keep = numpy.ones(x_test.shape[1], bool)
        excluded = [i for i in getattr(self.arguments, "fidelity_exclude_features", []) or [] if 0 <= i < len(keep)]
        keep[excluded] = False
        if excluded:
            logging.info(f"\t\tFidelity: features excluded from the fidelity measures: {excluded}")

        # warn about features that are constant in the real data but differ in the synthetic set: they make
        # the sets trivially separable (C2ST, MMD), e.g. FilesInsideAPK on the full KronoDroid Real Device
        real_all = numpy.vstack([x_training, x_test])
        constant = numpy.flatnonzero(keep & (real_all.min(0) == real_all.max(0))
                                     & (numpy.abs(x_synthetic.mean(0) - real_all[0]) > 0.5))
        if len(constant):
            logging.warning(f"\t\tFidelity: features constant in the real data but mostly different in the synthetic "
                            f"data (consider --fidelity_exclude_features): {constant.tolist()}")

        x_training, x_test, x_synthetic = x_training[:, keep], x_test[:, keep], x_synthetic[:, keep]
        results = self._dictionary_metrics["FidelityMetrics"]

        distances = pairwise_distances_per_class(x_test, y_test, x_synthetic, y_synthetic)
        for expectation, values in distances.items():
            for name, value in values.items():
                results["Synthetic"][f"{fold}-Fold"][f"{expectation}_{name}"] = value

        measures = sample_level_measures(x_synthetic, y_synthetic, x_training, y_training, x_test, y_test,
                                         numpy.random.default_rng(fold))
        results["Synthetic"][f"{fold}-Fold"].update(measures)

        class_counts = dict(zip(*numpy.unique(y_synthetic, return_counts=True)))
        results["RealReference"][f"{fold}-Fold"].update(
            real_reference_measures(x_training, y_training, x_test, y_test, class_counts, fold))

        for name in ("RS_Euclidean", "RR_Euclidean", "Energy_Euclidean", "mmd", "c2st_auc", "prev_err",
                     "copy_rate", "dcr_percent"):
            logging.info(f"\t\t\t   {name}: {results['Synthetic'][f'{fold}-Fold'][name]:.6f}")
        logging.info(f"\t\tFidelity measures computed in {time.time() - start:.1f} s")
