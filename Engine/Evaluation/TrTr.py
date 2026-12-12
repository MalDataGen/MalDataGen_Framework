#!/usr/bin/env python3
# -*- coding: utf-8 -*-

__author__ = 'Synthetic Ocean AI - Team'
__email__ = 'syntheticoceanai@gmail.com'
__version__ = '{1}.{0}.{1}'
__initial_data__ = '2022/06/01'
__last_update__ = '2025/03/29'
__credits__ = ['Synthetic Ocean AI']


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
    import numpy
    import logging

except ImportError as error:
    print(error)
    sys.exit(-1)


class TrTr:

    def evaluation_TR_TR(self, dictionary_data, synthetic_data):
        """
        Real-data reference for TS-TR, with the protocol of the benchmark paper.

        "TR-TR" (size-matched): for each of `--trtr_repeats` seeds (0..n-1) the real TRAINING fold is
        subsampled, stratified and without replacement, to exactly the class counts of the synthetic
        set of this fold; the classifiers are trained on it and tested on the held-out real fold (the
        same test data as TS-TR). The metrics of the repeats are averaged. TR-TR and TS-TR therefore
        differ only in the origin of the training data.

        "TR-TR-Full": the classifiers are trained once on the whole real training fold (about four
        times the size of the synthetic set) and tested on the same held-out fold.

        Before this change the method trained on the whole training fold only, passed the labels as a
        column vector, and was never called from main.py, so "TR-TR" was all zeros in Results.json.

        Args:
            dictionary_data (dict): real folds ('x_training_real', 'y_training_real',
                                    'x_evaluation_real', 'y_evaluation_real').
            synthetic_data (dict): {class label: generated samples}; only the class counts are used.
        """
        number_repeats = getattr(self.arguments, "trtr_repeats", 5)
        if number_repeats <= 0:
            return

        logging.info("")
        logging.info("#################################################################################")
        logging.info("\tTR-TR: train on real (size-matched to the synthetic set), test on real")

        # row order of the saved data_training_fold_k.csv (see CrossValidation.py), so that the subsample of
        # each seed is the same as in the offline TR-TR of the paper; falls back to the shuffled fold
        suffix = "_file_order" if "x_training_real_file_order" in dictionary_data else ""
        x_training = numpy.asarray(dictionary_data['x_training_real' + suffix])
        y_training = numpy.asarray(dictionary_data['y_training_real' + suffix]).reshape(-1).astype(int)
        x_evaluation = numpy.asarray(dictionary_data['x_evaluation_real'])
        y_evaluation = numpy.asarray(dictionary_data['y_evaluation_real']).reshape(-1).astype(int)

        class_counts = {int(label): len(samples) for label, samples in synthetic_data.items()}
        for label, number in class_counts.items():
            available = int(numpy.sum(y_training == label))
            if number > available:
                # only possible with very few folds (k = 2): the test fold can be larger than the training fold
                logging.warning(f"\t\tTR-TR: class {label} has {number} synthetic samples but only {available} "
                                f"real training samples; the subsample uses all {available}.")
                class_counts[label] = available
        logging.info(f"\t\tTR-TR: class counts of the synthetic set: {class_counts}; {number_repeats} subsamples")

        fold = self.fold_number + 1
        accumulated = {}

        for seed in range(number_repeats):
            rng = numpy.random.default_rng(seed)
            index = numpy.concatenate([rng.choice(numpy.flatnonzero(y_training == label), size=number, replace=False)
                                       for label, number in class_counts.items()])
            classifiers = self.get_trained_classifiers(x_training[index], y_training[index],
                                                       numpy.float32, self.get_number_columns())

            for classifier_name, classifier_instance in zip(self._dictionary_classifiers_name, classifiers):
                label_predicted = numpy.asarray(classifier_instance.predict(x_evaluation)).reshape(-1)
                logging.info(f"\t\tTR-TR {classifier_name} (subsample seed {seed})")
                self.get_binary_metrics(y_evaluation, label_predicted, "TR-TR", classifier_name, fold)
                for metric, value in self._dictionary_metrics["TR-TR"][classifier_name][f"{fold}-Fold"].items():
                    accumulated.setdefault(classifier_name, {}).setdefault(metric, []).append(value)

        # mean over the subsamples
        for classifier_name, metrics in accumulated.items():
            for metric, values in metrics.items():
                self._dictionary_metrics["TR-TR"][classifier_name][f"{fold}-Fold"][metric] = float(numpy.mean(values))

        logging.info("\tTR-TR-Full: train on the whole real training fold, test on real")
        classifiers = self.get_trained_classifiers(x_training, y_training, numpy.float32, self.get_number_columns())
        for classifier_name, classifier_instance in zip(self._dictionary_classifiers_name, classifiers):
            label_predicted = numpy.asarray(classifier_instance.predict(x_evaluation)).reshape(-1)
            logging.info(f"\t\tTR-TR-Full {classifier_name}")
            self.get_binary_metrics(y_evaluation, label_predicted, "TR-TR-Full", classifier_name, fold)
