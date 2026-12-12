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
    import numpy
    import logging

except ImportError as error:
    print(error)
    sys.exit(-1)


class BalancedAccuracy:
    """
    Balanced accuracy computed from the class predictions: (TPR + TNR) / 2, with malware (label 1)
    as the positive class. A rate whose denominator is zero counts as 0, as in the paper's tables
    (computed there from the TruePositive/FalsePositive/TrueNegative/FalseNegative counts).
    """

    def get_metric(self, true_labels, predicted_labels):
        true_labels = numpy.asarray(true_labels).reshape(-1)
        predicted_labels = numpy.asarray(predicted_labels).reshape(-1)

        if len(true_labels) != len(predicted_labels):
            raise ValueError("BalancedAccuracy: true and predicted labels have different lengths.")

        true_positive = int(numpy.sum((true_labels == 1) & (predicted_labels == 1)))
        false_negative = int(numpy.sum((true_labels == 1) & (predicted_labels == 0)))
        true_negative = int(numpy.sum((true_labels == 0) & (predicted_labels == 0)))
        false_positive = int(numpy.sum((true_labels == 0) & (predicted_labels == 1)))

        true_positive_rate = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        true_negative_rate = true_negative / (true_negative + false_positive) if true_negative + false_positive else 0.0
        balanced_accuracy = (true_positive_rate + true_negative_rate) / 2

        logging.info(f"\t\t\t\t   {self.__class__.__name__}: {balanced_accuracy}")
        return balanced_accuracy
