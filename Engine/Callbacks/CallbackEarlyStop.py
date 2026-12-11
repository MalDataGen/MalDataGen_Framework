#!/usr/bin/env python3
# -- coding: utf-8 --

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
    import logging
    import warnings

    import tensorflow as tf

    ops = tf.keras.backend
    from tensorflow.keras.callbacks import Callback

except ImportError as error:
    print(error)
    sys.exit(-1)

# NOTE: `tensorflow.python.keras.utils.io_utils.print_msg` is an unstable,
# non-public path that no longer exists (or no longer exposes `print_msg`)
# once Keras 3 is installed as a standalone package. We no longer depend on
# it; user-facing messages below are emitted with plain `print`, which works
# identically across every TF/Keras version.

class EarlyStopping(Callback):
    """
    Stop training when a monitored metric has stopped improving.
    """

    def __new__(cls, *args, **kwargs):
        """
        Intercepta a criação da instância para permitir argumentos posicionais.
        Converte argumentos posicionais em nomeados.
        """
        if args and not kwargs:
            # Mapeamento de argumentos posicionais para nomeados
            positional_names = [
                'monitor',           # posição 0
                'min_delta',         # posição 1
                'patience',          # posição 2
                'verbose',           # posição 3
                'mode',              # posição 4
                'baseline',          # posição 5
                'restore_best_weights',  # posição 6
                'start_from_epoch'   # posição 7
            ]
            
            # Converter argumentos posicionais para kwargs
            for i, arg in enumerate(args):
                if i < len(positional_names):
                    kwargs[positional_names[i]] = arg
            
            # Log para debug
            logging.debug(f"Converted positional args to kwargs: {kwargs}")
        
        # Criar a instância normalmente
        return super().__new__(cls)

    def __init__(
            self,
            monitor="loss",
            min_delta=0,
            patience=0,
            verbose=0,
            mode="auto",
            baseline=None,
            restore_best_weights=False,
            start_from_epoch=0,
    ):
        super().__init__()

        # Initialize the parameters
        self.monitor = monitor
        self.patience = patience
        
        # CORREÇÃO: Converter verbose para inteiro
        try:
            self.verbose = int(verbose)
        except (TypeError, ValueError):
            self.verbose = 0
            warnings.warn(f"Verbose value '{verbose}' converted to 0")
        
        # CORREÇÃO: Tratar baseline corretamente
        self.baseline = self._sanitize_baseline(baseline)
        
        self.min_delta = abs(min_delta)
        self.wait = 0
        self.stopped_epoch = 0
        self.restore_best_weights = restore_best_weights
        self.best_weights = None
        self.start_from_epoch = start_from_epoch

        # Validate the mode argument
        if mode not in ["auto", "min", "max"]:
            warnings.warn(
                f"EarlyStopping mode {mode} is unknown, fallback to auto mode.",
                stacklevel=2,
            )
            mode = "auto"
        self.mode = mode
        self.monitor_op = None

    def _sanitize_baseline(self, baseline):
        """
        Sanitiza o valor do baseline, convertendo tipos inválidos para None.
        """
        if baseline is None:
            return None
        
        # Se for string
        if isinstance(baseline, str):
            baseline_lower = baseline.lower()
            if baseline_lower in ['none', 'null', 'false', 'true']:
                warnings.warn(f"Baseline received string '{baseline}', setting to None")
                return None
            try:
                return float(baseline)
            except ValueError:
                warnings.warn(f"Baseline string '{baseline}' cannot be converted to float, setting to None")
                return None
        
        # Se for booleano
        if isinstance(baseline, bool):
            warnings.warn(f"Baseline received boolean {baseline}, setting to None")
            return None
        
        # Se for número
        try:
            return float(baseline)
        except (TypeError, ValueError):
            warnings.warn(f"Baseline value {baseline} cannot be converted to float, setting to None")
            return None

    def _set_monitor_op(self):
        """Set the operation based on the mode (min/max/auto)"""
        
        if self.mode == "min":
            self.monitor_op = ops.less
        elif self.mode == "max":
            self.monitor_op = ops.greater
        else:
            metric_name = self.monitor.removeprefix("val_")
            
            if metric_name in ["loss", "mae", "mse", "rmse", "log_loss", 
                               "binary_crossentropy", "categorical_crossentropy",
                               "sparse_categorical_crossentropy", "huber_loss"]:
                self.monitor_op = ops.less
            elif metric_name in ["accuracy", "acc", "precision", "recall", 
                                 "f1_score", "f1", "auc", "auroc", "auprc",
                                 "top_k_categorical_accuracy", "categorical_accuracy",
                                 "sparse_categorical_accuracy"]:
                self.monitor_op = ops.greater
            else:
                warnings.warn(
                    f"Could not automatically determine direction for metric '{self.monitor}'. "
                    f"Defaulting to 'min' mode.",
                    stacklevel=2,
                )
                self.monitor_op = ops.less

        if self.monitor_op is None:
            raise ValueError(f"EarlyStopping callback received monitor={self.monitor} "
                             "but couldn't determine whether to maximize or minimize.")

        if self.monitor_op == ops.less:
            self.min_delta *= -1

    def on_train_begin(self, logs=None):
        """Initialize tracking variables when training begins"""
        self.wait = 0
        self.stopped_epoch = 0
        self.best = None
        self.best_weights = None
        self.best_epoch = 0
        logging.debug("Training started. Monitoring the metric: %s", self.monitor)

    def on_epoch_end(self, epoch, logs=None):
        """Check for improvement at the end of each epoch"""
        if self.monitor_op is None:
            self._set_monitor_op()

        current = self.get_monitor_value(logs)
        if current is None or epoch < self.start_from_epoch:
            logging.debug("No monitor value found or still in warm-up stage.")
            return

        if self.restore_best_weights and self.best_weights is None:
            self.best_weights = self.model.get_weights()
            self.best_epoch = epoch

        self.wait += 1
        
        if self._is_improvement(current, self.best):
            self.best = current
            self.best_epoch = epoch
            if self.restore_best_weights:
                self.best_weights = self.model.get_weights()
            if self.baseline is None or self._is_improvement(current, self.baseline):
                self.wait = 0
            logging.debug("Improvement found at epoch %d", epoch)
            return

        if self.wait >= self.patience and epoch > 0:
            self.stopped_epoch = epoch
            self.model.stop_training = True
            logging.debug("Patience exceeded, stopping training at epoch %d", epoch)

    def on_train_end(self, logs=None):
        """Restore weights and log when training ends"""
        # CORREÇÃO: Garantir que verbose seja inteiro para comparação
        verbose_val = int(self.verbose) if self.verbose is not None else 0
        
        if self.stopped_epoch > 0 and verbose_val > 0:
            print(f"Epoch {self.stopped_epoch + 1}: early stopping")
        if self.restore_best_weights and self.best_weights is not None:
            if verbose_val > 0:
                print(
                    "Restoring model weights from "
                    f"the best epoch: {self.best_epoch + 1}."
                )
            self.model.set_weights(self.best_weights)

    def get_monitor_value(self, logs):
        """Get the value of the monitored metric"""
        logs = logs or {}
        monitor_value = logs.get(self.monitor)
        if monitor_value is None:
            warnings.warn(
                f"Early stopping conditioned on metric {self.monitor} "
                "which is not available. "
                f"Available metrics are: {','.join(list(logs.keys()))}",
                stacklevel=2,
            )
        return monitor_value

    def _is_improvement(self, monitor_value, reference_value):
        """Check if there is an improvement"""
        if reference_value is None:
            return True
        
        try:
            monitor_val = float(monitor_value)
            ref_val = float(reference_value)
        except (TypeError, ValueError) as e:
            logging.warning(f"Cannot convert values to float: {e}")
            return False
        
        if isinstance(monitor_val, bool):
            monitor_val = 1.0 if monitor_val else 0.0
        
        if not isinstance(monitor_val, (int, float)) or not isinstance(ref_val, (int, float)):
            logging.warning(f"Non-numeric values: monitor={monitor_val}, ref={ref_val}")
            return False
        
        try:
            return self.monitor_op(monitor_val - self.min_delta, ref_val)
        except Exception as e:
            logging.error(f"Error in _is_improvement: {e}")
            return False
