#!/usr/bin/env python3
# -*- coding: utf-8 -*-

__author__ = 'Kayuã Oleques Paim'
__email__ = 'kayuaolequesp@gmail.com'
__version__ = '{1}.{0}.{1}'
__initial_data__ = '2022/06/01'
__last_update__ = '2026/08/31'
__credits__ = ['Kayuã Oleques']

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
    import json
    import os
    import sys

    import numpy
    import tensorflow

    from tensorflow.keras import Model
    from tensorflow.keras.metrics import Mean
    from tensorflow.keras.models import model_from_json
    from tensorflow.keras.utils import to_categorical

except ImportError as error:
    print(error)
    sys.exit(-1)


class VAELatentDiffusionAlgorithm(Model):
    """
    Implements a Variational AutoEncoder (VAE) model for generating synthetic data.

    The model includes an encoder and a decoder for encoding input data and
    reconstructing it from a learned latent space. During training it minimizes
    the negative ELBO composed of:

        reconstruction_loss + KL(q(z|x) || N(0, I))

    This implementation assumes a Bernoulli reconstruction likelihood, i.e. the
    input features are scaled to [0, 1] and the decoder output is compatible
    with binary cross-entropy (normally a sigmoid output layer).
    """

    # Bounds used only to keep exp(log_variance) numerically stable.
    _LOG_VARIANCE_MIN = -10.0
    _LOG_VARIANCE_MAX = 10.0

    def __init__(self,
                 encoder_model,
                 decoder_model,
                 loss_function,
                 latent_dimension,
                 decoder_latent_dimension,
                 latent_mean_distribution,
                 latent_stander_deviation,
                 file_name_encoder,
                 file_name_decoder,
                 models_saved_path,
                 *args,
                 **kwargs):
        """Initialize the VAE wrapper."""
        super().__init__(*args, **kwargs)

        if latent_dimension <= 0:
            raise ValueError("latent_dimension must be greater than zero.")

        if decoder_latent_dimension <= 0:
            raise ValueError("decoder_latent_dimension must be greater than zero.")

        if latent_stander_deviation <= 0:
            raise ValueError("latent_stander_deviation must be greater than zero.")

        self._encoder = encoder_model
        self._decoder = decoder_model

        # Kept for API/backward compatibility. The VAE train_step below uses
        # element-wise BCE because it needs explicit control over ELBO reduction.
        self._loss_function = loss_function

        self._total_loss_tracker = Mean(name="loss")
        self._reconstruction_loss_tracker = Mean(name="reconstruction_loss")
        self._kl_loss_tracker = Mean(name="kl_loss")

        self._latent_mean_distribution = latent_mean_distribution
        self._latent_stander_deviation = latent_stander_deviation
        self._latent_dimension = latent_dimension
        self._decoder_latent_dimension = decoder_latent_dimension

        self._file_name_encoder = file_name_encoder
        self._file_name_decoder = file_name_decoder
        self._models_saved_path = models_saved_path

    @staticmethod
    def _sum_non_batch_dimensions(values):
        """Sum every dimension except the batch dimension."""
        reduction_axes = tensorflow.range(1, tensorflow.rank(values))
        return tensorflow.reduce_sum(values, axis=reduction_axes)

    @tensorflow.function
    def train_step(self, batch):
        """
        Perform one VAE optimization step.

        Important:
            The reconstruction target of an autoencoder is x itself. Therefore
            batch_y is deliberately not used as the reconstruction target.

        Args:
            batch:
                Data supplied by Keras. It may be x alone or a tuple such as
                (x, y) / (x, y, sample_weight).

        Returns:
            dict: Running means for total, reconstruction, and KL losses.
        """
        # Keras preserves nested model inputs. In this project the training call
        # supplies the conditional VAE input as (features, labels), so
        # unpack_x_y_sample_weight() returns:
        #
        #     encoder_inputs = (features, labels)
        #
        # rather than returning labels as the supervised y target. The complete
        # structure must be passed to the encoder, but only the feature tensor is
        # the reconstruction target.
        encoder_inputs, _, _ = tensorflow.keras.utils.unpack_x_y_sample_weight(batch)

        # tf.nest.flatten works for both a single Tensor and nested inputs such
        # as (features, labels). For the current CVAE contract, the first tensor
        # is always the data vector to reconstruct.
        reconstruction_source = tensorflow.nest.flatten(encoder_inputs)[0]

        with tensorflow.GradientTape() as tape:
            # -------------------------------------------------------------
            # Encoder
            # -------------------------------------------------------------
            latent_mean, latent_log_variation, latent, label = self._encoder(
                encoder_inputs,
                training=True,
            )

            latent_mean = tensorflow.convert_to_tensor(latent_mean)
            latent_log_variation = tensorflow.convert_to_tensor(latent_log_variation)

            # Fail explicitly on NaN/Inf instead of allowing them to contaminate
            # the whole optimization trajectory.
            tensorflow.debugging.check_numerics(
                latent_mean,
                "latent_mean contains NaN or Inf.",
            )
            tensorflow.debugging.check_numerics(
                latent_log_variation,
                "latent_log_variation contains NaN or Inf.",
            )

            # exp(log_variance) can explode very quickly. Clipping here keeps
            # the KL computation numerically bounded while preserving the usual
            # VAE expression in the normal operating region.
            latent_log_variation_safe = tensorflow.clip_by_value(
                latent_log_variation,
                self._LOG_VARIANCE_MIN,
                self._LOG_VARIANCE_MAX,
            )

            # -------------------------------------------------------------
            # Decoder
            # -------------------------------------------------------------
            reconstruction_data = self._decoder(
                [latent, label],
                training=True,
            )

            reconstruction_data = tensorflow.convert_to_tensor(reconstruction_data)
            reconstruction_target = tensorflow.cast(
                reconstruction_source,
                reconstruction_data.dtype,
            )

            # Catch architecture/data mismatches with a direct error instead of
            # allowing TensorFlow broadcasting or an opaque BCE failure.
            tensorflow.debugging.assert_equal(
                tensorflow.shape(reconstruction_target),
                tensorflow.shape(reconstruction_data),
                message=(
                    "The VAE reconstruction target and decoder output must have "
                    "the same shape."
                ),
            )

            tensorflow.debugging.check_numerics(
                reconstruction_data,
                "reconstruction_data contains NaN or Inf.",
            )

            # -------------------------------------------------------------
            # Reconstruction loss
            # -------------------------------------------------------------
            # Keras backend BCE is element-wise, allowing us to calculate the
            # Bernoulli negative log-likelihood per sample correctly.
            reconstruction_elementwise = tensorflow.keras.backend.binary_crossentropy(
                reconstruction_target,
                reconstruction_data,
            )

            reconstruction_per_sample = self._sum_non_batch_dimensions(
                reconstruction_elementwise
            )

            reconstruction_loss = tensorflow.reduce_mean(
                reconstruction_per_sample
            )

            # -------------------------------------------------------------
            # KL divergence
            # KL(q(z|x) || N(0, I)) =
            # -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
            # -------------------------------------------------------------
            kl_per_latent_dimension = -0.5 * (
                1.0
                + latent_log_variation_safe
                - tensorflow.square(latent_mean)
                - tensorflow.exp(latent_log_variation_safe)
            )

            kl_per_sample = self._sum_non_batch_dimensions(
                kl_per_latent_dimension
            )

            kl_divergence_loss = tensorflow.reduce_mean(kl_per_sample)

            # -------------------------------------------------------------
            # Negative ELBO
            # -------------------------------------------------------------
            total_loss = reconstruction_loss + kl_divergence_loss

            tensorflow.debugging.check_numerics(
                total_loss,
                "VAE total loss contains NaN or Inf.",
            )

        # -------------------------------------------------------------
        # Backpropagation
        # -------------------------------------------------------------
        gradients = tape.gradient(total_loss, self.trainable_weights)

        # Some architectures can contain disconnected/non-trainable paths.
        # Filtering None gradients avoids apply_gradients failures without
        # silently inventing zero gradients.
        gradients_and_variables = [
            (gradient, variable)
            for gradient, variable in zip(gradients, self.trainable_weights)
            if gradient is not None
        ]

        if not gradients_and_variables:
            raise ValueError(
                "No gradients were produced. Check whether the encoder and decoder "
                "are connected to total_loss and contain trainable variables."
            )

        self.optimizer.apply_gradients(gradients_and_variables)

        # -------------------------------------------------------------
        # Metrics
        # -------------------------------------------------------------
        self._total_loss_tracker.update_state(total_loss)
        self._reconstruction_loss_tracker.update_state(reconstruction_loss)
        self._kl_loss_tracker.update_state(kl_divergence_loss)

        return {
            "loss": self._total_loss_tracker.result(),
            "reconstruction_loss": self._reconstruction_loss_tracker.result(),
            "kl_loss": self._kl_loss_tracker.result(),
        }

    def get_decoder_trained(self):
        return self._decoder

    def get_encoder_trained(self):
        return self._encoder

    def create_embedding(self, data):
        """
        Generate latent-space embeddings using the trained encoder.

        Args:
            data (ndarray): Input data to encode.

        Returns:
            ndarray: Latent mean representations.
        """
        return self._encoder.predict(data, batch_size=32, verbose=0)[0]

    def get_samples(self, number_samples_per_class):
        """
        Generate synthetic samples for each specified class.

        Args:
            number_samples_per_class (dict):
                Expected structure:
                {
                    "classes": {class_label: number_of_samples, ...},
                    "number_classes": total_number_of_classes
                }

        Returns:
            dict: Generated samples grouped by class label.
        """
        generated_data = {}

        for label_class, number_instances in number_samples_per_class["classes"].items():
            label_samples_generated = to_categorical(
                [label_class] * number_instances,
                num_classes=number_samples_per_class["number_classes"],
            ).astype(numpy.float32)

            latent_noise = numpy.random.normal(
                loc=self._latent_mean_distribution,
                scale=self._latent_stander_deviation,
                size=(number_instances, self._decoder_latent_dimension),
            ).astype(numpy.float32)

            generated_samples = self._decoder.predict(
                [latent_noise, label_samples_generated],
                verbose=0,
            )

            # Preserved from the original implementation for discrete/binary data.
            generated_data[label_class] = numpy.rint(generated_samples)

        return generated_data

    def generate_synthetic_data(self, number_samples_generate, labels, latent_dimension=None):
        """
        Generate synthetic data using the trained decoder.

        Args:
            number_samples_generate (int): Number of samples to generate.
            labels: Scalar label or label tensor expected by the decoder.
            latent_dimension (int, optional): Latent dimension. If omitted,
                decoder_latent_dimension is used.

        Returns:
            tf.Tensor: Synthetic data generated by the decoder.
        """
        if number_samples_generate <= 0:
            raise ValueError("number_samples_generate must be greater than zero.")

        if latent_dimension is None:
            latent_dimension = self._decoder_latent_dimension

        if latent_dimension <= 0:
            raise ValueError("latent_dimension must be greater than zero.")

        random_noise_generate = tensorflow.random.normal(
            shape=(number_samples_generate, latent_dimension),
            mean=self._latent_mean_distribution,
            stddev=self._latent_stander_deviation,
            dtype=tensorflow.float32,
        )

        labels_tensor = tensorflow.convert_to_tensor(labels)

        # Preserve the original scalar-label behavior while also accepting a
        # caller-provided batch of labels/conditioning vectors.
        if labels_tensor.shape.rank == 0:
            label_list = tensorflow.fill(
                (number_samples_generate, 1),
                tensorflow.cast(labels_tensor, tensorflow.float32),
            )
        else:
            label_list = tensorflow.cast(labels_tensor, tensorflow.float32)

            # For a 1-D vector containing one label per sample, use shape (N, 1).
            if label_list.shape.rank == 1:
                label_list = tensorflow.reshape(label_list, (-1, 1))

        synthetic_data = self._decoder(
            [random_noise_generate, label_list],
            training=False,
        )

        return synthetic_data

    @property
    def metrics(self):
        """Return metrics tracked by Keras during fit/evaluate."""
        return [
            self._total_loss_tracker,
            self._reconstruction_loss_tracker,
            self._kl_loss_tracker,
        ]

    def save_model(self, directory, file_name):
        """
        Save encoder and decoder architecture/weights.

        Args:
            directory (str): Destination directory.
            file_name (str): Base name used for both models.
        """
        os.makedirs(directory, exist_ok=True)

        encoder_file_name = os.path.join(directory, f"fold_{file_name}_encoder")
        decoder_file_name = os.path.join(directory, f"fold_{file_name}_decoder")

        self._save_model_to_json(self._encoder, f"{encoder_file_name}.json")
        self._encoder.save_weights(f"{encoder_file_name}.weights.h5")

        self._save_model_to_json(self._decoder, f"{decoder_file_name}.json")
        self._decoder.save_weights(f"{decoder_file_name}.weights.h5")

    @staticmethod
    def _save_model_to_json(model, file_path):
        """Save a Keras model architecture to JSON."""
        with open(file_path, "w", encoding="utf-8") as json_file:
            json.dump(model.to_json(), json_file)

    @staticmethod
    def _load_model_from_json_and_weights(base_path):
        """Load a model previously saved by save_model()."""
        json_path = f"{base_path}.json"
        weights_path = f"{base_path}.weights.h5"

        if not os.path.isfile(json_path):
            raise FileNotFoundError(f"Model architecture not found: {json_path}")

        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Model weights not found: {weights_path}")

        with open(json_path, "r", encoding="utf-8") as json_file:
            serialized_model = json.load(json_file)

        model = model_from_json(serialized_model)
        model.load_weights(weights_path)
        return model

    def load_models(self, directory, file_name):
        """
        Load encoder and decoder saved by save_model().

        The method first looks for the current ``fold_<name>_*`` convention and
        falls back to the older ``<name>_*`` convention for compatibility.
        """
        current_encoder_base = os.path.join(directory, f"fold_{file_name}_encoder")
        current_decoder_base = os.path.join(directory, f"fold_{file_name}_decoder")

        legacy_encoder_base = os.path.join(directory, f"{file_name}_encoder")
        legacy_decoder_base = os.path.join(directory, f"{file_name}_decoder")

        if os.path.isfile(f"{current_encoder_base}.json"):
            encoder_base = current_encoder_base
        else:
            encoder_base = legacy_encoder_base

        if os.path.isfile(f"{current_decoder_base}.json"):
            decoder_base = current_decoder_base
        else:
            decoder_base = legacy_decoder_base

        self._encoder = self._load_model_from_json_and_weights(encoder_base)
        self._decoder = self._load_model_from_json_and_weights(decoder_base)

    @property
    def decoder(self):
        return self._decoder

    @property
    def encoder(self):
        return self._encoder

    @decoder.setter
    def decoder(self, decoder):
        self._decoder = decoder

    @encoder.setter
    def encoder(self, encoder):
        self._encoder = encoder
