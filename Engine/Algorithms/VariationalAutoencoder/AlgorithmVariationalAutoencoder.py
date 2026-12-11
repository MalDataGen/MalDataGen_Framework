#!/usr/bin/env python3
# -*- coding: utf-8 -*-

__author__ = 'Kayuã Oleques Paim'
__email__ = 'kayuaolequesp@gmail.com'
__version__ = '{1}.{0}.{1}'
__initial_data__ = '2022/06/01'
__last_update__ = '2025/03/29'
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
    import os
    import sys

    import json
    import numpy

    import tensorflow
    from abc import ABC

    from tensorflow.keras import Model

    from tensorflow.keras.metrics import Mean

    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.layers import Layer
    from tensorflow.keras.models import model_from_json

    import Engine.Activations.Activations as ActivationsModule
    from Engine.Layers.SamplingLayer import LayerSampling

    from tensorflow.keras.losses import BinaryCrossentropy

except ImportError as error:
    print(error)
    sys.exit(-1)


class VariationalAlgorithm(Model):
    """
    Implements a Variational AutoEncoder (VAE) model for generating synthetic data.

    The model includes an encoder and a decoder for encoding input data and reconstructing
    it from a learned latent space. During training, it computes both the reconstruction loss
    and the KL divergence loss. The trained decoder can be used to generate synthetic data.

    This class supports customizable latent space parameters and loss functions, making it
    adaptable for different generative tasks.

    Attributes:
        @_encoder (Model):
            Encoder model that encodes input data into the latent space.
        @_decoder (Model):
            Decoder model that reconstructs data from the latent representation.
        @_loss_function (callable):
            Function used to compute the total loss during training.
        @_total_loss_tracker (Mean):
            Tracks the overall loss during training.
        @_reconstruction_loss_tracker (Mean):
            Tracks the reconstruction loss during training.
        @_kl_loss_tracker (Mean):
            Tracks the KL divergence loss during training.
        @_latent_mean_distribution (float):
            Mean of the latent distribution.
        @_latent_stander_deviation (float):
            Standard deviation of the latent distribution.
        @_latent_dimension (int):
            Dimensionality of the latent space.
        @_decoder_latent_dimension (int):
            Dimensionality of the latent space used by the decoder.
        @_file_name_encoder (str):
            File name for saving the encoder model.
        @_file_name_decoder (str):
            File name for saving the decoder model.
        @_models_saved_path (str):
            Directory path where the encoder and decoder models are saved.

    Raises:
        ValueError:
            Raised in cases where:
            - The latent dimension is non-positive.
            - The standard deviation of the latent space is non-positive.
            - The file paths are invalid.

    Example:
        >>> vae_model = VariationalAlgorithm(
        ...     encoder_model=encoder,
        ...     decoder_model=decoder,
        ...     loss_function=custom_loss_function,
        ...     latent_dimension=128,
        ...     latent_mean_distribution=0.0,
        ...     latent_stander_deviation=1.0,
        ...     file_name_encoder="encoder_model.h5",
        ...     file_name_decoder="decoder_model.h5",
        ...     models_saved_path="models/"
        ... )
        >>> vae_model.train_step(data)
    """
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

        super().__init__(*args, **kwargs)
        """
        Initializes the VariationalAlgorithm model with provided encoder and decoder models, 
        loss function, and latent space parameters.

        This constructor sets up the architecture, metrics, and paths for saving the models.

        Args:
            @encoder_model (Model):
                The encoder model responsible for encoding input data into latent variables.
            @decoder_model (Model):
                The decoder model responsible for reconstructing data from the latent space.
            @loss_function (callable):
                The loss function used to compute the training loss.
            @latent_dimension (int):
                The dimensionality of the latent space.
            @latent_mean_distribution (float):
                The mean of the latent distribution (usually 0).
            @latent_stander_deviation (float):
                The standard deviation of the latent distribution (usually 1).
            @file_name_encoder (str):
                The filename for saving the encoder model.
            @file_name_decoder (str):
                The filename for saving the decoder model.
            @models_saved_path (str):
                The directory where the models will be saved.
            @*args:
                Additional arguments for the parent class.
            @**kwargs:
                Additional keyword arguments for the parent class.

        Raises:
            ValueError:
                If latent_dimension <= 0.
                If latent_stander_deviation <= 0.
                If file paths are invalid.
        """
        # Initialize the encoder and decoder models
        self._encoder = encoder_model
        self._decoder = decoder_model

        # Loss function and metrics for tracking losses
        self._loss_function = loss_function
        self._total_loss_tracker = Mean(name="loss")
        self._reconstruction_loss_tracker = Mean(name="reconstruction_loss")
        self._kl_loss_tracker = Mean(name="kl_loss")
        self._latent_mean_distribution = latent_mean_distribution
        self._latent_stander_deviation = latent_stander_deviation
        self._latent_dimension = latent_dimension
        self._decoder_latent_dimension = decoder_latent_dimension
        # File names for saving models
        self._file_name_encoder = file_name_encoder
        self._file_name_decoder = file_name_decoder

        # Path for saving models
        self._models_saved_path = models_saved_path
        self.configure_optimizer()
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
            "total_loss": self._reconstruction_loss_tracker.result() +  self._kl_loss_tracker.result(),
        }


    def configure_optimizer(self, 
                        learning_rate=0.001, 
                        beta_1=0.9, 
                        beta_2=0.999,
                        epsilon=1e-7,
                        amsgrad=False,
                        weight_decay=1e-5):
        """
        Configure the Adam optimizer with custom parameters.
        
        Args:
            learning_rate: Learning rate
            beta_1: Adam beta1 parameter
            beta_2: Adam beta2 parameter
            epsilon: Adam epsilon
            amsgrad: Whether to use AMSGrad variant
            weight_decay: L2 regularization factor
        """
        self.optimizer = tensorflow.keras.optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=beta_1,
            beta_2=beta_2,
            epsilon=epsilon,
            amsgrad=amsgrad,
           # decay=weight_decay
        )

    def get_decoder_trained(self):

        return self._decoder

    def get_encoder_trained(self):

        return self._encoder


    def create_embedding(self, data):
        """
        Generates latent space embeddings using the trained encoder.

        Args:
            data (ndarray): Input data to encode.

        Returns:
            ndarray: Latent space representations.
        """
        return self._encoder.predict(data, batch_size=32)[0]


    def get_samples(self, number_samples_per_class):
        """
        Generate synthetic samples for each specified class using the trained decoder.

        This function generates samples by sampling from a normal distribution in the latent space
        and conditioning the generation process on class labels.

        Args:
            number_samples_per_class (dict):
                Dictionary specifying the number of samples to generate for each class.
                Expected structure:
                {
                    "classes": {class_label: number_of_samples, ...},
                    "number_classes": total_number_of_classes
                }

        Returns:
            dict:
                A dictionary where each key is a class label and the value is an array of generated samples.
                Each array contains the synthetic samples generated for the corresponding class.
        """

        # Initialize a dictionary to store the generated samples for each class
        generated_data = {}

        # Iterate over each class and the corresponding number of samples to generate
        for label_class, number_instances in number_samples_per_class["classes"].items():
            # Create a one-hot encoded label array for all samples in the current class
            # Example: if label_class = 1 and number_instances = 3, this generates:
            # [[0, 1], [0, 1], [0, 1]]
            label_samples_generated = to_categorical([label_class] * number_instances,
                                                     num_classes=number_samples_per_class["number_classes"])

            # Sample random latent vectors from a standard normal distribution
            # Shape: (number_instances, decoder_latent_dimension)
            latent_noise = numpy.random.normal(size=(number_instances, self._decoder_latent_dimension))

            # Use the decoder to generate samples conditioned on the latent vectors and class labels
            # Inputs: (latent vectors, class labels)
            # 'verbose=0' suppresses any print output from the prediction process
            generated_samples = self._decoder.predict([latent_noise, label_samples_generated], verbose=0)

            # Round the generated samples to the nearest integer
            # This is useful for discrete data, like binary features (0/1) or integer values
            generated_samples = numpy.rint(generated_samples)

            # Store the generated samples in the dictionary under the corresponding class label
            generated_data[label_class] = generated_samples

        # Return the dictionary with all generated samples, organized by class
        return generated_data


    def generate_synthetic_data(self, number_samples_generate, labels, latent_dimension):
        """
        Generate synthetic data using the Variational AutoEncoder (VAE).

        Args:
            number_samples_generate (int): Number of synthetic samples to generate.
            labels: Labels for the generated data.
            latent_dimension (int): Dimension of the latent space.

        Returns:
            tensorflow.Tensor: Synthetic data generated by the decoder.
        """

        # Generate random noise samples in the latent space
        random_noise_generate = tensorflow.random.normal(shape=(number_samples_generate, latent_dimension),
                                                 mean=self.latent_mean_distribution, stddev=self.latent_deviation,
                                                 dtype=tensorflow.float32)

        # Create label vectors for the generated data
        label_list = tensorflow.cast(tensorflow.fill((number_samples_generate, 1), labels), dtype=tensorflow.float32)

        # Generate synthetic data by passing random noise and labels through the decoder
        synthetic_data = self._decoder.predict(numpy.array([random_noise_generate, label_list]))

        # Return the generated synthetic data as a TensorFlow tensor
        return synthetic_data

    @property
    def metrics(self):
        """
        Returns:
            list: List of metrics to track during training.
        """
        return [self._total_loss_tracker, self._reconstruction_loss_tracker, self._kl_loss_tracker]

    def save_model(self, directory, file_name):
        """
        Save the encoder and decoder models in both JSON and H5 formats.

        Args:
            directory (str): Directory where models will be saved.
            file_name (str): Base file name for saving models.
        """
        if not os.path.exists(directory):
            os.makedirs(directory)

        # Construct file names for encoder and decoder models
        encoder_file_name = os.path.join(directory, f"fold_{file_name}_encoder")
        decoder_file_name = os.path.join(directory, f"fold_{file_name}_decoder")

        # Save encoder model
        self._save_model_to_json(self._encoder, f"{encoder_file_name}.json")
        self._encoder.save_weights(f"{encoder_file_name}.weights.h5")

        # Save decoder model
        self._save_model_to_json(self._decoder, f"{decoder_file_name}.json")
        self._decoder.save_weights(f"{decoder_file_name}.weights.h5")


    @staticmethod
    def _save_model_to_json(model, file_path):
        """
        Save model architecture to a JSON file.

        Args:
            model (Model): Model to save.
            file_path (str): Path to the JSON file.
        """
        with open(file_path, "w") as json_file:
            json_file.write(model.to_json())


    def load_models(self, directory, file_name):
        """
        Load the encoder and decoder models from a directory.

        Args:
            directory (str): Directory where models are stored.
            file_name (str): Base file name for loading models.
        """

        # Construct file names for encoder and decoder models (same convention as save_model)
        encoder_file_name = os.path.join(directory, f"fold_{file_name}_encoder")
        decoder_file_name = os.path.join(directory, f"fold_{file_name}_decoder")

        # Load the encoder and decoder models from the specified directory
        self._encoder = self._load_model_from_json(encoder_file_name)
        self._decoder = self._load_model_from_json(decoder_file_name)

    @staticmethod
    def _load_model_from_json(base_path):
        """
        Load a model architecture from JSON and its weights from H5.

        Args:
            base_path (str): Path without extension, as written by save_model.

        Returns:
            Model: The restored model.
        """
        with open(f"{base_path}.json", "r") as json_file:
            model_json = json_file.read()

        # Files written by older versions hold the JSON double-encoded as a string
        decoded_json = json.loads(model_json)
        if isinstance(decoded_json, str):
            model_json = decoded_json

        # The models use the project's custom activation and sampling layers
        custom_objects = {name: obj for name, obj in vars(ActivationsModule).items()
                          if isinstance(obj, type) and issubclass(obj, Layer)}
        custom_objects["Sampling"] = LayerSampling.Sampling

        model = model_from_json(model_json, custom_objects=custom_objects)
        model.load_weights(f"{base_path}.weights.h5")
        return model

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
