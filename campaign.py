#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Main script for running training and evaluation campaigns
of generative and supervised classification models, focused on
digital security and malware analysis applications.

Version for the external baselines (copula, tvae, ctgan), 2026-11-30.
Changes from the previous version:
  1. The 'copula' campaign no longer sets number_samples_per_class (it used to append
     0:2000,1:2000 after the per-dataset value, and the last value won).
  2. Any 'number_samples_per_class' in a campaign dict is ignored: the per-class counts always
     come from the dataset, as in the WGAN-GP/VAE/LDM runs (full dataset size per class).
  3. Dataset list = the 8 full + 8 reduced datasets of the paper.
  4. Default output name = 'extra_models'.
  5. The 'if __name__' block calls main().
"""

# ===== IMPORTANT: Disable X11/plot display =====
import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend
# ================================================

try:
    import os
    import sys
    import shlex
    import logging
    import argparse
    import datetime
    import itertools
    import subprocess
    import pandas as pd
    from pathlib import Path
    from logging.handlers import RotatingFileHandler
except ImportError as error:
    print(error)
    print()
    print("1. (optional) Setup a virtual environment: ")
    print("  python3 -m venv ~/Python3venv/SyntheticOceanAI ")
    print("  source ~/Python3venv/SyntheticOceanAI/bin/activate ")
    print()
    print("2. Install requirements:")
    print("  pip3 install --upgrade pip")
    print("  pip3 install -r requirements.txt ")
    print()
    sys.exit(-1)


DEFAULT_VERBOSITY_LEVEL = logging.INFO
NUM_EPOCHS = 2500
TIME_FORMAT = '%Y-%m-%d_%H:%M:%S'
SAMPLES = '0:2000,1:2000'   # no longer used by any campaign (see change 1)
DEFAULT_CAMPAIGN = "wasserstein wasserstein_gp variational autoencoder adversarial latent_diffusion denoising_diffusion ctgan tvae copula".split()
DEFAULT_CLASSIFIER = ['RandomForest SupportVectorMachine KNN DecisionTree NaiveBayes GradientBoosting StochasticGradientDescent']
DEFAULT_K_FOLDS = 5
PATH_LOG = 'logs'
PATH_DATASETS = 'datasets'
PATHS = [PATH_LOG]
DEFAULT_OUTPUT_NAME = 'extra_models_2'

arguments = None
COMMAND = "python3 main.py  "
COMMAND_PLOT = "python3 plots.py  "

# ========================
# ARGUMENT TYPES (based on correct command example)
# ========================
# Arguments that take a value (--arg value)
VALUE_ARGS = {
    'save_data': '--save_data',
    'use_early_stop': '--use_early_stop',
    'early_stop_patience': '--early_stop_patience',
    'early_stop_start_from_epoch': '--early_stop_start_from_epoch',
    'early_stop_mode': '--early_stop_mode',
}

# Arguments that are flags (no value) - only added if True
FLAG_ARGS = {
    'early_stop_restore_best_weights': '--early_stop_restore_best_weights',
    'use_gpu': '--use_gpu',
}

# Per-class sample counts always come from the dataset (see change 2)
IGNORED_CAMPAIGN_ARGS = {'number_samples_per_class'}

# ========================
# DATASETS PATH LIST
# ========================
# Check the file names against the Datasets/ folder.
# KronoDroid emulator: use the corrected CSV (class 1 = 28745 samples), as in the wgan_fix run.
datasets = [
    # full
    #'Datasets/defensedroid_apicalls_closeness.csv',
    'Datasets/defensedroid_apicalls_degree.csv',
]



# ========================
# CAMPAIGN DEFINITIONS
# ========================
campaigns_available = {}

campaigns_available['teste'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['adversarial'],
    'number_k_folds': [2],
    'adversarial_number_epochs': [NUM_EPOCHS],
    'adversarial_batch_size': [256],
    'adversarial_dense_layer_sizes_d': [512],
    'adversarial_dense_layer_sizes_g': ['2048'],
    'adversarial_dropout_decay_rate_d': [0.4],
    'adversarial_dropout_decay_rate_g': [0.2],
    'adversarial_initializer_deviation': [0.5],
    'adversarial_initializer_mean': [0],
    'adversarial_latent_dimension': [128],
    'adversarial_latent_stander_deviation': [1],
    'adversarial_training_algorithm': ['Adam'],
    'adversarial_activation_function': ['LeakyReLU'],
    'adversarial_latent_mean_distribution': [0.0],
    'adversarial_loss_generator': ['binary_crossentropy'],
    'adversarial_loss_discriminator': ['binary_crossentropy'],
    'adversarial_smoothing_rate': [0.15],
    # Value args
    'save_data': ['True'],
    'use_early_stop': ['True'],
    'early_stop_patience': [5],
    'early_stop_start_from_epoch': [5],
    'early_stop_mode': ['auto'],
    # Flag args
    'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

campaigns_available['adversarial'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['adversarial'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    'adversarial_number_epochs': [NUM_EPOCHS],
    'adversarial_batch_size': [128],
    'adversarial_dense_layer_sizes_g': ['256 512'],
    'adversarial_dense_layer_sizes_d': ['256 128'],
    'adversarial_dropout_decay_rate_g': [0.0],
    'adversarial_dropout_decay_rate_d': [0.3],
    'adversarial_initializer_deviation': [0.05],
    'adversarial_initializer_mean': [0],
    'adversarial_latent_dimension': [64],
    'adversarial_latent_mean_distribution': [0.0],
    'adversarial_latent_stander_deviation': [1.0],
    'adversarial_training_algorithm': ['Adam'],
    'adversarial_activation_function': ['leakyrelu'],
    'adversarial_loss_generator': ['binary_crossentropy'],
    'adversarial_loss_discriminator': ['binary_crossentropy'],
    'adversarial_smoothing_rate': [0.1],
    # Optimizer / smoothing settings, written out with the values main.py uses by default
    # (previously hard-coded), so this campaign stays comparable with earlier runs.
    'adversarial_smoothing_mode': ['two_sided'],
    'adversarial_learning_rate_g': [0.001],
    'adversarial_learning_rate_d': [0.0001],
    'adversarial_beta_1': [0.5],
    'adversarial_beta_2': [0.9],
    # Value args
    'save_data': ['True'],
 #   'use_early_stop': ['True'],
 #   'early_stop_patience': [100],
 #   'early_stop_start_from_epoch': [0],
 #   'early_stop_mode': ['min'],
 #   'early_stop_mode': ['min'],
#    'early_stop_monitor' : ['loss'],

    # Flag args
 #   'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

# Same architecture as 'adversarial', with a slower discriminator and one-sided label smoothing.
# In a 2-fold, 400-epoch test on defensedroid_prs this kept the discriminator off its loss floor
# and gave the first fold where classifiers trained on synthetic data learned both classes.
# The generator loss still rose late in training, so epochs are capped below NUM_EPOCHS.
campaigns_available['adversarial_tuned'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['adversarial'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    'adversarial_number_epochs': [1000],
    'adversarial_batch_size': [128],
    'adversarial_dense_layer_sizes_g': ['128 256 512'],
    'adversarial_dense_layer_sizes_d': ['512 256 128'],
    'adversarial_dropout_decay_rate_g': [0.1],
    'adversarial_dropout_decay_rate_d': [0.3],
    'adversarial_initializer_deviation': [0.02],
    'adversarial_initializer_mean': [0],
    'adversarial_latent_dimension': [128],
    'adversarial_latent_mean_distribution': [0.0],
    'adversarial_latent_stander_deviation': [1.0],
    'adversarial_training_algorithm': ['Adam'],
    'adversarial_activation_function': ['leakyrelu'],
    'adversarial_loss_generator': ['binary_crossentropy'],
    'adversarial_loss_discriminator': ['binary_crossentropy'],
    'adversarial_smoothing_mode': ['one_sided'],
    'adversarial_smoothing_rate': [0.1],
    'adversarial_learning_rate_g': [0.0002],
    'adversarial_learning_rate_d': [0.0001],
    'adversarial_beta_1': [0.5],
    'adversarial_beta_2': [0.9],
    'save_data': ['True'],
    # Flag args
    'use_gpu': [True],
}

campaigns_available['adversarial_demo'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['adversarial'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    'adversarial_number_epochs': [500],
    'adversarial_batch_size': [64],
    'adversarial_dense_layer_sizes_g': ['256'],
    'adversarial_dense_layer_sizes_d': ['64'],
    'adversarial_dropout_decay_rate_g': [0.2],
    'adversarial_dropout_decay_rate_d': [0.4],
    'adversarial_initializer_deviation': [0.5],
    'adversarial_initializer_mean': [0],
    'adversarial_latent_dimension': [32],
    'adversarial_latent_mean_distribution': [0.5],
    'adversarial_latent_stander_deviation': [0.125],
    'adversarial_training_algorithm': ['A'],
    'adversarial_activation_function': ['leakyrelu'],
    'adversarial_loss_generator': ['binary_crossentropy'],
    'adversarial_loss_discriminator': ['binary_crossentropy'],
    'adversarial_smoothing_rate': [0.15],
    # Value args
    'save_data': ['True'],
    'use_early_stop': ['True'],
    'early_stop_patience': [100],
    'early_stop_start_from_epoch': [0],
    'early_stop_mode': ['min'],
    'early_stop_monitor' : ['loss'],
    # Flag args
    'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

campaigns_available['autoencoder'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['autoencoder'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    'autoencoder_number_epochs': [NUM_EPOCHS],
    'autoencoder_latent_dimension': [64],
    'autoencoder_activation_function': ['elu'],
    'autoencoder_dropout_decay_rate_encoder': [0.10],
    'autoencoder_dropout_decay_rate_decoder': [0.10],
    'autoencoder_dense_layer_sizes_encoder': ['128 128'],
    'autoencoder_dense_layer_sizes_decoder': ['128 128'],
    'autoencoder_batch_size': [32],
    'autoencoder_number_classes': [2],
    'autoencoder_loss_function': ["binary_crossentropy"],
    'autoencoder_momentum': [0.8],
    'autoencoder_last_activation_layer': ["sigmoid"],
    'autoencoder_initializer_mean': [0.0],
    'autoencoder_initializer_deviation': [0.125],
    'autoencoder_latent_mean_distribution': [0.5],
    'autoencoder_latent_stander_deviation': [0.500],
    # Value args
    'save_data': ['True'],
    'use_early_stop': ['True'],
    'early_stop_patience': [100],
    'early_stop_start_from_epoch': [0],
    'early_stop_mode': ['min'],
    'early_stop_monitor' : ['loss'],
    # Flag args
    'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

campaigns_available['variational_demo'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['variational'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    'variational_autoencoder_number_epochs': [1],
    'variational_autoencoder_latent_dimension': [68],
    'variational_autoencoder_training_algorithm': ['Adam'],
    'variational_autoencoder_activation_function': ['relu'],
    'variational_autoencoder_dropout_decay_rate_encoder': [0.2],
    'variational_autoencoder_dropout_decay_rate_decoder': [0.2],
    'variational_autoencoder_dense_layer_sizes_encoder': ['128 64'],
    'variational_autoencoder_dense_layer_sizes_decoder': ['64 128'],
    'variational_autoencoder_batch_size': [32],
    'variational_autoencoder_number_classes': [2],
    'variational_autoencoder_loss_function': ['binary_crossentropy'],
    'variational_autoencoder_momentum': [0.8],
    'variational_autoencoder_last_activation_layer': ['sigmoid'],
    'variational_autoencoder_initializer_mean': [0.0],
    'variational_autoencoder_initializer_deviation': [0.125],
    'variational_autoencoder_mean_distribution': [0.5],
    'variational_autoencoder_stander_deviation': [0.125],
    # Value args
    'save_data': ['True'],
    'use_early_stop': ['True'],
    'early_stop_patience': [5],
    'early_stop_start_from_epoch': [5],
    'early_stop_mode': ['auto'],
    # Flag args
    'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

campaigns_available['variational'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['variational'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    'variational_autoencoder_number_epochs': [2500],
    'variational_autoencoder_latent_dimension': [64],
    'variational_autoencoder_training_algorithm': ['Adam'],
    'variational_autoencoder_activation_function': ['relu'],
    'variational_autoencoder_dropout_decay_rate_encoder': [0.2],
    'variational_autoencoder_dropout_decay_rate_decoder': [0.2],
    'variational_autoencoder_dense_layer_sizes_encoder': ['128 64'],
    'variational_autoencoder_dense_layer_sizes_decoder': ['64 128'],
    'variational_autoencoder_batch_size': [32],
    'variational_autoencoder_number_classes': [2],
    'variational_autoencoder_loss_function': ['binary_crossentropy'],
    'variational_autoencoder_momentum': [0.8],
    'variational_autoencoder_last_activation_layer': ['sigmoid'],
    'variational_autoencoder_initializer_mean': [0.0],
    'variational_autoencoder_initializer_deviation': [0.125],
    'variational_autoencoder_mean_distribution': [0.5],
    'variational_autoencoder_stander_deviation': [0.125],
    # Value args
    'save_data': ['True'],
    'use_early_stop': ['True'],
    'early_stop_patience': [100],
    'early_stop_start_from_epoch': [0],
    'early_stop_mode': ['min'],
    'early_stop_monitor' : ['loss'],

    # Flag args
    'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

campaigns_available['quantized'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['quantized'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    'quantized_vae_number_epochs': [NUM_EPOCHS],
    # Value args
    'save_data': ['True'],
    'use_early_stop': ['True'],
    'early_stop_patience': [5],
    'early_stop_start_from_epoch': [5],
    'early_stop_mode': ['auto'],
    # Flag args
    'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

campaigns_available['wasserstein'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['wasserstein'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    'wasserstein_number_epochs': [1250],
    'wasserstein_latent_dimension': [64],
    'wasserstein_training_algorithm': ['Adam'],
    'wasserstein_activation_function': ['leakyrelu'],
    'wasserstein_dropout_decay_rate_g': [0.1],
    'wasserstein_dropout_decay_rate_d': [0.4],
    'wasserstein_dense_layer_sizes_generator': ['128 256'],
    'wasserstein_dense_layer_sizes_discriminator': ['256 128'],
    'wasserstein_batch_size': [128],
    'wasserstein_number_classes': [2],
    'wasserstein_momentum': [0.4],
    'wasserstein_last_activation_layer': ['leakyrelu'],
    'wasserstein_initializer_mean': [0.0],
    'wasserstein_initializer_deviation': [0.125],
    # The optimizer arguments now reach the optimizers (they used to be ignored in favour of a
    # hard-coded 2e-4). 0.001 would now actually be used and is high for a WGAN, so use 1e-4.
    'wasserstein_optimizer_generator_learning_rate': [0.0001],
    'wasserstein_optimizer_discriminator_learning_rate': [0.0001],
    'wasserstein_optimizer_generator_beta': [0.5],
    'wasserstein_optimizer_discriminator_beta': [0.5],
    'wasserstein_discriminator_steps': [3],
    'wasserstein_smoothing_rate': [0.10],  # not used by the WGAN loss
    # Generator noise must vary: N(0.5, 0.125) gives nearly identical inputs and collapsed samples.
    'wasserstein_latent_mean_distribution': [0.0],
    'wasserstein_latent_stander_deviation': [1.0],
    # last_activation_layer now only sets the generator output; the critic is always linear.
    # Value args
    'save_data': ['True'],
   # 'use_early_stop': ['True'],
   # 'early_stop_patience': [100],
   # 'early_stop_start_from_epoch': [0],
   # 'early_stop_mode': ['max'],
   # 'early_stop_monitor' : ['loss'],
    # Flag args
  #  'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

campaigns_available['wasserstein_gp'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['wasserstein_gp'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    'wasserstein_gp_number_epochs': [1250],
    'wasserstein_gp_latent_dimension': [64],
    'wasserstein_gp_training_algorithm': ['Adam'],
    'wasserstein_gp_activation_function': ['leakyrelu'],
    'wasserstein_gp_dropout_decay_rate_g': [0.1],
    'wasserstein_gp_dropout_decay_rate_d': [0.4],
    'wasserstein_gp_dense_layer_sizes_generator': ['256 512'],
    'wasserstein_gp_dense_layer_sizes_discriminator': ['256 128'],
    'wasserstein_gp_batch_size': [128],
    'wasserstein_gp_number_classes': [2],
    'wasserstein_gp_momentum': [0.8],
    'wasserstein_gp_last_activation_layer': ['sigmoid'],
    'wasserstein_gp_initializer_mean': [0.0],
    'wasserstein_gp_initializer_deviation': [0.125],
    # NOTE: the wasserstein_gp optimizer arguments are still ignored by main.py (hard-coded Adam 2e-4).
    # last_activation_layer only sets the generator output; the critic is always linear.
    'wasserstein_gp_optimizer_generator_learning_rate': [0.001],
    'wasserstein_gp_optimizer_discriminator_learning_rate': [0.001],
    'wasserstein_gp_optimizer_generator_beta': [0.5],
    'wasserstein_gp_optimizer_discriminator_beta': [0.5],
    'wasserstein_gp_discriminator_steps': [5],
    'wasserstein_gp_smoothing_rate': [0.10],
    'wasserstein_gp_latent_mean_distribution': [0.0],
    'wasserstein_gp_latent_stander_deviation': [1.0],
    'wasserstein_gp_gradient_penalty': [10.0],
    # Value args
    'save_data': ['True'],
    #'use_early_stop': ['True'],
    #'early_stop_patience': [5],
    #'early_stop_start_from_epoch': [5],
    #'early_stop_mode': ['auto'],
    # Flag args
    #'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

# === LATENT DIFFUSION ===
campaigns_available['latent_diffusion'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['latent_diffusion'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    # UNet parameters
    'latent_diffusion_unet_epochs': [2000],
    'latent_diffusion_unet_last_layer_activation': ['linear'],
    'latent_diffusion_unet_num_embedding_channels': [1],
    'latent_diffusion_unet_channels_per_level': ['1 2 4'],
    'latent_diffusion_unet_batch_size': [256],
    'latent_diffusion_unet_attention_mode': ['False True True'],
    'latent_diffusion_unet_num_residual_blocks': [2],
    'latent_diffusion_unet_group_normalization': [1],
    'latent_diffusion_unet_intermediary_activation': ['sigmoid'],
    'latent_diffusion_unet_intermediary_activation_alpha': [0.05],
    # Gaussian parameters
    'latent_diffusion_gaussian_beta_start': [1e-4],
    'latent_diffusion_gaussian_beta_end': [0.02],
    'latent_diffusion_gaussian_time_steps': [1000],
    'latent_diffusion_gaussian_clip_min': [-1.0],
    'latent_diffusion_gaussian_clip_max': [1.0],
    # Autoencoder parameters
    'latent_diffusion_autoencoder_epochs': [500],
    'latent_diffusion_autoencoder_loss': ['mse'],
    'latent_diffusion_autoencoder_encoder_filters': ['256 128'],
    'latent_diffusion_autoencoder_decoder_filters': ['128 256'],
    'latent_diffusion_autoencoder_last_layer_activation': ['swish'],
    'latent_diffusion_autoencoder_latent_dimension': [32],
    'latent_diffusion_autoencoder_batch_size_create_embedding': [256],
    'latent_diffusion_autoencoder_batch_size_training': [128],
    'latent_diffusion_autoencoder_intermediary_activation_function': ['swish'],
    'latent_diffusion_autoencoder_intermediary_activation_alpha': [0.1],
    'latent_diffusion_autoencoder_activation_output_encoder': ['sigmoid'],
    'latent_diffusion_autoencoder_dropout_decay_rate_encoder': [0.0],
    'latent_diffusion_autoencoder_dropout_decay_rate_decoder': [0.0],
    'latent_diffusion_autoencoder_initializer_mean': [0.0],
    'latent_diffusion_autoencoder_initializer_deviation': [0.125],
    'latent_diffusion_autoencoder_mean_distribution': [0.0],
    'latent_diffusion_autoencoder_stander_deviation': [0.250],
    # Shared parameters
    'latent_diffusion_latent_dimension': [32],
    'latent_diffusion_margin': [0.5],
    'latent_diffusion_ema': [0.999],
    'latent_diffusion_time_steps': [1000],
    # Value args
    'save_data': ['True'],
   # 'use_early_stop': ['True'],
   # 'early_stop_patience': [5],
   # 'early_stop_start_from_epoch': [5],
   # 'early_stop_mode': ['auto'],
    # Flag args
   # 'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

campaigns_available['denoising_diffusion'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['denoising_diffusion'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    'denoising_diffusion_unet_epochs': [NUM_EPOCHS],
    'denoising_diffusion_unet_last_layer_activation': ['tanh'],
    'denoising_diffusion_unet_num_embedding_channels': [1],
    'denoising_diffusion_unet_channels_per_level': ['1 2 4'],
    'denoising_diffusion_unet_batch_size': [128],
    'denoising_diffusion_unet_attention_mode': ['False True True'],
    'denoising_diffusion_unet_num_residual_blocks': [2],
    'denoising_diffusion_unet_group_normalization': [1],
    'denoising_diffusion_unet_intermediary_activation': ['ELU'],
    'denoising_diffusion_unet_intermediary_activation_alpha': [0.05],
    'denoising_diffusion_gaussian_beta_start': [1e-4],
    'denoising_diffusion_gaussian_beta_end': [0.02],
    'denoising_diffusion_gaussian_time_steps': [300],
    'denoising_diffusion_gaussian_clip_min': [-1.0],
    'denoising_diffusion_gaussian_clip_max': [1.0],
    'denoising_diffusion_margin': [0.5],
    'denoising_diffusion_ema': [0.999],
    'denoising_diffusion_time_steps': [300],
    # Value args
    'save_data': ['True'],
    'use_early_stop': ['True'],
    'early_stop_patience': [5],
    'early_stop_start_from_epoch': [5],
    'early_stop_mode': ['auto'],
    # Flag args
    'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

# === EXTERNAL BASELINES (SDV, default hyperparameters) ===
# Per-class sample counts come from the dataset, like the other generators (change 1).
campaigns_available['copula'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['copula'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    # Value args
    'save_data': ['True'],
    'use_early_stop': ['True'],
    'early_stop_patience': [5],
    'early_stop_start_from_epoch': [5],
    'early_stop_mode': ['auto'],
    # Flag args
    'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

campaigns_available['tvae'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['tvae'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    # Value args
    'save_data': ['True'],
    'use_early_stop': ['True'],
    'early_stop_patience': [5],
    'early_stop_start_from_epoch': [5],
    'early_stop_mode': ['auto'],
    # Flag args
    'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

campaigns_available['ctgan'] = {
    'classifier': DEFAULT_CLASSIFIER,
    'model_type': ['ctgan'],
    'number_k_folds': [DEFAULT_K_FOLDS],
    # Value args
    'save_data': ['True'],
    'use_early_stop': ['True'],
    'early_stop_patience': [5],
    'early_stop_start_from_epoch': [5],
    'early_stop_mode': ['auto'],
    # Flag args
    'early_stop_restore_best_weights': [True],
    'use_gpu': [True],
}

# ========================
# UTILITY FUNCTIONS
# ========================
def print_all_settings(arguments):
    """Logs the full configuration of the current experiment based on parsed arguments."""
    logging.info("Campaign Command:\n\t{0}\n".format(" ".join([x for x in sys.argv])))
    logging.info("Campaign Settings:")
    lengths = [len(x) for x in vars(arguments).keys()]
    max_length = max(lengths)

    for key_item, values in sorted(vars(arguments).items()):
        message = "\t"
        message += key_item.ljust(max_length, " ")
        message += " : {}".format(values)
        logging.info(message)

    logging.info("")

def run_cmd(cmd, shell=False):
    """
    Executes a shell/system command with logging, respecting dry-run mode.
    Also disables X11 forwarding for subprocesses.
    """
    logging.info("Command line  : {}".format(cmd))
    cmd_array = shlex.split(cmd)
    logging.debug("Command array: {}".format(cmd_array))
    if not arguments.dryrun:
        # Create environment without DISPLAY to prevent X11
        env = os.environ.copy()
        env['DISPLAY'] = ''  # Disable X11 display
        env['QT_QPA_PLATFORM'] = 'offscreen'  # For Qt-based plotting
        env['MPLBACKEND'] = 'Agg'  # Force matplotlib Agg backend

        try:
            subprocess.run(cmd_array, check=True, shell=shell, env=env)
            return True
        except subprocess.CalledProcessError as e:
            logging.error(f"Command failed with exit code {e.returncode}: {cmd}")
            return False
    return True

def main():
    """
    Main orchestration logic for launching model evaluation campaigns.
    """
    # Force non-interactive plotting for the entire process
    os.environ['DISPLAY'] = ''
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    os.environ['MPLBACKEND'] = 'Agg'

    parser = argparse.ArgumentParser(description='Torrent Trace Correct - Machine Learning')

    help_msg = "Campaign (default={})".format([x for x in campaigns_available.keys()])
    parser.add_argument("--campaign", "-c", help=help_msg, default=DEFAULT_CAMPAIGN, type=str, nargs='+')

    help_msg = "Output directory name (default={})".format(DEFAULT_OUTPUT_NAME)
    parser.add_argument("--output_name", "-o", help=help_msg, default=DEFAULT_OUTPUT_NAME, type=str)

    help_msg = "dry run mode (show commands but don't run them) (default={})".format(False)
    parser.add_argument("--dryrun", "-d", help=help_msg, action='store_true')

    help_msg = "use pipenv (default={})".format(False)
    parser.add_argument("--pipenv", "-p", help=help_msg, action='store_true')

    help_msg = "verbosity logging level (INFO=%d DEBUG=%d)" % (logging.INFO, logging.DEBUG)
    parser.add_argument("--verbosity", "-v", help=help_msg, default=DEFAULT_VERBOSITY_LEVEL, type=int)

    help_msg = "dataset index in the datasets list (0-{})".format(len(datasets) - 1)
    parser.add_argument("--dataset", "-a", help=help_msg, default=-1, type=int)

    global arguments
    arguments = parser.parse_args()

    print("Creating the structure of directories...")

    for p in PATHS:
        Path(p).mkdir(parents=True, exist_ok=True)

    print("done.")
    print("")

    campaigns_chosen = []
    print("args campaign", arguments.campaign)

    if arguments.campaign is None:
        campaigns_chosen = list(campaigns_available.keys())
    elif arguments.campaign == ['sf']:
        campaigns_chosen = ['variational_demo', 'adversarial_demo']
    elif arguments.campaign == ['sf2']:
        campaigns_chosen = ['copula', 'tvae', 'ctgan']
    else:
        campaigns_list = arguments.campaign
        if ',' in arguments.campaign:
            campaigns_list = arguments.campaign.split(',')

        for c in campaigns_list:
            if c in campaigns_available.keys():
                campaigns_chosen.append(c)
            else:
                logging.error("ERROR: Campaign '{}' not found".format(c))
                sys.exit(-1)

    # Use the provided output_name as the directory name
    output_dir = f'outputs/{arguments.output_name}'

    # If "teste" is in campaigns_chosen, append it to the path
    if "teste" in campaigns_chosen:
        output_dir = f'outputs/teste_{arguments.output_name}'

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    logging_filename = '{}/evaluation_campaigns.log'.format(output_dir)

    logging_format = '%(asctime)s\t---\t%(message)s'

    if arguments.verbosity == logging.DEBUG:
        logging_format = '%(asctime)s\t---\t%(levelname)s {%(module)s} [%(funcName)s] %(message)s'

    command = COMMAND
    command_plot = COMMAND_PLOT
    if arguments.pipenv:
        command = "pipenv run {}".format(command)
        command_plot = "pipenv run {}".format(command_plot)

    logging.basicConfig(format=logging_format, level=arguments.verbosity)

    rotatingFileHandler = RotatingFileHandler(filename=logging_filename, maxBytes=100000, backupCount=5)
    rotatingFileHandler.setLevel(arguments.verbosity)
    rotatingFileHandler.setFormatter(logging.Formatter(logging_format))
    logging.getLogger().addHandler(rotatingFileHandler)

    print_all_settings(arguments)
    datasets_chosen = datasets

    if arguments.dataset > -1:
        datasets_chosen = [datasets_chosen[arguments.dataset]]

    missing = [d for d in datasets_chosen if not os.path.exists(d)]
    if missing:
        logging.error("Dataset file(s) not found: {}".format(missing))
        sys.exit(-1)

    logging.info(f"datasets : {datasets_chosen}")
    logging.info(f"Output directory: {output_dir}")

    time_start_campaign = datetime.datetime.now()
    logging.info("\n\n\n")
    logging.info("##########################################")
    logging.info(" EVALUATION ")
    logging.info("##########################################")
    time_start_evaluation = datetime.datetime.now()

    results_grouping = []
    count_dataset = 1

    for d in datasets_chosen:
        time_start_dataset = datetime.datetime.now()
        logging.info("\tDataset {} {}/{} ".format(d, count_dataset, len(datasets_chosen)))
        count_dataset += 1
        dataset_name = d.split("/")[-1].split(".")[0]
        count_campaign = 1

        for c in campaigns_chosen:
            logging.info("\t\tCampaign {} {}/{} ".format(c, count_campaign, len(campaigns_chosen)))
            count_campaign += 1

            campaign = campaigns_available[c]
            params, values = zip(*campaign.items())
            combinations_dicts = [dict(zip(params, v)) for v in itertools.product(*values)]

            campaign_dir = os.path.join(output_dir, dataset_name, c)
            count_combination = 1

            for combination in combinations_dicts:
                plot_title = ""

                logging.info("\t\t\tcombination {}/{} ".format(count_combination, len(combinations_dicts)))
                logging.info("\t\t\t{}".format(combination))

                cmd = command
                cmd += f" --data_load_path_file_input {d}"
                cmd += " --verbosity {}".format(arguments.verbosity)
                output_dir_run = os.path.join(campaign_dir, "combination_{}".format(count_combination))
                cmd += " --output_dir {}".format(output_dir_run)

                # Load dataset and get class counts (same convention as the WGAN-GP/VAE/LDM runs)
                try:
                    dataset_file_loaded = pd.read_csv(d)
                    dataset_file_loaded = dataset_file_loaded.dropna()
                    target_column = dataset_file_loaded.columns[-1]
                    class_counts = dataset_file_loaded[target_column].value_counts().sort_index()
                    count_0 = class_counts.get(0, 0)
                    count_1 = class_counts.get(1, 0)
                    if count_0 == 0 or count_1 == 0:
                        logging.error(f"Dataset {d}: labels are not 0/1 (counts: {class_counts.to_dict()})")
                        continue
                    samples_format = f"1:{count_1},2:{count_0}"
                    cmd += f" --number_samples_per_class {samples_format}"
                except Exception as e:
                    logging.error(f"Could not read dataset for samples, skipping: {e}")
                    continue

                count_combination += 1

                # Add all parameters
                for param in combination.keys():
                    if param in IGNORED_CAMPAIGN_ARGS:
                        logging.warning(f"Ignoring '{param}' from campaign '{c}': counts come from the dataset")
                        continue
                    # Check if this is a value arg (--arg value)
                    if param in VALUE_ARGS:
                        cmd += f" {VALUE_ARGS[param]} {combination[param]}"
                    # Check if this is a flag arg (--arg if True)
                    elif param in FLAG_ARGS:
                        if combination[param] is True or str(combination[param]).lower() == 'true':
                            cmd += f" {FLAG_ARGS[param]}"
                        # If False, don't add the flag
                    else:
                        # Regular parameter with value
                        cmd += f" --{param} {combination[param]}"

                    # Handle VAE decoder reversal
                    if param == 'variational_autoencoder_dense_layer_sizes_encoder':
                        layers = combination[param].split()
                        layers = layers[::-1]
                        layers = " ".join(layers)
                        cmd += " --variational_autoencoder_dense_layer_sizes_decoder {}".format(layers)

                plot_title = f"{combination['model_type']} {dataset_name}"

                # RUN TRAINING
                time_start_experiment = datetime.datetime.now()
                logging.info("\t\t\t\t\tBegin Experiment: {}".format(time_start_experiment.strftime(TIME_FORMAT)))
                training_success = run_cmd(cmd)
                time_end_experiment = datetime.datetime.now()
                duration = time_end_experiment - time_start_experiment
                logging.info("\t\t\t\t\tEnd                : {}".format(time_end_experiment.strftime(TIME_FORMAT)))
                logging.info("\t\t\t\t\tExperiment duration: {}".format(duration))

                # ALWAYS RUN PLOTTING if training was successful
                if training_success:
                    logging.info("\t\t\t\t\tPlotting results for combination {}".format(count_combination - 1))

                    # Add results to grouping
                    results_path = os.path.join(output_dir_run, "EvaluationResults", "Results.json")
                    results_grouping.append(results_path)

                    # Build plot command with non-interactive flags
                    plot_cmd = command_plot
                    plot_cmd += f" --results {results_path}"
                    plot_cmd += f" --title \"{plot_title}\""
                    plot_cmd += f" --folds {combination['number_k_folds']}"
                    plot_cmd += f" --dataset {d}"
                    plot_cmd += f" --output_dir {output_dir_run}"
                    plot_cmd += f" --model {combination['model_type']}"

                    # Add training monitor files
                    if combination["model_type"] not in ["copy", "copula", "ctgan", 'tvae']:
                        training_files = []
                        for fold in range(combination['number_k_folds']):
                            monitor_file = os.path.join(output_dir_run, "Monitor", f"monitor_model_{fold}_fold.json")
                            if os.path.exists(monitor_file):
                                training_files.append(monitor_file)

                        if training_files:
                            plot_cmd += f" --training {' '.join(training_files)}"

                    # Add --f_plot for the last campaign combination
                    if (c == campaigns_chosen[-1] and
                        count_combination - 1 == len(combinations_dicts)):
                        plot_cmd += " --f_plot"
                        logging.info("Adding --f_plot flag for final combination")

                    # Run plotting
                    logging.info(f"Plot command: {plot_cmd}")
                    time_start_plot = datetime.datetime.now()
                    logging.info("\t\t\t\t\tBegin Plot: {}".format(time_start_plot.strftime(TIME_FORMAT)))
                    run_cmd(plot_cmd)
                    time_end_plot = datetime.datetime.now()
                    plot_duration = time_end_plot - time_start_plot
                    logging.info("\t\t\t\t\tEnd Plot: {}".format(time_end_plot.strftime(TIME_FORMAT)))
                    logging.info("\t\t\t\t\tPlot duration: {}".format(plot_duration))
                else:
                    logging.warning(f"Skipping plotting for combination {count_combination - 1} due to training failure")

            time_end_campaign = datetime.datetime.now()
            logging.info("\t\t Campaign duration: {}".format(time_end_campaign - time_start_campaign))

        time_end_dataset = datetime.datetime.now()
        logging.info("\t Dataset duration: {}".format(time_end_dataset - time_start_dataset))

    time_end_evaluation = datetime.datetime.now()
    logging.info("Evaluation duration: {}".format(time_end_evaluation - time_start_evaluation))


if __name__ == '__main__':
    main()
