#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1

python3 main.py "$@" \
	-i Datasets/SBSeg_2025/reduced_balanced_androcrawl.csv \
	-c RandomForest \
	--model_type latent_diffusion  \
	--number_samples_per_class 0:10,1:10 \
	--number_k_folds 2 \
	--latent_diffusion_unet_epochs 5 \
	--latent_diffusion_autoencoder_epochs 5 \
	
  	#'adversarial'  "wasserstein" "diffusion" "variational" 'autoencoder' 
