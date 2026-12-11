#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1

python3 main.py "$@" \
	-i Datasets/SBSeg_2025/reduced_balanced_androcrawl.csv \
	-c RandomForest \
	--model_type variational  \
	--number_samples_per_class 0:1000,1:100 \
	--number_k_folds 2 \
	--variational_autoencoder_number_epochs 200
