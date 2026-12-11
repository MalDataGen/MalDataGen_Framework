#!/bin/bash
# Runs the campaigns and copies each campaign's EvaluationResults into
# saidas/<run>/<dataset>/<campaign>/.
python3 run_campaign_sbseg.py "$@" || exit 1
mkdir -p saidas
for d in ./outputs/out*/*/*/combination_1/EvaluationResults; do
    [ -d "$d" ] || continue
    dest="saidas/$(echo "$d" | cut -d/ -f3-5)"
    mkdir -p "$dest"
    cp -r "$d" "$dest/"
done
