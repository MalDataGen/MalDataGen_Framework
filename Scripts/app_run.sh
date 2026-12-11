#!/bin/bash
# Runs an evaluation campaign. Any arguments are passed to run_campaign_sbseg.py;
# with no arguments, the short adversarial demo campaign runs.

echo "=============================================================="
echo "Running app with parameters: $*"
echo "=============================================================="

cd "$(dirname "$(readlink -f "$0")")/.." || exit 1

if [ $# -eq 0 ]; then
    set -- -c adversarial_demo
fi

python3 run_campaign_sbseg.py "$@"
