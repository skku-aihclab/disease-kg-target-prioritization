#!/bin/bash
# Train the model for one input date and one set of random seeds.
#
# Usage:  DKG_ROOT=/path/to/repo bash code/model/run_train.sh <window> <name> <seeds> [extra args...]
#   window  wm2 = 2017, wm1 = 2019, val = 2021, test = 2023
#   name    output directory name for the score matrices
#   seeds   comma-separated random seeds, e.g. 0,1,2,3,4
#
# Seeds whose score matrix already exists are skipped, so an interrupted run can be resumed.
# The flags below are the configuration reported in the article; anything passed after <seeds>
# is appended to them.
set -e
: "${DKG_ROOT:?set DKG_ROOT to the repository root}"
cd "$DKG_ROOT"

W=$1; NAME=$2; SEEDS=$3; shift 3
export NEURO_WINDOW=$W
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SCROOT="${DKG_SCORES:-$DKG_ROOT/scores/$W}"

TODO=""
for s in ${SEEDS//,/ }; do
    [ -f "$SCROOT/scores/$NAME/s$s.npy" ] || TODO="$TODO,$s"
done
TODO=${TODO#,}
if [ -z "$TODO" ]; then echo "skip $W $NAME (all seeds already present)"; exit 0; fi

echo "train window=$W name=$NAME seeds=$TODO extra=$*"
python code/model/model_train.py --tm --tm_aux 0.3 --tm_tag 8y --noamb \
    --name "$NAME" --seeds "$TODO" "$@"
