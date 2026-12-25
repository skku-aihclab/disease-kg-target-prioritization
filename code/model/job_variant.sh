#!/bin/bash
# Train one named variant at all four input dates with five random seeds each.
#
# Usage:  DKG_ROOT=/path/to/repo bash code/model/job_variant.sh <name> [extra args...]
#
# This reproduces the rolling-origin protocol of the article: the model is retrained
# independently at each input date rather than fitted once and applied to later dates.
set -e
: "${DKG_ROOT:?set DKG_ROOT to the repository root}"
NAME=$1; shift
for w in wm2 wm1 val test; do
    bash "$DKG_ROOT/code/model/run_train.sh" "$w" "$NAME" 0,1,2,3,4 "$@"
done
echo "done: $NAME"
