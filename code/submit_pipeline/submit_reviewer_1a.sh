#!/bin/bash
# Reviewer comment 1a: detection without minimum duration (27), then the robustness spectra (28).
# Run from the login node:   bash submit_reviewer_1a.sh
# Independent of the threshold rerun (submit_rerun.sh); both can run at the same time.
set -e
SUBMIT_DIR=/CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds/submit_pipeline
cd "$SUBMIT_DIR"
mkdir -p output
SB="sbatch --parsable --chdir=$SUBMIT_DIR"
j27=$($SB 27_RS_detect_ripples_min_dur_0.sh)
j28=$($SB --dependency=afterok:$j27 28_RS_ripple_robustness_spectra.sh)
echo "submitted: 27 detection without minimum duration $j27 -> 28 robustness spectra $j28"
