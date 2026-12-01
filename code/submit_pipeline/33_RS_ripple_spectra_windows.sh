#!/bin/bash
#SBATCH --job-name=RS_spec_windows
#SBATCH --array=0-71%12
#SBATCH --mem=100G
#SBATCH -o output/33_RS_ripple_spectra_windows_%A_%a.out
#SBATCH -e output/33_RS_ripple_spectra_windows_%A_%a.err
#SBATCH --nodes=1

# Reviewer 1a: event/random LFP spectra per duration bin with a +-100 ms window and with a window of
# twice the mean duration of each bin (Figure S2B with other windows). One job per (monkey, date,
# V1 array) = 72 jobs (the script prints the exact number). A few minutes per job (no wavelets).
# Requires: 27_RS_detect_ripples_min_dur_0.sh finished. Independent of 28.

source /home/studekat/virt_env/work/bin/activate
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
python ripple_spectra_windows_RS.py $SLURM_ARRAY_TASK_ID
