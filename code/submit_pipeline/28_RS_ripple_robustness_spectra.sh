#!/bin/bash
#SBATCH --job-name=RS_robustness
#SBATCH --array=0-71%10
#SBATCH --mem=200G
#SBATCH -o output/28_RS_ripple_robustness_spectra_%A_%a.out
#SBATCH -e output/28_RS_ripple_robustness_spectra_%A_%a.err
#SBATCH --nodes=1

# Reviewer 1a: whole-recording spectra, envelope distributions, event-/random-/delta-triggered
# spectra and wavelets, per (monkey, date, V1 array) = 72 jobs (the script prints the exact
# number; confirm 0-71 still matches). Roughly 30 min per job.
# Requires: 27_RS_detect_ripples_min_dur_0.sh finished for all arrays.

source /home/studekat/virt_env/work/bin/activate
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
python ripple_robustness_spectra_RS.py $SLURM_ARRAY_TASK_ID
