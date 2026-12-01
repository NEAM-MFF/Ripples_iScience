#!/bin/bash
#SBATCH --job-name=RS_delta_unb
#SBATCH --array=0-71%12
#SBATCH --mem=100G
#SBATCH -o output/34_RS_delta_unbiased_%A_%a.out
#SBATCH -e output/34_RS_delta_unbiased_%A_%a.err
#SBATCH --nodes=1

# Figure S2F, G: delta-trough/peak-triggered LFP spectra and wavelets relative to random EC times drawn
# WITHOUT exclusion around detected ripple-band crossings (reference independent of the ripple detection).
# Also: fully random reference times (EC, EO; ripple times included) for the event spectra by duration.
# One job per (monkey, date, V1 array) = 72 jobs (the script prints the exact number). No dependencies.

source /home/studekat/virt_env/work/bin/activate
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
python ripple_delta_unbiased_RS.py $SLURM_ARRAY_TASK_ID
