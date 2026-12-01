#!/bin/bash
#SBATCH --job-name=NATIM_firing
#SBATCH --array=0-44%10
#SBATCH --mem=300G
#SBATCH -o output/30_NATIM_firing_patterns_%A_%a.out
#SBATCH -e output/30_NATIM_firing_patterns_%A_%a.err
#SBATCH --nodes=1

# Unit firing patterns (ACGs, ISI and burst statistics), NATIM: one job per (monkey, block), 45 total.
# States: All (whole block), FIX (200 ms before the first image of each trial), STIM (image sequence),
# ITI (inter-trial); windowed ACGs with edge correction and a shift predictor for FIX/STIM; trial PSTH.
# Reads the filtered spike files, the unit table sua_prop_all_NATIM (submit 17 must be finished) and the
# TVSD trial tables (Trial_start_absolute_s).
# Output: dataframes_new_thresholds/sua_firing_patterns_NATIM/ (overwrites the previous All-only files).
# Check the trial windows of one block first (prints and exits):
#   python sua_firing_patterns.py NATIM 0 check

source /home/studekat/virt_env/work/bin/activate
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
python sua_firing_patterns.py NATIM $SLURM_ARRAY_TASK_ID
