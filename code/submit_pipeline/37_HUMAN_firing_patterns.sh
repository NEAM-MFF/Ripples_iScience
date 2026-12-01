#!/bin/bash
#SBATCH --job-name=HUMAN_firing
#SBATCH --array=0-184%30
#SBATCH --mem=100G
#SBATCH -o output/37_HUMAN_firing_patterns_%A_%a.out
#SBATCH -e output/37_HUMAN_firing_patterns_%A_%a.err
#SBATCH --nodes=1

# Unit firing patterns (ACGs, ISI and burst statistics), human: one job per recording, 185 total
# (95 Subject 1 = Patient2, 90 Subject 2 = Patient3; the recording listed twice for Patient2 is computed once).
# Reads {patient}/spontaneous/spikes_filtered/{date}_spikes_filtered.nix and the unit tables
# dataframes_human_new_thresholds/sua_prop_all/{date}.pkl (submit 25 must be finished).
# Output: dataframes_human_new_thresholds/sua_firing_patterns_HUMAN/{date}.pkl

source /home/studekat/virt_env/work/bin/activate
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
python sua_firing_patterns.py HUMAN $SLURM_ARRAY_TASK_ID
