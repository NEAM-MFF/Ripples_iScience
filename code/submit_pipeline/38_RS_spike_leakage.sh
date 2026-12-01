#!/bin/bash
#SBATCH --job-name=RS_leakage
#SBATCH --array=0-6
#SBATCH --mem=150G
#SBATCH -o output/38_RS_spike_leakage_%A_%a.out
#SBATCH -e output/38_RS_spike_leakage_%A_%a.err
#SBATCH --nodes=1

# Ripple-band phase locking and high/low envelope FR ratio of every RS unit computed with every channel of its array
# (own channel and neighbours), spike-triggered RB averages, and channel-pair RB phase-locking values.
# One job per RS recording (7). Requires sua_prop_all (submit 08).
# Output: dataframes_new_thresholds/spike_leakage_RS/

source /home/studekat/virt_env/work/bin/activate
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
python spike_leakage_RS.py $SLURM_ARRAY_TASK_ID
