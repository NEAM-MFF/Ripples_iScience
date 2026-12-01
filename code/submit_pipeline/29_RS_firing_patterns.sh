#!/bin/bash
#SBATCH --job-name=RS_firing
#SBATCH --array=0-6
#SBATCH --mem=64G
#SBATCH -o output/29_RS_firing_patterns_%A_%a.out
#SBATCH -e output/29_RS_firing_patterns_%A_%a.err
#SBATCH --nodes=1

# Unit firing patterns (ACGs, ISI and burst statistics), RS: one job per (monkey, date), 7 total.
# Reads the filtered spike files and the unit table sua_prop_all (submit 08 must be finished).
# Output: dataframes_new_thresholds/sua_firing_patterns_RS/. A few minutes per job.

source /home/studekat/virt_env/work/bin/activate
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
python sua_firing_patterns.py RS $SLURM_ARRAY_TASK_ID
