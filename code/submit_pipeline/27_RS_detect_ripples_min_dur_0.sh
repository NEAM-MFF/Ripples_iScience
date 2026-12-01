#!/bin/bash
#SBATCH --job-name=RS_ripples_md0
#SBATCH --array=0-47%5
#SBATCH --mem=1000G
#SBATCH -o output/27_RS_detect_ripples_min_dur_0_%A_%a.out
#SBATCH -e output/27_RS_detect_ripples_min_dur_0_%A_%a.err
#SBATCH --nodes=1

# Reviewer 1a: ripple detection WITHOUT a minimum duration (same as 09 otherwise),
# 3 monkeys * 16 arrays = 48 jobs. Writes RS_ripples_lowpass_40Hz_min_dur_0/; the 40 ms
# results (min_dur_40/) are not touched. Requires: nothing new (filtered data from 05).

source /home/studekat/virt_env/work/bin/activate
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
python detect_ripples_df_one_arr_RS.py $SLURM_ARRAY_TASK_ID 0
