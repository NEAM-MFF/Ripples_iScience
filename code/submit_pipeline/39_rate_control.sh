#!/bin/bash
#SBATCH --job-name=rate_control
#SBATCH --mem=150G
#SBATCH -o output/39_rate_control_%A_%a.out
#SBATCH -e output/39_rate_control_%A_%a.err
#SBATCH --nodes=1

# Spike-count-controlled RB phase locking (count-matched selectivity, PPC) and FR ratio per state:
# RS EC/EO and NATIM All/FIX/STIM/ITI. One job per recording. Requires sua_prop_all / sua_prop_all_NATIM.
# Submit:  sbatch --array=0-6  39_rate_control.sh RS
#          sbatch --array=0-44 39_rate_control.sh NATIM
# Output: dataframes_new_thresholds/rate_control/

source /home/studekat/virt_env/work/bin/activate
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
python rate_control_NATIM_RS.py $1 $SLURM_ARRAY_TASK_ID
