#!/bin/bash
#SBATCH --job-name=fm_human
#SBATCH --array=0-184%30
#SBATCH --mem=1000G
#SBATCH --cpus-per-task=1
#SBATCH --time=06:00:00
#SBATCH -o output/36_HUMAN_filter_metrics_%A_%a.out
#SBATCH -e output/36_HUMAN_filter_metrics_%A_%a.err
#SBATCH --nodes=1

# Quality metrics of EVERY sorted human unit, from the unfiltered spike files
# ({patient}/spontaneous/spikes/{date}_spikes_unfiltered.nix), for
# SF9_unit_filtering_NATIM_HUMAN. Same computation as 03, written to the submit
# dataframes. 185 recordings (95 Subject 1, 90 Subject 2; the one recording
# listed twice for Patient2 is computed once) -> --array=0-184.

source /home/studekat/virt_env/work/bin/activate
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
export FILTER_METRICS_ROOT=/CSNG/studekat/ripple_paper_clean_submit/dataframes_human_new_thresholds
python SUA_filter_metrics_pkl_create_HUMAN.py $SLURM_ARRAY_TASK_ID
