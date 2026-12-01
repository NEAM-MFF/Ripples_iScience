#!/bin/bash
#SBATCH --job-name=fm_natim
#SBATCH --array=0-44%23
#SBATCH --mem=700G
#SBATCH --cpus-per-task=1
#SBATCH --time=06:00:00
#SBATCH -o output/35_NATIM_filter_metrics_%A_%a.out
#SBATCH -e output/35_NATIM_filter_metrics_%A_%a.err
#SBATCH --nodes=1

# Quality metrics of EVERY sorted NATIM unit, from the unfiltered spike files
# (spikes_KS4/..._spikes_KS4_unfiltered.nix), for SF9_unit_filtering_NATIM_HUMAN.
# Same computation as 02, but written to the submit dataframes, so nothing in
# ripple_paper_clean_copy/ is changed. 45 (monkey, block) pairs -> --array=0-44.

source /home/studekat/virt_env/work/bin/activate
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
export FILTER_METRICS_ROOT=/CSNG/studekat/ripple_paper_clean_submit/dataframes_new_thresholds
python SUA_filter_metrics_pkl_create.py $SLURM_ARRAY_TASK_ID NATIM
