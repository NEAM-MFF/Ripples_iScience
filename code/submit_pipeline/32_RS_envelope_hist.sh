#!/bin/bash
#SBATCH --job-name=env_hist
#SBATCH --array=0-71%12
#SBATCH --mem=64G
#SBATCH -o output/32_RS_envelope_hist_%A_%a.out
#SBATCH -e output/32_RS_envelope_hist_%A_%a.err
#SBATCH --nodes=1

# Histograms of the ripple-band envelope, unsmoothed (as stored) and smoothed (as thresholded), per channel and
# eye state, for the Rayleigh comparison in SF2_ripple_robustness (section 6). One job per (monkey, date, V1
# array): 72 jobs, a few minutes each. Needs only the raw RB files and the EC/EO indicators.

source /home/studekat/virt_env/work/bin/activate
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
python envelope_hist_RS.py $SLURM_ARRAY_TASK_ID
