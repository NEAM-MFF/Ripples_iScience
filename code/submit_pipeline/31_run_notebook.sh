#!/bin/bash
#SBATCH --job-name=notebooks
#SBATCH --mem=150G
#SBATCH -o output/31_notebook_%A_%a.out
#SBATCH -e output/31_notebook_%A_%a.err
#SBATCH --nodes=1

# Executes one panel notebook per array task, headless, on a compute node. The notebook is
# saved in place WITH its outputs (figures, tables, printed numbers), as if run in Jupyter.
# The list of notebooks is the file given as the first argument (one name per line);
# task k runs line k+1. Submit it as described in 00_HOW_TO_RUN.md.

source /home/studekat/virt_env/work/bin/activate
LIST=$1
NB=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
cd /CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds/panel_notebooks
echo "running $NB on $(hostname)"
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 "$NB"
