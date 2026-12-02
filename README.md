# Cell-type-specific coupling of single-unit spikes and cortical ripples in macaque and human V1

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24746520.svg)](https://doi.org/10.5281/zenodo.24746520)

Analysis of high-frequency ripple-band oscillations in macaque and human V1, their relationship to single-unit spiking, and the mechanisms underlying their generation.

This repository contains the code of the paper after revisions (iScience). The code of the originally submitted version is in https://github.com/NEAM-MFF/Ripples_project.

Preprint describing the project: https://doi.org/10.64898/2026.07.02.736041

Dataset used in the project: https://doi.org/10.12751/g-node.xg19b5

Archived code (Zenodo): https://doi.org/10.5281/zenodo.24746520


## Repository layout

```
code/
├── functions_analysis.py       # shared analysis functions used across the pipeline
├── params_analysis.yml         # dataset paths, recording dates, array layouts, classification thresholds
├── requirements.txt            # exact package versions used to run this pipeline
├── submit_pipeline/            # SLURM submit scripts, numbered in run order (see below)
│   └── 00_HOW_TO_RUN.md         # full run order, dependencies, and job-chaining instructions
├── panel_notebooks/             # one notebook per figure/supplementary figure, produces the paper's plots
└── *.py                         # preprocessing/analysis scripts, run via submit_pipeline/
```

## Running the pipeline

All preprocessing is run and parallelized as SLURM array jobs via the numbered submit scripts in `submit_pipeline/`. Start with `submit_pipeline/00_HOW_TO_RUN.md`, which lays out the full dependency graph — in short:

1. **Build the SNR-based unit filter** (`01`–`07`): compute quality-control metrics for every sorted unit, choose thresholds (one shared threshold file for RS, NATIM, and human data), and write the filtered spike files.
2. **RS (resting-state) analysis** (`08`–`16`): unit properties, ripple detection, ripple-triggered spectra, and phase-alignment for the macaque resting-state recordings.
3. **NATIM (natural-image) analysis** (`17`–`22`): the same pipeline for the natural-image-viewing recordings.
4. **Spatial clustering graph** (`23`): pools RS and NATIM unit tables to build the single-unit-type clustering graph (Figure 5A).
5. **Human analysis** (`24`–`26`): ripple detection and phase-alignment for the blind human V1 recordings.
6. **Analyses added during the revision** (`27`–`39`): ripple detection without a minimum duration and ripple robustness spectra, unit firing patterns, envelope histograms, unfiltered quality metrics for NATIM and human data, spike leakage, and the firing-rate control. `31_run_notebook.sh` runs the panel notebooks headless on compute nodes.

Each script prints the exact `--array` range it needs on first run — confirm the number in the file still matches before submitting. Jobs can be chained automatically via `sbatch --dependency=afterok:<jobid>` instead of submitting by hand; see `00_HOW_TO_RUN.md` for the exact commands.

The environment used to run this pipeline is recorded in `requirements.txt` (generated via `pip freeze`).

## Figures

All plots are produced by the notebooks in `panel_notebooks/`, named by the figure (`F`) and supplementary figure (`SF`) they generate. Run the relevant preprocessing scripts (above) before opening a notebook — each one reads from the dataframes those scripts produce. The notebooks are saved with their outputs.

| Notebook | Figures produced |
|---|---|
| `F1_SF1_hypnograms.ipynb` | Figure 1, Figure S1 |
| `F1_SF1_ripples.ipynb` | Figure 1, Figure S1 |
| `SF1_single_ripple_examples.ipynb` | Figure S1C (single ripples) |
| `SF2_ripple_robustness.ipynb` | Figure S2 (validation of ripple detection) |
| `F2_cell_classif.ipynb` | Figure 2 |
| `SF3_unit_filtering_metrics.ipynb` | Figure S3 (unit filtering, RS) |
| `SF4_cell_classif_gmm.ipynb` | Figure S4 (Gaussian mixture support for the waveform classes) |
| `SF5_unit_firing_patterns.ipynb` | Figure S5 (firing patterns, RS) |
| `SF6_recording_stability.ipynb` | Figure S6 (stability across RS sessions) |
| `F3_phase_pref.ipynb` | Figure 3 |
| `F3_correlation_examples.ipynb` | Figure 3 |
| `SF7_EC_EO.ipynb` | Figure S7 (eyes closed/open comparison) |
| `SF8_RS_per_monkey.ipynb` | Figure S8 (individual animals) |
| `F4_NATIM_cell_classif.ipynb` | Figure 4 |
| `F4_NATIM_phase_pref.ipynb` | Figure 4 |
| `SF9_unit_filtering_NATIM_HUMAN.ipynb` | Figure S9 (unit filtering, NATIM and human) |
| `SF10_SF15_unit_firing_patterns_NATIM_HUMAN.ipynb` | Figures S10, S15 (firing patterns, NATIM and human) |
| `SF11_NATIM.ipynb` | Figure S11 (NATIM ripples, comparison with RS eyes open, firing-rate control) |
| `F5_neigh_types_graph.ipynb` | Figure 5A (spatial clustering graph) |
| `F5_cliques_distribution.ipynb` | Figure 5B |
| `F5_spectral_comparison_RS.ipynb` | Figure 5C, D |
| `F5_model.ipynb` | Figure 5F (LIF population model) |
| `SF12_SF13_cortical_space.ipynb` | Figures S12, S13 (single units and channel groups in cortical space) |
| `SF14_NATIM_additional.ipynb` | Figure S14 (LFP power of Deeper/Shallower channels, phase-aligned spiking in NATIM) |
| `F6_HUMAN_cell_classif.ipynb` | Figure 6 |
| `F6_HUMAN_phase_pref.ipynb` | Figure 6 |
| `SF16_recording_stability_HUMAN.ipynb` | Figure S16 (stability, human recordings) |
| `SF17_HUMAN_vs_monkey.ipynb` | Figure S17 (human vs macaque) |
| `SF18_HUMAN_per_subject.ipynb` | Figure S18 (individual human subjects) |
| `SF19_spike_leakage.ipynb` | Figure S19 (phase locking to the ripple band of neighboring electrodes) |
| `STATS_nested.ipynb` | statistics — linear mixed models and hierarchical bootstrap (STAR Methods) |
| `TABLE_unit_counts.ipynb` | unit counts per class and dataset |
| `aux_shuffle_phase.ipynb` | auxiliary — phase-shuffle null distribution used for the phase-selectivity significance threshold |
