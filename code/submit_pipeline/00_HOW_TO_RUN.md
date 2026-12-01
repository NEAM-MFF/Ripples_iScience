# Pipeline run order

## Rerun with the per-class first-peak-height thresholds (code_new_thresholds)

Narrow units are now divided into biphasic/triphasic at a first-peak height of
**1.0**, medium units at **1.2** (before: 1.2 for both; wide units are not divided).
The values are in `params_analysis.yml` (`first_peak_height: {narrow: 1.0, medium: 1.2}`)
and are applied by `aux_add_final_classes` in `functions_analysis.py`. That function
still accepts a single number, so `first_peak_height: 1.2` reproduces the old classes
exactly.

Code and new results live in `/CSNG/studekat/ripple_paper_clean_submit/`; the inputs
(`metadata/`, the filtering outputs in `dataframes/`, raw data) are still read from
`/CSNG/studekat/ripple_paper_clean_copy/` (`main_folder` in `params_analysis.yml`), and the
previous results there stay untouched:

| | before (`ripple_paper_clean_copy/`) | now (`ripple_paper_clean_submit/`) |
|---|---|---|
| code | `code_new_filter` | `code_new_thresholds` |
| macaque dataframes | `dataframes_new_filter` | `dataframes_new_thresholds` |
| human dataframes | `dataframes_human_new_filter` | `dataframes_human_new_thresholds` |

**1. What does not depend on the thresholds.** In our rerun, the ripple detections,
delta/ripple-band envelopes, hypnograms, ripple-triggered spectra and the
pre-classification unit properties (`sua_prop*`) were copied from the previous run.
These steps do NOT need to be rerun after a threshold change: **01–07** (filtering, unchanged),
**09, 18, 24** (ripple detection), **10** (delta/envelope), **11** (hypnogram),
**13, 14** (ripple-triggered spectra). Their scripts are kept here unchanged except
for the paths, so the folder stays complete.

**2. Rerun everything that uses the classes**, in this order (same dependencies as below):
```
08 RS_prop  ─┬─► 12 RS_shuffle_phases
             ├─► 15 RS_trigg_df
             └─► 16 RS_trigg_phase_align
17 NATIM_prop ─┬─► 19 NATIM_trigg_df
               ├─► 20 NATIM_trigg_phase_align ─► 21 build_NATIM_fig5_cache
               └─► 22 NATIM_spectra_testing
08 + 17 ──► 23 graph_SUA_preprocess (RS and NATIM)
25 HUMAN_prop ─► 26 HUMAN_trigg_phase_align
```
In 08, 17 and 25, only the last step (`calculate_other_prop`: widths, classes,
selectivity) depends on the thresholds. If `sua_prop*` already exists, you can
set `calculate_SUA_prop = False` (and, in 08, `create_EC_EO_indicators = False`) at the
top of `SUA_RS_prop_pkl_create.py`, `SUA_NATIM_prop_pkl_create.py` and
`SUA_HUMAN_prop_pkl_create.py` to skip the expensive phase-property computation. The
results are the same either way.

**3. Notebooks.** All notebooks point at the new folders and are saved with their
outputs. Run `F3_phase_pref`, `SF_EC_EO_final` and `F4_NATIM_phase_pref` before
`SF5_NATIM_final`, because they write the `testing_NATIM_RS/*.csv` files it reads.
`SF_cell_classif_gmm` gives the statistical justification of the thresholds (Figure S4).

---

26 small submit scripts, one job per file, numbered in the order you can
submit them. Each file has exactly one active `python` line and a header comment stating what it needs to
have finished first. Where a script's `--array` count depends on how many
recordings exist, the script itself prints the exact count on first run —
double-check the number in the file still matches before you `sbatch` it.

## The two things worth knowing before you start

**One codebase.** All 26 scripts, including the filtering stage (01–07:
compute QC metrics on the raw sort, pick thresholds, write the filtered
spike files) and everything downstream that *consumes* `spikes_filtered/`
(stages 08 onward), run from the same directory, currently (set as you wish):
```
/CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds
```
Don't run any of stages 08+ before the filtering stage (01–07) has produced
`spikes_filtered/` for the relevant recordings.

**One shared threshold file.** RS, NATIM and HUMAN all read the same
`dataframes/filter_metrics_chosen/thresholds.pkl` (step 04, manual). There
is no separate human threshold file


## Reviewer comment 1a (ripple robustness)

```bash
bash submit_reviewer_1a.sh
```
- **27** `detect_ripples_df_one_arr_RS.py <task> 0`: the RS ripple detection without a minimum
  duration (writes `RS_ripples_lowpass_40Hz_min_dur_0/`; the 40 ms results are untouched).
- **28** `ripple_robustness_spectra_RS.py`: per V1 array, whole-recording spectra, envelope
  distributions, event-/random-/delta-triggered spectra and wavelets (`ripple_robustness/`).
  Waits for 27.

Then run `panel_notebooks/SF_ripple_robustness.ipynb`. Its section 1 only needs
`ripple_prop_triggered_spectra/` (steps 13/14, copied from the previous run).

---

## Run order and dependencies

```
STAGE 0 — build the filter (must finish first)
  01 filter_metrics_rs      ─┐
  02 filter_metrics_natim    ├─► 04 MANUAL: run F22 notebook, writes thresholds.pkl
  03 filter_metrics_human   ─┘        │
                                       ▼
  05 write_filtered_rs     (needs 01 + 04)
  06 write_filtered_natim  (needs 02 + 04)
  07 write_filtered_human  (needs 03 + 04)

STAGE 1 — RS analysis (needs 05)
  08 RS_prop            ─┬─► 12 RS_shuffle_phases (needs 08)
  09 RS_detect_ripples   │
                         ├─► 13 RS_trigg_spectra_create (needs 09)
                         │        └─► 14 RS_trigg_spectra_merge (needs ALL of 13 done)
                         ├─► 15 RS_trigg_df           (needs 08 + 09)
                         └─► 16 RS_trigg_phase_align  (needs 08 + 09)
  10 RS_delta_env       (needs 05 only, independent of 08/09)
  11 RS_hypnogram       (needs 05 only, independent of 08/09)

STAGE 2 — NATIM analysis (needs 06)
  17 NATIM_prop          ─┬─► 19 NATIM_trigg_df           (needs 17 + 18)
  18 NATIM_detect_ripples ─┴─► 20 NATIM_trigg_phase_align  (needs 17 + 18)
                                    └─► 21 build_NATIM_fig5_cache (needs 17 + 20)
  17 + 18 ──► 22 NATIM_spectra_testing

STAGE 3 — graph (needs BOTH pipelines' unit tables)
  23 graph_SUA_preprocess   (needs 08 AND 17)

STAGE 4 — HUMAN analysis (needs 07)
  24 HUMAN_detect_ripples ─┬─► 26 HUMAN_trigg_phase_align (needs 24 + 25)
  25 HUMAN_prop           ─┘
```

Within a stage, anything not chained above by an arrow can be submitted at
the same time (SLURM will just queue them). `10_RS_delta_env` and
`11_RS_hypnogram`, for instance, only need `05` — you don't have to wait for
`08`/`09` first.

## Chaining jobs automatically (optional)

Instead of watching `squeue` and submitting the next file by hand, you can
chain jobs so SLURM only starts the next one after the previous succeeds:

```bash
jid1=$(sbatch --parsable 01_filter_metrics_rs.sh)
jid2=$(sbatch --parsable --dependency=afterok:$jid1 05_write_filtered_rs.sh)
```

For an array job, `--dependency=afterok:$jid1` waits for *every* task in the
array to finish successfully before the dependent job starts — exactly what
you want before, e.g., `14_RS_trigg_spectra_merge.sh`.

## Chaining jobs automatically (optional)
Python packaged used can be found in requirements.txt file.

## Unit firing patterns (ACGs, ISI and burst statistics per waveform class)

Reads the filtered spike files and the unit tables (`sua_prop_all`, `sua_prop_all_NATIM`), so submit 08 (RS) / 17 (NATIM) must be finished. Run from `code_new_thresholds/submit_pipeline`:

    sbatch 29_RS_firing_patterns.sh        # 7 jobs, ~5-15 min each (the ACG fits take most of it)
    sbatch 30_NATIM_firing_patterns.sh     # 45 jobs

Output: `dataframes_new_thresholds/sua_firing_patterns_{RS,NATIM}/monkey{M}_date_{D}.pkl` (one row per unit; ACGs, log-ISI histograms, ISI/burst statistics and the CellExplorer ACG fit per state: All, EC, EO for RS; All for NATIM).
Figures: `panel_notebooks/SF_unit_firing_patterns.ipynb` (`CONDITIONS = ['RS']`, later `['RS', 'NATIM']`).

## Running all panel notebooks headless (in parallel, on compute nodes)

    mkdir -p notebook_lists && printf 'F3_phase_pref.ipynb\n' > notebook_lists/X.txt && sbatch --chdir=$PWD --array=0-0 --mem=100G 31_run_notebook.sh $PWD/notebook_lists/X.txt

Each notebook is one array task of `31_run_notebook.sh` and is saved in place with its outputs. Put one notebook
name per line in the list file and set `--array=0-<lines - 1>`. Keep the order of the inputs: `F3_phase_pref`,
`SF_EC_EO_final` and `F4_NATIM_phase_pref` (after submit 21) before `SF5_NATIM_final`; submits 29/30 (firing
patterns) before `SF_unit_firing_patterns`.
Logs: output/31_notebook_<job>_<task>.out/.err; task k is line k+1 of the list file.

## Envelope histograms for the Rayleigh comparison (SF_ripple_robustness, section 6b)

    sbatch 32_RS_envelope_hist.sh      # 72 jobs, minutes each; output dataframes_new_thresholds/ripple_robustness/envelope_hist/
