### RIPPLE-BAND PHASE LOCKING CONTROLLED FOR SPIKE COUNT: RS (EC, EO) AND NATIM (ALL, FIX, STIM, ITI) ###
#
# Reviewer question: are the NATIM vs RS EO differences (Supplementary Figure 5E, F) explained by the higher firing
# rate alone, or are they specific to the stimulation? For every V1 unit and state, with the unit's own channel
# (as in Figure 3):
#   fr               firing rate in the state [spikes/s]
#   sel              normalised RB phase selectivity, as in the paper (circular_avg, 30 bins), all spikes of the state
#   sel_m{N}         the same with N spikes drawn at random, mean over N_SUBSAMPLE draws (NaN if fewer than N spikes);
#                    removes the dependence of the selectivity on the number of spikes
#   ppc              pairwise phase consistency (Vinck et al., 2010), unbiased by the number of spikes
#   fr_ratio         spikes above / below the median RB envelope of the state (as FR_high_env_low_env_median_ratio)
# NATIM states: FIX (200 ms before the first image), STIM (image
# sequence) and ITI, the baseline between trials: from 0.5 s after the last image of a trial to 0.5 s before the
# fixation window of the next trial (pieces shorter than 0.5 s dropped). RS EC / EO from the eye-state indicators.
#
# Usage:  python rate_control_NATIM_RS.py RS $SLURM_ARRAY_TASK_ID      (7 tasks)
#         python rate_control_NATIM_RS.py NATIM $SLURM_ARRAY_TASK_ID   (45 tasks)
# Output: {DF_FOLDER}/rate_control/{RS|NATIM}_monkey{M}_date_{D}.pkl

import sys
import os
import pickle
import yaml
import numpy as np
import pandas as pd
from functions_analysis import load_block, sig_block_to_arr, circular_avg

CODE_FOLDER = '/CSNG/studekat/ripple_paper_clean_submit/code_new_thresholds'
DF_FOLDER = '/CSNG/studekat/ripple_paper_clean_submit/dataframes_new_thresholds'
with open(f'{CODE_FOLDER}/params_analysis.yml') as f:
    params = yaml.safe_load(f)
MAIN_FOLDER = params['main_folder']

N_MATCH = [100, 300]
N_SUBSAMPLE = 50
# NATIM trial windows, as in sua_firing_patterns.py
TRIAL_ONSET_COLS = ['Trial_start_absolute_s', 'Trial_start_s']
SOA_S, N_IMG, NEW_TRIAL_GAP_S = 0.4, 4, 0.6
FIX_S, MIN_FIX_S = 0.2, 0.1
ITI_AFTER_STIM_S, ITI_BEFORE_FIX_S, MIN_ITI_S = 0.5, 0.5, 0.5   # baseline between trials, away from stimulation and fixation

TYPE_REC = sys.argv[1]
DATA_FOLDER = params['data_folder'] if TYPE_REC == 'RS' else params['natim_data_folder']
UNIT_FOLDER = 'sua_prop_all' if TYPE_REC == 'RS' else 'sua_prop_all_NATIM'
tasks = [(m, d) for m in (['L', 'N', 'F'] if TYPE_REC == 'RS' else ['N', 'F']) for d in params['dates'][m][TYPE_REC]]
monkey, date = tasks[int(sys.argv[2])]
print(TYPE_REC, monkey, date, flush=True)
rng = np.random.default_rng(0)


def natim_windows(t0, t1):
    tr = pd.read_csv(f'{DATA_FOLDER}/macaque{monkey}_TVSD_{date}/macaque{monkey}_TVSD_{date}_trial_metadata.csv')
    col = next(c for c in TRIAL_ONSET_COLS if c in tr.columns)
    on = np.sort(tr[col].dropna().values.astype(float))
    gaps = np.diff(on)
    if len(gaps) > 0 and np.median(gaps) < 1.0:            # one row per image
        new = np.r_[True, gaps > NEW_TRIAL_GAP_S]
        first, end = on[new], on[np.r_[new[1:], True]] + SOA_S
    else:
        first, end = on, on + N_IMG * SOA_S
    stim = np.c_[first, end]
    stim[:-1, 1] = np.minimum(stim[:-1, 1], stim[1:, 0])
    fix = np.c_[np.maximum(first - FIX_S, np.r_[-np.inf, stim[:-1, 1]]), first]
    iti = np.c_[np.r_[t0, stim[:, 1] + ITI_AFTER_STIM_S], np.r_[first - FIX_S - ITI_BEFORE_FIX_S, t1]]
    W = {}
    for name, w, mn in [('FIX', fix, MIN_FIX_S), ('STIM', stim, 0.0), ('ITI', iti, MIN_ITI_S)]:
        w = np.c_[np.maximum(w[:, 0], t0), np.minimum(w[:, 1], t1)]
        W[name] = w[(w[:, 1] - w[:, 0]) >= max(mn, 1e-9)]
    return W


def window_mask(w, t0, T):
    m = np.zeros(T, bool)
    for a, b in np.floor((w - t0) * 1000).astype(int):
        m[max(a, 0):min(b, T)] = True
    return m


def state_measures(ph, en, env_state):
    n = len(ph)
    out = {'n': n}
    if n < 2:
        return out
    out['sel'] = circular_avg(ph, bins=30)[0]
    z = np.exp(1j * ph)
    out['ppc'] = (np.abs(z.sum()) ** 2 - n) / (n * (n - 1))
    hi = en >= np.median(env_state)
    out['fr_ratio'] = hi.sum() / max((~hi).sum(), 1)
    for N in N_MATCH:
        if n >= N:
            out[f'sel_m{N}'] = np.mean([circular_avg(ph[rng.choice(n, N, replace=False)], bins=30)[0]
                                        for _ in range(N_SUBSAMPLE)])
    return out


units = pd.read_pickle(f'{DF_FOLDER}/{UNIT_FOLDER}/monkey{monkey}_all_arrays_date_{date}.pkl')
units = units[~units['area'].isin(['V4', 'IT'])]
if TYPE_REC == 'RS':
    with open(f'{MAIN_FOLDER}/metadata/EC_EO_indicators/eyes_indic_monkey_{monkey}_RS_date_{date}_common_times.pkl', 'rb') as f:
        eyes = pickle.load(f)

rows = []
for array in sorted(units['array'].unique()):
    ua = units[units['array'] == array]
    spike_block = load_block(monkey, array, type_rec=TYPE_REC, type_sig='spikes_KS4_filtered', date=date, data_folder=DATA_FOLDER)
    rb_block = load_block(monkey, array, type_rec=TYPE_REC, type_sig='RB', date=date, data_folder=DATA_FOLDER)
    if spike_block is None or rb_block is None:
        print(f'array {array}: files not loaded', flush=True)
        continue
    phase = sig_block_to_arr(rb_block, 'RB_phase')
    env = sig_block_to_arr(rb_block, 'RB_envelope_norm')
    trains = spike_block.segments[0].spiketrains
    t0 = float(trains[0].t_start.rescale('s').magnitude)
    t1 = float(trains[0].t_stop.rescale('s').magnitude)
    T = min(phase.shape[1], int(np.floor((t1 - t0) * 1000)))
    if TYPE_REC == 'RS':
        masks = {s: np.r_[np.asarray(eyes[s][:T]) > 0, np.zeros(max(T - len(eyes[s]), 0), bool)] for s in ['EC', 'EO']}
    else:
        masks = {'All': np.ones(T, bool), **{s: window_mask(w, t0, T) for s, w in natim_windows(t0, t1).items()}}

    for _, u in ua.iterrows():
        st = trains[int(u['train_order'])]
        if st.annotations.get('nix_name') != u['cell_name']:
            print(f"array {array}: name mismatch for train {u['train_order']}, skipped", flush=True)
            continue
        ch = int(u['channel_order'])
        idx = np.floor((st.times.rescale('s').magnitude - t0) * 1000).astype(int)
        idx = idx[(idx >= 0) & (idx < T)]
        row = {'monkey': monkey, 'date': date, 'condition': TYPE_REC, 'array': array,
               **{k: u[k] for k in ['cell_name', 'channel_order', 'area', 'final_class', 'ch_is_noisy_100Hz', 'ch_is_noisy_120Hz']}}
        for s, m in masks.items():
            i = idx[m[idx]]
            row[f'{s}_dur_s'] = m.sum() / 1000
            meas = state_measures(phase[ch, i], env[ch, i], env[ch, :T][m])
            row.update({f'{s}_{k}': v for k, v in meas.items()})
            row[f'{s}_fr'] = len(i) / max(row[f'{s}_dur_s'], 1e-9)
        rows.append(row)
    print(f'array {array}: {len(ua)} units, states ' + ', '.join(f'{s} {m.sum() / 1000:.0f} s' for s, m in masks.items()), flush=True)

os.makedirs(f'{DF_FOLDER}/rate_control', exist_ok=True)
out = f'{DF_FOLDER}/rate_control/{TYPE_REC}_monkey{monkey}_date_{date}.pkl'
pd.DataFrame(rows).to_pickle(out)
print('saved', out, len(rows), 'units')
